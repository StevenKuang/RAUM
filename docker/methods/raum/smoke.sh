#!/bin/bash
# Smoke test for the RAUM image (agent raum; venv /opt/venvs/active-recon-ros312, native
# outputs /opt/raum-native, assets /data/methods/raum, sources from the checkout at
# $ACTIVEBENCH_ROOT, default /opt/activebench).
#
#   activebench-env bash /opt/activebench/docker/methods/raum/smoke.sh
#
# Prints one JSON object and exits non-zero on failure. Stages:
#   CPU: env_imports -> native_receipts (build gates, manifests, sha256 of every module)
#        -> assets (published weights, runtime lookup paths under native/pretrained_models)
#   GPU: kernels (one tiny call per CUDA extension; the assembly-cache module in its own process,
#        it replaces raum_backends in the worker) -> tensorrt (this GPU's engines through the NATIVE
#        runners that otherwise fall back to PyTorch silently) -> priors (MoGe-2 offline from HF_HOME
#        at the pinned revision + one inference, DINOv2-FiT3D, LPIPS AlexNet).
# RAUM_SMOKE_CPU_ONLY=1 stops after the CPU stages; RAUM_SMOKE_SKIP_ASSETS=1 skips `assets` (an
# image check without /data); RAUM_SMOKE_SKIP_PRIORS=1 skips `priors`;
# RAUM_ENGINE_DIR overrides /data/methods/raum/engines-sm<cc>. No simulator, no ROS node.
set -euo pipefail
PY="${RAUM_PYTHON:-/opt/venvs/active-recon-ros312/bin/python}"
export RAUM_DATA="${RAUM_DATA:-/data/methods/raum}"
# The method's declared roots (the recipe's `environment:` block, README.md), set unconditionally: the image
# exports TORCH_HOME=/opt/torch-home (AlexNet only, for the baselines), and inheriting it makes torch.hub
# download DINOv2-FiT3D instead of using the staged checkpoint (seen in a first smoke run on an H200).
export HF_HOME="$RAUM_DATA/hf" HF_HUB_OFFLINE=1 TORCH_HOME="$RAUM_DATA/torch"
export RAUM_NATIVE="${RAUM_NATIVE:-/opt/raum-native}"
export ACTIVEBENCH_ROOT="${ACTIVEBENCH_ROOT:-/opt/activebench}"
cd /tmp
exec "$PY" -B - <<'PYEOF'
import hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

DATA = Path(os.environ['RAUM_DATA'])
NATIVE = Path(os.environ['RAUM_NATIVE'])
ROOT = Path(os.environ['ACTIVEBENCH_ROOT'])
SOURCE = ROOT / 'native'
SUFFIX = '.cpython-312-x86_64-linux-gnu.so'
CACHE_SO = NATIVE / 'cache' / 'build' / ('raum_backends_native_profile' + SUFFIX)
IMU_SO = NATIVE / 'imu' / 'build' / ('imu_integrator_cpp' + SUFFIX)
ENGINES = ('droidnet_fnet_fp16.engine', 'update_module_partial_fp16.engine')
report = {"schema": "activebench_method_smoke_v1", "method": "raum", "environment": "active-recon-ros312",
          "python": sys.executable, "python_version": sys.version.split()[0], "stages": {},
          "env": {k: os.environ.get(k) for k in ('HF_HOME', 'HF_HUB_OFFLINE', 'TORCH_HOME', 'RAUM_DATA',
                                                 'RAUM_NATIVE', 'ACTIVEBENCH_ROOT', 'CUDA_VISIBLE_DEVICES')}}


def finish(code):
    report["ok"] = code == 0
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    sys.exit(code)


def stage(name, fn):
    t0 = time.monotonic()
    try:
        out = fn()
        report["stages"][name] = {"ok": True, "seconds": round(time.monotonic() - t0, 3), **(out or {})}
    except Exception as exc:
        report["stages"][name] = {"ok": False, "seconds": round(time.monotonic() - t0, 3),
                                  "error": "%s: %s" % (type(exc).__name__, exc),
                                  "traceback": traceback.format_exc()[-4000:]}
        finish(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def env_imports():
    import numpy, scipy, cv2, open3d, torch, torchvision, torchmetrics, tensorrt, torch_scatter, sophuspy
    import glm, lpips, timm, utils3d_moge, huggingface_hub, mpl_toolkits.mplot3d
    import raum_backends, lietorch_backends, raum_dynamics, lietorch
    from simple_knn import _C as knn
    from diff_gaussian_rasterization import _C as dgr
    from diff_gauss import _C as dg
    from diff_gaussian_rasterization_2d import _C as d2
    assert sys.prefix == '/opt/venvs/active-recon-ros312' and sys.base_prefix == '/usr', (sys.prefix, sys.base_prefix)
    assert torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", torch.__version__
    assert numpy.__version__ == "2.2.6" and open3d.__version__ == "0.19.0", (numpy.__version__, open3d.__version__)
    assert tensorrt.__version__ == "10.13.3.9", tensorrt.__version__
    assert mpl_toolkits.mplot3d.__file__.startswith(sys.prefix), mpl_toolkits.mplot3d.__file__
    try:
        import rclpy
        rclpy_path = rclpy.__file__
        assert rclpy_path.startswith('/opt/ros/jazzy/'), rclpy_path
    except ImportError as exc:
        raise RuntimeError('rclpy not importable: run through activebench-env (sources /opt/ros/jazzy)') from exc
    exts = (raum_backends, lietorch_backends, raum_dynamics, knn, dgr, dg, d2)
    return {"versions": {m.__name__: getattr(m, "__version__", None) for m in
                         (numpy, scipy, cv2, open3d, torch, torchvision, torchmetrics, tensorrt, huggingface_hub)},
            "torch_arch_list": torch.cuda.get_arch_list(), "rclpy": rclpy_path,
            "extensions": {m.__name__: {"path": m.__file__, "sha256": sha256(m.__file__)} for m in exts}}


def native_receipts():
    build = json.loads((NATIVE / 'receipts' / 'native-build.json').read_text())
    ldd = json.loads((NATIVE / 'receipts' / 'ldd-gate.json').read_text())
    assert build['ok'] and ldd['ok'], (build['problems'], ldd['missing'])
    for name, entry in build['modules'].items():
        assert sha256(entry['path']) == entry['sha256'], 'module changed since the build: ' + name
    listed = dict(reversed(line.split('  ', 1)) for line in
                  (NATIVE / 'receipts' / 'SHA256SUMS').read_text().splitlines())
    actual = {str(p) for p in NATIVE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
    assert set(listed) == actual, sorted(set(listed) ^ actual)[:6]
    changed = [p for p, d in listed.items() if sha256(p) != d]
    assert not changed, 'native root files changed since the build: %s' % changed[:6]
    cache = json.loads((CACHE_SO.parent.parent / 'manifest.json').read_text())
    imu = json.loads((IMU_SO.parent.parent / 'manifest.json').read_text())
    assert cache['schema'] == 'raum_assembly_schur_cache_preparation_v1' and cache['reserve_source_restoration'] is True
    assert cache['module_sha256'] == sha256(CACHE_SO) and Path(cache['module_path']).resolve() == CACHE_SO.resolve()
    assert imu['schema'] == 'raum_actual_exposure_imu_preparation_v1' and imu['correction'] == 'single_pair_clipped_endpoint_v1'
    assert imu['module_sha256'] == sha256(IMU_SO) and Path(imu['module_path']).resolve() == IMU_SO.resolve()
    variant = ROOT / 'src/raum/native/abi312_multiarch_v1/manifest.json'
    return {"modules": {k: {"sha256": v['sha256'], "elf": v['elf'], "ptx": v['ptx']} for k, v in build['modules'].items()},
            "cache_manifest_sha256": sha256(CACHE_SO.parent.parent / 'manifest.json'),
            "imu_manifest_sha256": sha256(IMU_SO.parent.parent / 'manifest.json'),
            "abi312_multiarch_v1_manifest": str(variant) if variant.is_file() else None}


def assets():
    sys.path.insert(0, str(ROOT / "scripts"))
    from stage_raum_assets import verify_assets, WEIGHTS
    entries = json.loads(WEIGHTS.read_text())
    bad = verify_assets(DATA, entries)
    if bad:
        raise ValueError(f"Invalid staged weights: {bad}")
    checked = {e['target']: e['sha256'] for e in entries if e['kind'] != 'generated_per_gpu'}
    # The method resolves its weights and engines relative to native (activebench_worker.py
    # chdir(ROOT); modules/trt_runner.py: "pretrained_models/<engine>"; ROOT/'pretrained_models/droid.pth').
    lookup = SOURCE / 'pretrained_models'
    assert lookup.exists(), ('%s missing: link it to a directory holding droid.pth and the GPU\'s engines '
                             '(docker/methods/raum/README.md, "Runtime asset lookup")' % lookup)
    droid = lookup / 'droid.pth'
    assert droid.resolve(strict=True) == (DATA / 'pretrained_models/droid.pth').resolve(strict=True)
    from huggingface_hub import hf_hub_download
    sys.path[:0] = [str(SOURCE / 'estimator'), str(SOURCE)]
    from mono_priors import MOGE_MODELS, MOGE_SHA256
    repo, revision = MOGE_MODELS['moge2']
    moge = hf_hub_download(repo, 'model.pt', revision=revision)  # offline: resolves from HF_HOME only
    staged = next(name for name in checked if name.endswith('/blobs/' + MOGE_SHA256['moge2']))
    assert Path(moge).resolve() == (DATA / staged).resolve(), (moge, staged)
    return {"staged_files": len(checked), "sha256_checked": len(checked), "lookup_dir": str(lookup),
            "lookup_resolves_to": str(lookup.resolve()), "moge2_checkpoint": moge}


def _cache_module_kernel():
    code = r'''
import importlib.util, json, sys, torch
spec = importlib.util.spec_from_file_location("raum_backends_native_profile", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.set_cache_variant("assembly")
poses = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], device="cuda")
pts = m.iproj(poses, torch.ones(1, 4, 6, device="cuda"), torch.tensor([2., 2., 3., 2.], device="cuda"))
torch.cuda.synchronize()
print(json.dumps({"z": float(pts[..., 2].mean()), "finite": bool(torch.isfinite(pts).all()),
                  "variant": m.get_cache_variant(), "raum_backends_loaded": "raum_backends" in sys.modules}))
'''
    out = subprocess.run([sys.executable, '-B', '-c', code, str(CACHE_SO)], capture_output=True, text=True, timeout=300)
    if out.returncode:
        raise RuntimeError('assembly-cache kernel process failed: ' + out.stderr[-2000:])
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res['finite'] and abs(res['z'] - 1.0) < 1e-4 and not res['raum_backends_loaded'], res
    return res


def kernels():
    import importlib.util
    import numpy as np
    import torch
    dev = torch.cuda.get_device_properties(0)
    out = {"device": dev.name, "capability": "sm_%d%d" % (dev.major, dev.minor)}
    cuda = torch.device('cuda')
    import raum_backends
    poses = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], device=cuda)  # lietorch SE3 [t, q(xyzw)]
    pts = raum_backends.iproj(poses, torch.ones(1, 4, 6, device=cuda), torch.tensor([2., 2., 3., 2.], device=cuda))
    torch.cuda.synchronize()
    assert torch.isfinite(pts).all() and abs(float(pts[..., 2].mean()) - 1.0) < 1e-4, pts[..., 2]
    out['raum_backends.iproj'] = float(pts[..., 2].mean())
    import lietorch
    X = lietorch.SE3.exp(torch.tensor([[0.1, 0., 0., 0., 0., 0.2]], device=cuda))
    M = X.inv().matrix() @ X.matrix()
    torch.cuda.synchronize()
    assert torch.allclose(M, torch.eye(4, device=cuda)[None], atol=1e-5), M
    out['lietorch_backends.SE3'] = True
    import raum_dynamics
    n, h, w, c = 2, 4, 6, 3
    u = torch.ones(n, h, w, device=cuda)
    theta = torch.zeros(c + 1, device=cuda)
    res = raum_dynamics.step(poses.repeat(n, 1).contiguous(), torch.ones(n, h, w, device=cuda),
                             torch.tensor([2., 2., 3., 2.], device=cuda), torch.rand(n, c, h, w, device=cuda),
                             u, theta, torch.tensor([0], device=cuda), torch.tensor([1], device=cuda),
                             0.1, 0.05, 0.1, 0.002, collect_losses=True)
    torch.cuda.synchronize()
    assert torch.isfinite(u).all() and torch.isfinite(theta).all() and all(torch.isfinite(t).all() for t in res)
    out['raum_dynamics.step'] = [list(t.shape) for t in res]
    from simple_knn._C import distCUDA2
    d = distCUDA2(torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], device=cuda))
    torch.cuda.synchronize()
    assert torch.isfinite(d).all() and (d > 0).all(), d
    out['simple_knn.distCUDA2'] = d.cpu().tolist()
    from diff_gaussian_rasterization import _C as dgr
    tan, zn, zf = 1.0, 0.01, 100.0
    P = torch.tensor([[1 / tan, 0, 0, 0], [0, 1 / tan, 0, 0], [0, 0, zf / (zf - zn), -zf * zn / (zf - zn)],
                      [0, 0, 1, 0]], device=cuda)
    eye = torch.eye(4, device=cuda)
    rendered = dgr.rasterize_gaussians(
        torch.zeros(3, device=cuda), torch.tensor([[0., 0., 2.]], device=cuda), torch.tensor([[1., 0., 0.]], device=cuda),
        torch.tensor([[0.9]], device=cuda), torch.full((1, 3), 0.3, device=cuda), torch.tensor([[1., 0., 0., 0.]], device=cuda),
        1.0, torch.empty(0, device=cuda), eye, P.T.contiguous(), tan, tan, 16, 16, torch.empty(0, device=cuda), 0,
        torch.zeros(3, device=cuda))
    torch.cuda.synchronize()
    num, color = rendered[0], rendered[1]
    assert num >= 1 and float(color[0, 8, 8]) > 0.1, (num, float(color[0, 8, 8]))
    out['diff_gaussian_rasterization.rasterize_gaussians'] = {"rendered": int(num), "center_red": float(color[0, 8, 8])}
    from diff_gauss import _C as dg
    from diff_gaussian_rasterization_2d import _C as d2
    means = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], device=cuda)
    for name, mod in (('diff_gauss', dg), ('diff_gaussian_rasterization_2d', d2)):
        present = mod.mark_visible(means, eye, eye)  # starts all-false: [True, False] proves the kernel ran
        torch.cuda.synchronize()
        got = present.cpu().tolist()
        assert got == [True, False], (name, got)
        out[name + '.mark_visible'] = got
    out['raum_backends_native_profile.iproj'] = _cache_module_kernel()
    spec = importlib.util.spec_from_file_location('imu_integrator_cpp', IMU_SO)
    imu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imu)
    rows = np.zeros((11, 7))
    rows[:, 0] = np.linspace(0.0, 0.1, 11)
    integ = imu.IMUIntegrator(0.0, 0.1, np.zeros(3), np.zeros(3), np.array([0., 0., -9.81]), 100.0, 2e-4, 2e-3, 1e-5, 4e-4)
    integ.integrate(rows)
    R = np.asarray(integ.get_updated_dR_matrix())
    assert np.allclose(R, np.eye(3), atol=1e-9) and abs(float(integ.dT) - 0.1) < 1e-9, (R, integ.dT)
    out['imu_integrator_cpp.integrate'] = {"dT": float(integ.dT)}
    import sophuspy
    S = sophuspy.SO3.exp(np.array([0.1, -0.2, 0.3])).matrix()
    assert np.allclose(S @ S.T, np.eye(3), atol=1e-12)
    out['sophuspy.SO3.exp'] = True
    out['max_memory_allocated_mb'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


def tensorrt_engines():
    import tensorrt as trt
    import torch
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    engine_dir = Path(os.environ.get('RAUM_ENGINE_DIR') or DATA / ('engines-sm%d%d' % (major, minor)))
    receipt = json.loads((engine_dir / 'receipt.json').read_text())
    assert receipt['tensorrt_version'] == trt.__version__, (receipt['tensorrt_version'], trt.__version__)
    assert receipt['gpu']['compute_capability'] == '%d.%d' % (major, minor), receipt['gpu']
    assert receipt['gpu']['name'] == name, ('engines built on %s, running on %s' % (receipt['gpu']['name'], name))
    lookup = SOURCE / 'pretrained_models'
    for e in ENGINES:
        assert sha256(engine_dir / e) == receipt['engines'][e]['sha256'], e
        # The runtime path the NATIVE runners open (relative to native) must be this file.
        assert (lookup / e).resolve() == (engine_dir / e).resolve() or sha256(lookup / e) == receipt['engines'][e]['sha256'], \
            '%s does not resolve to %s' % (lookup / e, engine_dir / e)
    sys.path[:0] = [str(SOURCE / 'estimator'), str(SOURCE)]
    cwd = os.getcwd()
    os.chdir(SOURCE)
    try:
        from modules.trt_runner import FeatureEncoderTrtRunner, UpdateModuleTRTRunner
        fnet = FeatureEncoderTrtRunner.try_create()
        update = UpdateModuleTRTRunner.try_create(SimpleNamespace(update=SimpleNamespace(agg=None)))
    finally:
        os.chdir(cwd)
    assert fnet is not None and update is not None, 'a NATIVE TensorRT runner fell back to PyTorch'
    feat = fnet(torch.rand(1, 1, 3, 344, 616, device='cuda'))
    n = 24
    shp = lambda c: (1, n, c, 43, 77)
    outs = update.runner.run({"net": torch.rand(*shp(128), device='cuda'), "inp": torch.rand(*shp(128), device='cuda'),
                              "corr": torch.rand(*shp(196), device='cuda'), "flow": torch.rand(*shp(4), device='cuda')})
    torch.cuda.synchronize()
    assert torch.isfinite(feat).all() and all(torch.isfinite(t).all() for t in outs)
    return {"engine_dir": str(engine_dir), "gpu": name, "receipt_gpu": receipt['gpu'],
            "fnet_output": list(feat.shape), "update_outputs": [list(t.shape) for t in outs]}


def priors():
    import torch
    sys.path[:0] = [str(SOURCE / 'estimator'), str(SOURCE)]
    from mono_priors import MoGePrior, MOGE_SHA256
    prior = MoGePrior('moge2', {}, device='cuda')
    depth, normal = prior(torch.rand(1, 3, 344, 616, device='cuda'), torch.tensor([500., 500., 308., 172.]))
    torch.cuda.synchronize()
    assert prior.checkpoint_sha256 == MOGE_SHA256['moge2'] and torch.isfinite(depth).all()
    # DINOv2-FiT3D and AlexNet must come from the staged TORCH_HOME: torch.hub downloads anything missing.
    hub = Path(os.environ['TORCH_HOME']) / 'hub' / 'checkpoints'
    staged = ('dinov2_reg_small_finetuned.pth', 'alexnet-owt-7be5be79.pth')
    missing = [name for name in staged if not (hub / name).is_file()]
    assert not missing, 'staged torch checkpoints missing under %s (torch.hub would download): %s' % (hub, missing)
    before = sorted(path.name for path in hub.iterdir())
    from dynamics import DynamicUncertainty
    dyn = DynamicUncertainty.__new__(DynamicUncertainty)  # only the real _load_model path (timm + torch.hub)
    dyn.device = torch.device('cuda')
    dyn._load_model()
    feat = dyn.model(torch.rand(1, 3, 224, 224, device='cuda'))
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lp = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to('cuda')
    img = torch.rand(1, 3, 64, 64, device='cuda')
    score = float(lp(img, img))
    torch.cuda.synchronize()
    assert torch.isfinite(feat).all() and abs(score) < 1e-4, score
    assert sorted(path.name for path in hub.iterdir()) == before, 'torch.hub wrote into %s' % hub
    return {"moge2": prior.calls[-1], "moge2_sha256": prior.checkpoint_sha256, "dinov2_fit3d_features": list(feat.shape),
            "torch_home": str(hub.parent.parent),
            "torch_checkpoints": {name: sha256(hub / name) for name in staged},
            "lpips_self": score, "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}


stage("env_imports", env_imports)
stage("native_receipts", native_receipts)
if os.environ.get("RAUM_SMOKE_SKIP_ASSETS") == "1":
    report.setdefault("skipped", []).append("assets")
else:
    stage("assets", assets)
import torch
report["cuda_available"] = torch.cuda.is_available()
if os.environ.get("RAUM_SMOKE_CPU_ONLY") == "1":
    report.setdefault("skipped", []).extend(["kernels", "tensorrt", "priors"])
    finish(0)
if not report["cuda_available"]:
    report["error"] = "no CUDA device visible (set RAUM_SMOKE_CPU_ONLY=1 for the CPU stages only)"
    finish(1)
stage("kernels", kernels)
stage("tensorrt", tensorrt_engines)
if os.environ.get("RAUM_SMOKE_SKIP_PRIORS") == "1":
    report.setdefault("skipped", []).append("priors")
else:
    stage("priors", priors)
finish(0)
PYEOF
