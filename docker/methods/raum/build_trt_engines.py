"""Build the estimator's two TensorRT engines on the selected GPU.

docker/raum.sh setup writes to /data/methods/raum/engines-sm<cc>.
The flight mount is read-only. Reuse requires matching engine bytes,
ONNX identities, GPU model, CUDA and TensorRT versions.

The recipe (mono_model moge2, PGBA off) opens exactly two engines; the update_module_partial_pgba
engine is not used (estimator.py:97 UpdateModuleTRTRunner.try_create(self.net) with pgba=False). This is the TensorRT
Python API equivalent of the upstream trtexec commands (the upstream Estimator README, Step 3):

  trtexec --onnx=droidnet_fnet.onnx --saveEngine=droidnet_fnet_fp16.engine \
          --memPoolSize=workspace:24576 --fp16 --minShapes=input:1x1x3x328x328 \
          --optShapes=input:1x1x3x368x584 --maxShapes=input:1x1x3x656x656
  trtexec --onnx=update_module_partial.onnx --saveEngine=update_module_partial_fp16.engine \
          --memPoolSize=workspace:24576 --fp16 \
          --minShapes=net:1x1x128x41x41,inp:1x1x128x41x41,corr:1x1x196x41x41,flow:1x1x4x41x41 \
          --optShapes=net:1x24x128x43x77,inp:1x24x128x43x77,corr:1x24x196x43x77,flow:1x24x4x43x77 \
          --maxShapes=net:1x60x128x82x82,inp:1x60x128x82x82,corr:1x60x196x82x82,flow:1x60x4x82x82

Engines are specific to the GPU model and the TensorRT version. A missing or unloadable engine
makes Estimator fall back to PyTorch silently, so every engine is deserialized here and run at its
min/opt/max shapes, and <out>/receipt.json records GPU, driver, TensorRT, profiles and sha256
(smoke.sh's `tensorrt` stage checks it against the running GPU).
"""
import argparse
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_MIB = 24576
ENGINES = {
    'droidnet_fnet_fp16.engine': dict(onnx='droidnet_fnet.onnx', profile={
        'input': ((1, 1, 3, 328, 328), (1, 1, 3, 368, 584), (1, 1, 3, 656, 656))}),
    'update_module_partial_fp16.engine': dict(onnx='update_module_partial.onnx', profile={
        'net': ((1, 1, 128, 41, 41), (1, 24, 128, 43, 77), (1, 60, 128, 82, 82)),
        'inp': ((1, 1, 128, 41, 41), (1, 24, 128, 43, 77), (1, 60, 128, 82, 82)),
        'corr': ((1, 1, 196, 41, 41), (1, 24, 196, 43, 77), (1, 60, 196, 82, 82)),
        'flow': ((1, 1, 4, 41, 41), (1, 24, 4, 43, 77), (1, 60, 4, 82, 82))}),
}
def onnx_pins():
    records = json.loads(Path(__file__).with_name("weights.json").read_text())
    return {Path(row["target"]).name: row["sha256"] for row in records if row["kind"] == "engine_build_input"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def gpu_info(torch):
    props = torch.cuda.get_device_properties(0)
    info = dict(name=props.name, compute_capability='%d.%d' % (props.major, props.minor),
                multiprocessors=props.multi_processor_count, total_memory_bytes=props.total_memory,
                uuid=str(getattr(props, 'uuid', '')))
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,uuid', '--format=csv,noheader', '-i', '0'],
                           capture_output=True, text=True, timeout=30)
        info['nvidia_smi'] = q.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        info['nvidia_smi'] = 'unavailable: %s' % exc
    return info


def build(trt, onnx_path, profile_shapes, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch (the only mode in TensorRT 10)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError('ONNX parse failed for %s: %s' % (onnx_path, errors))
    inputs = {network.get_input(i).name: tuple(network.get_input(i).shape) for i in range(network.num_inputs)}
    outputs = {network.get_output(i).name: tuple(network.get_output(i).shape) for i in range(network.num_outputs)}
    if set(inputs) != set(profile_shapes):
        raise ValueError('%s inputs %s do not match the documented profile %s' % (onnx_path.name, inputs, list(profile_shapes)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_MIB << 20)
    config.set_flag(trt.BuilderFlag.FP16)  # trtexec --fp16
    profile = builder.create_optimization_profile()
    for name, (lo, opt, hi) in profile_shapes.items():
        profile.set_shape(name, lo, opt, hi)
    config.add_optimization_profile(profile)
    t0 = time.monotonic()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('engine build failed for %s' % onnx_path)
    return bytes(plan), dict(inputs=inputs, outputs=outputs, build_seconds=round(time.monotonic() - t0, 2),
                             builder_optimization_level=config.builder_optimization_level)


def validate(trt, torch, path, profile_shapes, logger):
    """Deserialize and run at min/opt/max; returns I/O metadata and output finiteness."""
    runtime = trt.Runtime(logger)  # kept alive for as long as the engine is used
    engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
    if engine is None:
        raise RuntimeError('cannot deserialize ' + str(path))
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    io = {n: dict(mode=str(engine.get_tensor_mode(n)).split('.')[-1], dtype=str(engine.get_tensor_dtype(n)).split('.')[-1])
          for n in names}
    runs = {}
    stream = torch.cuda.current_stream()
    for label, idx in (('min', 0), ('opt', 1), ('max', 2)):
        buffers = {}
        for n in names:
            if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                shape = profile_shapes[n][idx]
                context.set_input_shape(n, shape)
                buffers[n] = torch.rand(*shape, device='cuda', dtype=torch.float32)
        for n in names:
            if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                shape = tuple(context.get_tensor_shape(n))
                dtype = {'FLOAT': torch.float32, 'HALF': torch.float16}[io[n]['dtype']]
                buffers[n] = torch.empty(shape, device='cuda', dtype=dtype)
        for n in names:
            context.set_tensor_address(n, buffers[n].data_ptr())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('execution failed at %s shapes' % label)
        stream.synchronize()
        runs[label] = {n: dict(shape=list(buffers[n].shape), finite=bool(torch.isfinite(buffers[n]).all()))
                       for n in names if io[n]['mode'] == 'OUTPUT'}
        if not all(v['finite'] for v in runs[label].values()):
            raise RuntimeError('non-finite output at %s shapes: %s' % (label, runs[label]))
    return dict(io=io, runs=runs)


def verify_engines(directory, gpu, tensorrt_version, torch_cuda):
    """Verify both plans against the deployed GPU, runtime and published graphs."""
    data = json.loads((directory / 'receipt.json').read_text())
    if data.get('schema') != 'raum_trt_engines_v1' or set(data.get('engines', {})) != set(ENGINES):
        raise ValueError(f'Incomplete engine receipt under {directory}')
    for key in ('name', 'compute_capability'):
        if data['gpu'].get(key) != gpu[key]:
            raise ValueError(f"GPU {key} mismatch in {directory}. Build engines for this device.")
    if data.get('tensorrt_version') != tensorrt_version or data.get('torch_cuda') != torch_cuda:
        raise ValueError(f"TensorRT or CUDA version mismatch in {directory}. Rebuild the engines.")
    pins = onnx_pins()
    for name, spec in ENGINES.items():
        path, entry = directory / name, data['engines'][name]
        if (entry.get('onnx_sha256') != pins[spec['onnx']] or path.is_symlink() or
                not path.is_file() or path.stat().st_size != entry.get('bytes') or
                sha256(path) != entry.get('sha256')):
            raise ValueError(f"Engine or ONNX identity mismatch: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onnx-dir', type=Path, default=Path('/data/methods/raum/onnx'))
    parser.add_argument('--out', type=Path, help='default: engines-smNN beside the onnx directory')
    parser.add_argument('--verify-only', action='store_true', help='check the existing plans and print their directory')
    args = parser.parse_args(argv)
    import tensorrt as trt
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA device visible')
    torch.cuda.init()
    gpu = gpu_info(torch)
    if args.out is None:
        args.out = args.onnx_dir.parent / ('engines-sm' + gpu['compute_capability'].replace('.', ''))
    if args.verify_only or (args.out.exists() and any(args.out.iterdir())):
        try:
            verify_engines(args.out, gpu, trt.__version__, torch.version.cuda)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(f"{exc}. Existing engines will not be overwritten.")
        print(args.out)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    receipt = dict(schema='raum_trt_engines_v1', created=datetime.datetime.now().astimezone().isoformat(),
                   host=socket.gethostname(), slurm_job=os.environ.get('SLURM_JOB_ID'),
                   tensorrt_version=trt.__version__, torch=torch.__version__, torch_cuda=torch.version.cuda,
                   gpu=gpu, workspace_mib=WORKSPACE_MIB, precision='fp16 (BuilderFlag.FP16, as trtexec --fp16)',
                   builder='TensorRT Python API (no trtexec in the pip TensorRT wheels)',
                   script=str(Path(__file__).resolve()), script_sha256=sha256(__file__), engines={})
    pins = onnx_pins()
    for engine_name, spec in ENGINES.items():
        onnx_path = args.onnx_dir / spec['onnx']
        digest = sha256(onnx_path)
        if digest != pins[spec['onnx']]:
            raise SystemExit('%s sha256 %s differs from the published ONNX file %s' % (onnx_path, digest, pins[spec['onnx']]))
        plan, meta = build(trt, onnx_path, spec['profile'], logger)
        out = args.out / engine_name
        with open(out, 'xb') as f:
            f.write(plan)
        check = validate(trt, torch, out, spec['profile'], logger)
        receipt['engines'][engine_name] = dict(
            sha256=sha256(out), bytes=out.stat().st_size, onnx=str(onnx_path), onnx_sha256=digest,
            profile={k: dict(min=list(v[0]), opt=list(v[1]), max=list(v[2])) for k, v in spec['profile'].items()},
            **meta, validation=check)
        print('%s: %s (%.1f s)' % (engine_name, receipt['engines'][engine_name]['sha256'], meta['build_seconds']), flush=True)
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(dict(out=str(args.out), gpu=gpu['name'], cc=gpu['compute_capability'], tensorrt=trt.__version__),
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
