"""Generate header-only compatibility edits without dirtying submodules."""
from pathlib import Path


def lietorch_sources(root):
    root = Path(root)
    original = root/'thirdparty/lietorch_5090/lietorch'
    generated = root/'build/generated/lietorch'
    for folder in ['include', 'src']:
        for source in (original/folder).rglob('*'):
            if source.suffix not in ('.h', '.hpp', '.cpp', '.cu'):
                continue
            data = source.read_text().replace('#include <torch/extension.h>', '#include "torch_kernels.h"')
            if source.name == 'lietorch.cpp':
                data = '#include <torch/csrc/utils/pybind.h>\n' + data
            if source.name == 'lietorch_cpu.cpp':
                data = '#include <ATen/Parallel.h>\n' + data
            target = generated/source.relative_to(original)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_text() != data:
                target.write_text(data)
    sources = [str((generated/'src'/name).relative_to(root)) for name in
               ['lietorch.cpp', 'lietorch_gpu.cu', 'lietorch_cpu.cpp']]
    return sources, str(generated/'include')


def gaussian_sources(root, project, names):
    root = Path(root)
    original = root/'thirdparty'/project
    generated = root/'build/generated'/project
    for directory in [original, original/'cuda_rasterizer']:
        if not directory.is_dir():
            continue
        for source in directory.iterdir():
            if source.suffix not in ('.h', '.hpp', '.cuh', '.cpp', '.cu'):
                continue
            data = source.read_text().replace('#include <torch/extension.h>',
                '#include "torch_kernels.h"\n#include <ATen/ops/full.h>\n#include <ATen/ops/empty.h>')
            if 'PYBIND11_MODULE' in data:
                data = '#include <torch/csrc/utils/pybind.h>\n'+data
            if source.name == 'rasterizer_impl.h':
                data = '#include <cstdint>\n'+data
            target = generated/source.relative_to(original)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_text() != data:
                target.write_text(data)
    return [str((generated/name).relative_to(root)) for name in names]
