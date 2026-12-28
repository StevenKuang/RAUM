"""Native Estimator + LieTorch + DROID-W uncertainty extensions for this workspace."""
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
from build_support import lietorch_sources

ROOT = Path(__file__).resolve().parent
eigen = str(ROOT / 'thirdparty/eigen')
lie_sources, lie_include = lietorch_sources(ROOT)
kernel_include = str(ROOT / 'src')
cuda_headers = str(Path(CUDA_HOME) / 'targets/x86_64-linux/include')

setup(
    name='raum-native-kernels',
    version='0.1.0',
    packages=['lietorch'],
    package_dir={'lietorch': 'thirdparty/lietorch_5090/lietorch'},
    ext_modules=[
        CUDAExtension('raum_backends',
            include_dirs=[eigen, kernel_include],
            sources=['src/viba.cpp', 'src/sparse_block.cpp', 'src/viba_kernels.cu',
                     'src/correlation_kernels.cu', 'src/altcorr_kernel.cu'],
            extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3']}),
        CUDAExtension('lietorch_backends',
            include_dirs=[eigen, lie_include, kernel_include, cuda_headers],
            sources=lie_sources,
            extra_compile_args={'cxx': ['-O2'], 'nvcc': ['-O2']}),
        CUDAExtension('raum_dynamics', sources=['src/uncertainty.cpp', 'src/uncertainty_kernels.cu'],
            extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3']}),
    ],
    cmdclass={'build_ext': BuildExtension},
)
