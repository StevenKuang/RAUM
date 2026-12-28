from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source'
setup(name='raum-assembly-schur-cache',version='0.1.0',ext_modules=[CUDAExtension('raum_backends_native_profile',
include_dirs=[str(SRC/'src'),str(ROOT.parents[1]/'thirdparty/eigen_cache'),str(Path(CUDA_HOME)/'targets/x86_64-linux/include')],
sources=[str(SRC/'src'/name) for name in ('viba.cpp','sparse_block.cpp','cache_runtime.cpp','cache_bindings.cpp','viba_kernels.cu','correlation_kernels.cu','altcorr_kernel.cu')],
extra_compile_args={'cxx':['-O3'],'nvcc':['-O3']})],cmdclass={'build_ext':BuildExtension})
