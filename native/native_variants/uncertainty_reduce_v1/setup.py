from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
root = Path(__file__).resolve().parent
# The qualified conda CUDA 12.8 toolkit stores headers/libraries here rather
# than CUDA_HOME/include. CUDA_HOME is selected explicitly by the parent.
target = Path(CUDA_HOME) / 'targets' / 'x86_64-linux' if CUDA_HOME else None
include_dirs = [str(target / 'include')] if target else []
library_dirs = [str(target / 'lib')] if target else []
setup(name='raum_dynamics_reduce_v1', packages=[], ext_modules=[CUDAExtension(
    'raum_dynamics_reduce_v1',
    [str(root / 'uncertainty.cpp'), str(root / 'uncertainty_kernels.cu')],
    include_dirs=include_dirs, library_dirs=library_dirs,
    extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3']})],
    cmdclass={'build_ext': BuildExtension})
