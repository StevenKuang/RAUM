from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="raum_dynamics", packages=[], ext_modules=[CUDAExtension(
    "raum_dynamics", ["src/uncertainty.cpp", "src/uncertainty_kernels.cu"],
    extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]})],
    cmdclass={"build_ext": BuildExtension})
