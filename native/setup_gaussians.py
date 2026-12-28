"""Build pinned Gaussian dependencies with minimal tensor headers."""
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from build_support import gaussian_sources

ROOT = Path(__file__).resolve().parent
knn = gaussian_sources(ROOT, 'simple-knn', ['spatial.cu', 'simple_knn.cu', 'ext.cpp'])
raster = gaussian_sources(ROOT, 'diff-gaussian-rasterization', [
    'cuda_rasterizer/rasterizer_impl.cu', 'cuda_rasterizer/forward.cu',
    'cuda_rasterizer/backward.cu', 'rasterize_points.cu', 'ext.cpp'])
setup(name='raum-gaussian-kernels', version='0.1.0',
      packages=['simple_knn', 'diff_gaussian_rasterization'],
      package_dir={'simple_knn': 'thirdparty/simple-knn/simple_knn',
                   'diff_gaussian_rasterization': 'thirdparty/diff-gaussian-rasterization/diff_gaussian_rasterization'},
      ext_modules=[
          CUDAExtension('simple_knn._C', sources=knn,
                        include_dirs=[str(ROOT/'src')]),
          CUDAExtension('diff_gaussian_rasterization._C', sources=raster,
                        include_dirs=[str(ROOT/'src'), str(ROOT/'thirdparty/diff-gaussian-rasterization/third_party/glm')]),
      ], cmdclass={'build_ext': BuildExtension})
