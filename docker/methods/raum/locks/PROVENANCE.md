# Python package sources

The image uses Ubuntu 24.04 system CPython 3.12 with ROS 2 Jazzy.
The [Dockerfile](../Dockerfile) reads these locks directly. Each package
has a version and an allowed download hash.

| Lock | Source |
| --- | --- |
| `raum-bootstrap.hashes.txt` and `raum-pypi.hashes.txt` | PyPI wheels, including pip, setuptools and wheel |
| `raum-torch-cu128.hashes.txt` | PyTorch CUDA 12.8 index for torch, torchvision, triton and their NVIDIA libraries |
| `raum-nvidia.hashes.txt` | NVIDIA index for TensorRT libraries and Python bindings |
| `raum-pyg.hashes.txt` | PyG wheels for PyTorch 2.8 and CUDA 12.8 |
| `raum-sdist.hashes.txt` | PyPI sources for antlr4-python3-runtime, sophuspy and the TensorRT metapackage |

The build uses the pinned `utils3d-moge` Git revision in the Dockerfile and
compiles RAUM and R3CON extensions from this checkout. Source packages use
the locked build tools. `90_activebench_mpl_namespace.pth` lets the virtual
environment's Matplotlib namespace take precedence over the system package.

The installed wheel and module identities are recorded inside the image.
See [build checks](../../../../docs/BACKENDS.md).
