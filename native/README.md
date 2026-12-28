# RAUM's native estimator

This directory is the RGB + IMU estimator that RAUM runs during a flight: dense visual–inertial bundle adjustment
over learned correspondences, pre-integrated inertial factors, a learned per-pixel reliability that down-weights
inconsistent image features (people and objects that move), and the Gaussian map that the planner reads. It is
derived from published projects under their licenses; `THIRD_PARTY.md` at the top of this repository names them,
their licenses and which files come from which project.

The image's worker adds `native/estimator` and `native/` to `sys.path`,
verifies its estimator modules against the installed record, then calls
the estimator through `native_worker.py`.

## Layout

| Path | What it is |
| --- | --- |
| `estimator/` | the estimator in Python: tracking front end and back end, factor graph, depth video, IMU, Gaussian mapping, monocular priors; the class `Estimator` is in `estimator/estimator.py` |
| `src/` | C++ / CUDA sources of the compiled modules: `viba.cpp`, `viba_kernels.cu` (visual–inertial bundle adjustment), correlation and uncertainty kernels |
| `setup.py` | builds `raum_backends`, `raum_dynamics` and `lietorch_backends` (with the `lietorch` package) |
| `setup_gaussians.py` | builds the Gaussian rasterizer and the nearest-neighbor kernels from `thirdparty/` |
| `native_variants/` | build variants the record names: `assembly_cache/` (the module `raum_backends_native_profile` that flights load), `actual_exposure_imu/` (the IMU module `imu_integrator_cpp`), `uncertainty_reduce_v1/` |
| `runtime_variants/` | records of the Python-level changes made for RAUM, each with its receipt |
| `native_*.py` | RAUM's worker modules: the JSONL bridge, the cached and inertial workers, the frame selection and the joint-state publication |
| `config/`, `calib/` | estimator configurations; RAUM's own is `configs/raum_native.yaml` |
| `thirdparty/` | vendored libraries, each in its own directory with its license: Eigen (three pinned copies), LieTorch (two), Sophus, MoGe, simple-knn, diff-gaussian-rasterization |
| `LICENSE`, `licenses/` | the license of the integration (Apache-2.0) and those of the projects it carries (`THIRD_PARTY.md`) |

## Building

Run `docker/raum.sh setup` from the repository root. The [build script](../docker/methods/raum/build/build_native.sh)
compiles in the image. [Setup](../docs/BACKENDS.md) binds the worker to the installed modules.

## Weights

The launcher creates `pretrained_models/` in the temporary flight directory.
It points to the verified DROID network and two local TensorRT engines. The
MoGe-2 loader checks its own checkpoint before loading. See the
[weight catalog](../docker/methods/raum/weights.json).
