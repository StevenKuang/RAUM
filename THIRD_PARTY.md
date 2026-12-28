# Third-party material

`LICENSE` (MIT) covers the code written for RAUM: `src/`, `configs/`, `scripts/`, `tests/`, `docs/`,
`docker/`. It does not cover the material below, which keeps its own terms. Several components are
licensed for non-commercial research use only; check them before any other use.

## Contained in this tree

RAUM's native estimator (`native/`) and the R3CON fork (`third_party/r3con/`) are ordinary directories with their
upstream license files. `third_party/r3con/SOURCE_MAP.json`, `docs/METHOD.md` and the section "Origin of
`native/`" below record where the files come from.

| Path | What it is | License / terms |
| --- | --- | --- |
| `native/` | RAUM's RGB + IMU estimator, derived from VIGS-SLAM (`cvg/VIGS-SLAM`, commit `22ffe24c`), with parts ported from DROID-W (`MoyangLi00/DROID-W`, commit `c3414af6`) and files written for RAUM; file by file in "Origin of `native/`" below | Apache-2.0 (`native/LICENSE`, the license file of VIGS-SLAM); the parts named below keep their own terms |
| `native/thirdparty/diff-gaussian-rasterization/`, `native/thirdparty/simple-knn/`, `native/estimator/gaussian/` (except `utils/sh_utils.py`) | Gaussian rasterizer, k-nearest-neighbor kernels and Gaussian-splatting model code | Inria / MPII Gaussian-Splatting License: non-commercial research and evaluation only (`LICENSE.md` in each directory) |
| `native/thirdparty/eigen/`, `eigen3_imu/`, `eigen_cache/`, `native/thirdparty/lietorch*/eigen/` | Eigen, three pinned copies used by the three native builds | MPL-2.0, with the parts listed in each `COPYING.README` under BSD, Apache-2.0 and LGPL |
| `native/thirdparty/lietorch/`, `lietorch_5090/` | LieTorch | BSD-3-Clause (`LICENSE`) |
| `native/thirdparty/Sophus/` | Sophus | MIT (`LICENSE.txt`) |
| `native/thirdparty/MoGe/` | MoGe monocular geometry (runtime source) | MIT, Microsoft (`LICENSE`); the weights have their own terms, below |
| `third_party/r3con/` | R3CON (`jkff00/R3CON`) at `c3f5778a`: renderability, mapping and planning components | MIT (`third_party/r3con/LICENSE`) |
| `third_party/r3con/envs/360-dn-diff-gaussian-rasterization/`, `third_party/r3con/native/cp312/*` | Gaussian rasterizers (the upstream build source and the two qualified CPython 3.12 build trees), each with a copy of GLM | Inria / MPII Gaussian-Splatting License, non-commercial (`LICENSE.md`); GLM: `third_party/glm/copying.txt` |
| `docker/methods/raum/locks/` | Package lists and hashes of the method environment; they name third-party packages and contain none | each package's own terms |

## Origin of `native/`

`native/` is derived from the published projects below. Their license texts and copyright notices are kept
unchanged: in `native/LICENSE`, in `native/licenses/`, in the license files of the directories named below and in
the headers of the files that carry them.

| Origin | Files in `native/` | License / terms |
| --- | --- | --- |
| VIGS-SLAM (`cvg/VIGS-SLAM`, commit `22ffe24c`) | the estimator: `estimator/` (tracking front end and back end, factor graph, depth video, pose-graph buffer, motion filter, inertial factors, Gaussian mapping back end, utilities), `src/` (bundle adjustment and correlation kernels), `estimator/imu_cpp/` and its copy in `native_variants/actual_exposure_imu/`, `setup.py`, `demo.py`, `demo_stream.py`, `config/`, `calib/`, `environment_5090.yaml`; 80 files, 25 of them changed for RAUM | Apache-2.0 (`native/LICENSE`) |
| HI-SLAM2 (`Willyzw/HI-SLAM2`) and DROID-SLAM (`princeton-vl/DROID-SLAM`), adapted by VIGS-SLAM | the tracking, factor-graph, depth-video and geometry code (`estimator/geom/`), the correspondence network (`estimator/modules/`) and the CUDA kernels in `src/` | BSD-3-Clause, Copyright (c) 2021, Princeton Vision & Learning Lab (`native/licenses/DROID-SLAM-LICENSE`; the license file of HI-SLAM2 has the same text and notice) |
| 3D Gaussian Splatting (Inria, MPII), adapted by HI-SLAM2 and VIGS-SLAM | `estimator/gaussian/`: `renderer/__init__.py`, `scene/gaussian_model.py`, `utils/general_utils.py`, `utils/graphics_utils.py`, `utils/loss_utils.py`, `utils/depth_normal.py` (camera rays, depth-to-normal and the normal-prior loss, after 2D Gaussian splatting), `__init__.py`; `thirdparty/diff-gaussian-rasterization/`, `thirdparty/simple-knn/` | Gaussian-Splatting License: non-commercial research and evaluation only (`LICENSE.md` in those directories) |
| PlenOctree | `estimator/gaussian/utils/sh_utils.py` | BSD-2-Clause, Copyright 2021 The PlenOctree Authors (header of the file) |
| DROID-W (`MoyangLi00/DROID-W`, commit `c3414af6`) | ported for RAUM: `estimator/dynamics.py`, `estimator/util/all_frame_mapping.py`, `src/uncertainty.cpp`, `src/uncertainty_kernels.cu` and their copies in `native_variants/` | Apache-2.0 (`native/licenses/DROID-W-LICENSE`); the SE(3) helpers in the kernels: DROID-SLAM's BSD-3-Clause (file headers) |
| vendored libraries | `thirdparty/eigen/`, `thirdparty/lietorch/`, `thirdparty/lietorch_5090/` (a LieTorch build variant published with VIGS-SLAM), `thirdparty/Sophus/`, `thirdparty/simple-knn/`, `thirdparty/diff-gaussian-rasterization/` (as in VIGS-SLAM); `thirdparty/eigen3_imu/`, `thirdparty/eigen_cache/`, `thirdparty/MoGe/` (added for RAUM) | the license file in each directory (table above) |
| written for RAUM | the other files: the worker modules `native_*.py`, `streaming/`, `runtime_variants/`, the build variants in `native_variants/`, `src/sparse_block.*`, `estimator/mono_priors.py` and the added modules of `estimator/util/`, among them the Gaussian mapper's keyframe view, pose retraction and RGB-D mapping loss (`keyframe_view.py`, `se3_retraction.py`, `mapping_loss.py`); in `estimator/gs_backend.py` the mapping step (`map` and its helpers, `set_hyperparams`, `reset`) and in `estimator/util/utils.py` the logging helper | distributed with `native/` under its terms |

Files that come from VIGS-SLAM or DROID-W are modified files in the sense of the Apache License 2.0, section 4(b):
they carry the changes recorded in `native/runtime_variants/`, and on 2026-12-04 the names of the package, its main
module and class, the C++ sources, the compiled modules, the environment variables and the record schemas were
changed to RAUM's names. That rename changes names only; the code, its numbers and its order of operations are
unchanged, and the compiled modules built from the renamed sources have the same code as those built before.

## Not in this tree

| Material | Declared in | License / terms |
| --- | --- | --- |
| DROID-SLAM network weights (`droid.pth`) | `docker/methods/raum/weights.json` | see upstream (princeton-vl/DROID-SLAM) |
| MoGe-2 weights (`Ruicheng/moge-2-vitl-normal`) | `docker/methods/raum/weights.json` | see the model card |
| DINOv2-FiT3D checkpoint | `docker/methods/raum/weights.json` | see upstream |
| torchvision AlexNet for LPIPS | `docker/methods/raum/weights.json` | BSD-3-Clause code; ImageNet-trained weights, ImageNet terms apply |
| TensorRT engines | built per GPU from the ONNX exports (`docker/methods/raum/build_trt_engines.py`) | derived from the weights above; NVIDIA TensorRT terms for the runtime |
| PyTorch, CUDA, TensorRT, ROS 2 Jazzy and the Python packages of the method environment | `docker/methods/raum/locks/` | each project's own terms |
| ActiveBench, its scenes and the comparison baselines | the ActiveBench repository (`THIRD_PARTY.md` there) | as stated there |

Licenses of upstream code and data are unchanged by this repository's license.
