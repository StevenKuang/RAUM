# Local native source and build entry points

These maintained source copies describe the kernels behind the qualified CPython
3.12 binaries. Moving the sources did **not** rebuild those binaries. The ABI
manifest separately pins unchanged binary artifacts and their original build
receipts. A future build requires a new output directory and qualification.

Use CPython 3.12, Torch 2.8.0+cu128, CUDA 12.8, `MAX_JOBS=4` and
`TORCH_CUDA_ARCH_LIST=12.0`, matching the recorded build. Never overwrite original
CPython3.10 outputs. CUDA/compiler/Python/Torch headers are toolchain dependencies.

| Components | Local entry point | Numerical headers |
| --- | --- | --- |
| Stock Estimator, LieTorch, uncertainty | `../setup.py` | `../thirdparty/eigen` (3.4.90), generated LieTorch compatibility headers via `../build_support.py` |
| Native Gaussian rasterizer | `../setup_gaussians.py` | local GLM, same generated compatibility source |
| simple-knn | `../thirdparty/simple-knn/setup.py` | local CUDA source |
| Assembly Schur cache | `assembly_cache/setup.py` | local `source/src`, local `../thirdparty/eigen_cache` (qualified cache header snapshot; includes its distinct SimplicialCholesky.h) |
| Actual-exposure IMU | `actual_exposure_imu/CMakeLists.txt` | local Sophus and `../thirdparty/eigen3_imu` (3.4.0, exact installed build headers) |
| Standalone stock IMU | `../estimator/imu_cpp/CMakeLists.txt` | local Sophus and Eigen3.4.0 |

Run setup entry points from their containing directory with the qualified
interpreter, passing fresh external `build_ext --build-temp ... --build-lib ...`
paths. The stock setup's `build_support.py` generates the same compatibility
source under its ignored `build/generated` directory; this is a deterministic
header/build adaptation already used for the qualified binary, not a numerical
optimization. Cache setup resolves sources from its own location. Configure the
IMU with `cmake -S <actual_exposure_imu> -B <fresh-external-build>`, placing the
qualified interpreter first in PATH for its pybind11 discovery; then build with
`cmake --build <fresh-external-build> -j4`. Preserve original optimization flags.
The two R3CON rasterizers have separate source receipts under `third_party/r3con`.

`python source_inventory.py <new-output.json>` from the Estimator root produces a
reviewable source inventory without rebuilding or mutating guard constants.
Refreshing trusted guards requires review of the source mapping and explicit
new variant/manifest pins; this helper does not approve new source identities.
