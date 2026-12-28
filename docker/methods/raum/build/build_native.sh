#!/usr/bin/env bash
# Native extensions of the raum method, built in the image's build stage from /src copies.
# Build from the current, checked compiler inputs.
#   1. native estimator stock kernels      native/setup.py            bdist_wheel
#   2. native estimator Gaussian kernels   native/setup_gaussians.py  bdist_wheel
#   3. R3CON rasterizers         third_party/r3con/native/cp312/{diff-gaussian-rasterization_2d,
#                                360-dn-diff-gaussian-rasterization}     pip wheel --no-build-isolation
#   4. assembly cache            native_variants/assembly_cache/setup.py build_ext --build-lib <out>/cache/build
#   5. actual-exposure IMU       native_variants/actual_exposure_imu    cmake Release (-march deviation, below)
#   6. pip install --no-deps of the wheels of 1-3
# Toolchain as the reference logs show: nvcc 12.8.93 with gcc/g++ 11 from PATH as its host compiler (no
# -ccbin), .cpp units compiled by torch's ninja with `c++` = GCC 11, extensions linked by CPython's
# sysconfig x86_64-linux-gnu-g++ = GCC 13, IMU with g++-11.
# Deviations: TORCH_CUDA_ARCH_LIST (multi-arch) and the IMU's -march=native -> -march=$IMU_MARCH.
# Required environment: VENV, OUT, TORCH_CUDA_ARCH_LIST, MAX_JOBS, IMU_MARCH, IMU_CXX.
set -euo pipefail
: "${VENV:?}" "${OUT:?}" "${TORCH_CUDA_ARCH_LIST:?}" "${MAX_JOBS:?}" "${IMU_MARCH:?}" "${IMU_CXX:?}"
PY="$VENV/bin/python"
LOGS="$OUT/receipts/logs"
mkdir -p "$OUT/wheels" "$OUT/cache/build" "$OUT/imu/build" "$LOGS" /src/build
export PATH="$VENV/bin:/opt/hostcc:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda CUDACXX=/usr/local/cuda/bin/nvcc TORCH_CUDA_ARCH_LIST MAX_JOBS
unset CC CXX CFLAGS CXXFLAGS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
for tool in gcc g++ cc c++; do  # nvcc's host compiler and torch's ninja `c++` resolve to GCC 11
  test "$(command -v $tool)" = "/opt/hostcc/$tool"
  case "$($tool -dumpfullversion)" in 11.*) ;; *) echo "$tool is not GCC 11" >&2; exit 1 ;; esac
done
case "$(x86_64-linux-gnu-g++ -dumpfullversion)" in 13.*) ;; *) echo 'link compiler is not GCC 13' >&2; exit 1 ;; esac
test "$(readlink -f "$(command -v python)")" = "$(readlink -f "$PY")"

# cicc occasionally emitted bad PTX on the reference machine (scripts/envs/common.sh retries 3x).
attempt() {  # attempt <log> <clean-dir> <command...>
  local log=$1 clean=$2; shift 2
  for i in 1 2 3; do
    if "$@" > "$LOGS/$log.$i.log" 2>&1; then return 0; fi
    echo "attempt $i of $log failed:"; tail -40 "$LOGS/$log.$i.log"; rm -rf "$clean"
  done
  echo "FAILED: $log" >&2; return 1
}

cd /src/native
attempt estimator-stock /src/native/build "$PY" setup.py bdist_wheel --dist-dir "$OUT/wheels"
attempt estimator-gaussians /src/native/build "$PY" setup_gaussians.py bdist_wheel --dist-dir "$OUT/wheels"
for source in diff-gaussian-rasterization_2d 360-dn-diff-gaussian-rasterization; do
  attempt "$source" "/src/r3con/native/cp312/$source/build" \
    "$PY" -m pip wheel -v --no-cache-dir --no-build-isolation --no-deps "/src/r3con/native/cp312/$source" --wheel-dir "$OUT/wheels"
done
cd /src/native/native_variants/assembly_cache
attempt cache /src/build/cache-temp \
  "$PY" setup.py build_ext --build-temp /src/build/cache-temp --build-lib "$OUT/cache/build"

# IMU: a sibling copy of the maintained source dir (same depth, so ../../thirdparty resolves the
# same Sophus / Eigen 3.4.0 headers) whose CMakeLists.txt differs only in the -march option.
IMU_SRC=/src/native/native_variants/actual_exposure_imu
IMU_BUILD_SRC=/src/native/native_variants/actual_exposure_imu_portable
cp -a "$IMU_SRC" "$IMU_BUILD_SRC"
test "$(grep -c -- '-march=native' "$IMU_BUILD_SRC/CMakeLists.txt")" = 1
sed -i "s/-march=native /-march=$IMU_MARCH /" "$IMU_BUILD_SRC/CMakeLists.txt"
test "$(grep -c -- "-march=$IMU_MARCH " "$IMU_BUILD_SRC/CMakeLists.txt")" = 1
diff -u "$IMU_SRC/CMakeLists.txt" "$IMU_BUILD_SRC/CMakeLists.txt" > "$OUT/receipts/imu-cmake.diff" || true
test "$(grep -c '^[-+][^-+]' "$OUT/receipts/imu-cmake.diff")" = 2
cmake -S "$IMU_BUILD_SRC" -B /src/build/imu -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$IMU_CXX" \
  -DPYTHON_EXECUTABLE="$PY" -DPython_EXECUTABLE="$PY" > "$LOGS/imu-config.log" 2>&1 \
  || { tail -60 "$LOGS/imu-config.log"; exit 1; }
cmake --build /src/build/imu -j"$MAX_JOBS" -- VERBOSE=1 > "$LOGS/imu-build.log" 2>&1 \
  || { tail -60 "$LOGS/imu-build.log"; exit 1; }
grep -q -- "-march=$IMU_MARCH" "$LOGS/imu-build.log"
if grep -q -- '-march=native' "$LOGS/imu-build.log"; then echo 'IMU built with -march=native' >&2; exit 1; fi
install -m 0755 /src/build/imu/imu_integrator_cpp.cpython-312-x86_64-linux-gnu.so "$OUT/imu/build/"
cp "$IMU_BUILD_SRC/CMakeLists.txt" "$OUT/receipts/imu-CMakeLists.built.txt"

"$PY" -m pip install --no-cache-dir --no-deps --ignore-installed \
  "$OUT"/wheels/raum_native_kernels-0.1.0-cp312-cp312-linux_x86_64.whl \
  "$OUT"/wheels/raum_gaussian_kernels-0.1.0-cp312-cp312-linux_x86_64.whl \
  "$OUT"/wheels/diff_gaussian_rasterization_2d-0.0.0-cp312-cp312-linux_x86_64.whl \
  "$OUT"/wheels/diff_gauss-1.0.10.0-cp312-cp312-linux_x86_64.whl > "$LOGS/install-native.log" 2>&1 \
  || { tail -40 "$LOGS/install-native.log"; exit 1; }
# Exact gencode flags nvcc received (one line per distinct set), for the receipt.
grep -ho -- '-gencode[= ][^ ]*' "$LOGS"/*.log | sort | uniq -c > "$OUT/receipts/gencode-flags.txt" || true
cat "$OUT/receipts/gencode-flags.txt"
