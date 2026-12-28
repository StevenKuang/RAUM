# docker/raum.sh setup builds this image on the ActiveBench simulator and evaluator.
# The build stage uses CUDA 12.8 and the locked CPython 3.12 environment. The
# final image carries the virtual environment and native modules, with no model
# files or run data. The launcher mounts the current sources for each command.

ARG BASE_IMAGE=localhost/activebench:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS cuda

# ---------------------------------------------------------------------- build stage
FROM ${BASE_IMAGE} AS build
ARG TORCH_CUDA_ARCH_LIST="9.0;12.0+PTX"
ARG REQUIRE_SASS=sm_90,sm_120
ARG REQUIRE_PTX=sm_120
ARG IMU_MARCH=x86-64-v3
ARG BUILD_JOBS=16
ARG UTILS3D_MOGE_URL=https://github.com/EasternJournalist/utils3d-moge.git
ARG UTILS3D_MOGE_COMMIT=62f09d58509485564e24d5d9f6aac9ee9ebc0c37
ENV DEBIAN_FRONTEND=noninteractive PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INPUT=1 PYTHONDONTWRITEBYTECODE=1
ENV VENV=/opt/venvs/active-recon-ros312 OUT=/opt/raum-native
# CUDA 12.8 toolkit (nvcc 12.8.93 = the reference build's conda cuda-nvcc 12.8.93) only in this stage.
COPY --from=cuda /usr/local/cuda-12.8 /usr/local/cuda
# Compilers as in the reference build logs: `c++` (torch's ninja compile of .cpp units, CXX unset), the
# `gcc`/`g++` nvcc picks from PATH and the IMU's c++ were Ubuntu GCC 11.5 (/opt/hostcc shims to gcc-11);
# the extension link line used CPython's sysconfig x86_64-linux-gnu-g++ = GCC 13.3 (build-essential).
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-11 g++-11 cmake git ca-certificates binutils \
 && rm -rf /var/lib/apt/lists/* \
 && /usr/local/cuda/bin/nvcc --version | grep -q 'V12.8.93' \
 && test -x /usr/local/cuda/bin/cuobjdump \
 && mkdir -p /opt/hostcc && ln -s /usr/bin/gcc-11 /opt/hostcc/gcc && ln -s /usr/bin/g++-11 /opt/hostcc/g++ \
 && ln -s /usr/bin/gcc-11 /opt/hostcc/cc && ln -s /usr/bin/g++-11 /opt/hostcc/c++ \
 && gcc-11 --version | head -1 && x86_64-linux-gnu-g++ --version | head -1 && cmake --version | head -1

COPY docker/methods/raum/locks /deps
RUN cd /deps && sha256sum -c SHA256SUMS

# Venv as on the reference machine (system python3.12, system site packages). ensurepip's pip is replaced
# by the locked pip; the venv-local inventory is compared with the reference at the end.
RUN /usr/bin/python3.12 -m venv --system-site-packages "$VENV" \
 && "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes \
      --index-url https://pypi.org/simple -r /deps/raum-bootstrap.hashes.txt \
 && "$VENV/bin/python" -m pip --version | grep -q '^pip 26.1.2 ' \
 && "$VENV/bin/python" -c "import sys; assert sys.version.startswith('3.12.'), sys.version; assert sys.prefix != sys.base_prefix"
# --ignore-installed: an apt package of the same version (system site) must not satisfy a pin;
# every locked distribution is installed into the venv, as in the reference.
RUN "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes --ignore-installed \
      --index-url https://download.pytorch.org/whl/cu128 -r /deps/raum-torch-cu128.hashes.txt \
 && "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes --ignore-installed \
      --only-binary :all: --index-url https://pypi.org/simple -r /deps/raum-pypi.hashes.txt \
 && "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes --ignore-installed \
      --index-url https://pypi.nvidia.com -r /deps/raum-nvidia.hashes.txt \
 && "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes --ignore-installed \
      --no-index --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html -r /deps/raum-pyg.hashes.txt \
 && CUDA_VISIBLE_DEVICES= "$VENV/bin/python" -c "import torch, torchvision; assert torch.__version__ == '2.8.0+cu128', torch.__version__; assert torch.version.cuda == '12.8'; assert torchvision.__version__ == '0.23.0+cu128'"
# Local builds of the reference venv, rebuilt the same way: the three PyPI sdists (antlr4 pure Python,
# sophuspy pybind11/C++, tensorrt_cu12 pure meta package; NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 keeps
# its setup.py from running pip) and utils3d-moge at the requirements-moge.txt commit.
RUN mkdir -p "$OUT/wheels" \
 && NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 "$VENV/bin/python" -m pip wheel --no-cache-dir --no-deps \
      --require-hashes --no-build-isolation --no-binary :all: --index-url https://pypi.org/simple \
      -r /deps/raum-sdist.hashes.txt -w "$OUT/wheels" \
 && git init -q /src/utils3d-moge \
 && git -C /src/utils3d-moge fetch -q --depth 1 "${UTILS3D_MOGE_URL}" "${UTILS3D_MOGE_COMMIT}" \
 && git -C /src/utils3d-moge checkout -q --detach FETCH_HEAD \
 && test "$(git -C /src/utils3d-moge rev-parse HEAD)" = "${UTILS3D_MOGE_COMMIT}" \
 && "$VENV/bin/python" -m pip wheel --no-cache-dir --no-deps --no-build-isolation /src/utils3d-moge -w "$OUT/wheels" \
 && "$VENV/bin/python" -m pip install --no-cache-dir --no-deps --ignore-installed \
      "$OUT"/wheels/antlr4_python3_runtime-4.9.3-*.whl "$OUT"/wheels/sophuspy-1.2.0-*.whl \
      "$OUT"/wheels/tensorrt_cu12-10.13.3.9-*.whl "$OUT"/wheels/utils3d_moge-1.7-*.whl \
 && cp /deps/90_activebench_mpl_namespace.pth "$VENV/lib/python3.12/site-packages/"

# Native sources: copies under /src (the repository tree is never built in). Stray local
# artifacts that the build context may carry (the pretrained_models link, build/ trees, egg-info)
# are dropped; the gate then requires every file of the native build trees to equal its pin.
COPY native /src/native
COPY third_party/r3con/native /src/r3con/native
COPY src/raum/native/abi312_v1/manifest.json /src/pins/abi312_v1-manifest.json
COPY third_party/r3con/SOURCE_MAP.json /src/pins/r3con-SOURCE_MAP.json
COPY docker/methods/raum/build /src/tools
RUN rm -rf /src/native/pretrained_models /src/native/build /src/native/*.egg-info \
           /src/r3con/native/cp312/*/build /src/r3con/native/cp312/*/*.egg-info \
 && find /src/native /src/r3con -name __pycache__ -prune -exec rm -rf {} + \
 && mkdir -p "$OUT/receipts" \
 && /usr/bin/python3 -I /src/tools/verify_sources.py --estimator /src/native --r3con /src/r3con --pins /src/pins \
      --receipt "$OUT/receipts/source-gate.json"
RUN VENV="$VENV" OUT="$OUT" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS="${BUILD_JOBS}" \
    IMU_MARCH="${IMU_MARCH}" IMU_CXX=/usr/bin/g++-11 bash /src/tools/build_native.sh
# Gates: SASS for sm_90 and sm_120 (and compute_120 PTX) in all 8 CUDA modules, CPU-only IMU and
# sophuspy without AVX-512, manifests next to the cache/IMU modules, receipts with every sha256.
RUN cd /tmp && PATH="$VENV/bin:/opt/hostcc:$PATH" CUDA_HOME=/usr/local/cuda MAX_JOBS="${BUILD_JOBS}" \
    IMU_CXX=/usr/bin/g++-11 CUDA_VISIBLE_DEVICES= "$VENV/bin/python" -I /src/tools/native_receipts.py \
      --native-root "$OUT" \
      --source-receipt "$OUT/receipts/source-gate.json" --arch-list "${TORCH_CUDA_ARCH_LIST}" \
      --require-sass "${REQUIRE_SASS}" --require-ptx "${REQUIRE_PTX}" --imu-march "${IMU_MARCH}" \
      --imu-cmake /src/native/native_variants/actual_exposure_imu_portable/CMakeLists.txt
# Package bytes were authenticated on installation. Record the installed versions
# and keep only this build's toolchain and module receipts.
RUN "$VENV/bin/python" -m pip list --path "$VENV/lib/python3.12/site-packages" --format=freeze > "$OUT/receipts/pip-freeze.txt" \
 && cp /deps/SHA256SUMS "$OUT/receipts/locks.SHA256SUMS" \
 && printf 'utils3d-moge %s %s\n' "${UTILS3D_MOGE_URL}" "${UTILS3D_MOGE_COMMIT}" > "$OUT/receipts/SOURCES.txt" \
 && rm "$OUT/receipts/source-gate.json"

# ------------------------------------------------------------------------ runtime
FROM ${BASE_IMAGE} AS method
# Beyond the evaluator layer's libraries: libSM/libICE/libuuid (opencv-python's bundled Qt xcb
# plugin), libibverbs/librdmacm (nvidia-cufile's RDMA plugin); inventory from the reference machine's ldd.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libsm6 libice6 libuuid1 libibverbs1 librdmacm1t64 libnl-3-200 libnl-route-3-200 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venvs/active-recon-ros312 /opt/venvs/active-recon-ros312
COPY --from=build /opt/raum-native /opt/raum-native
# The method directory (smoke.sh, locks, build tools, weights.json) may postdate the base image's COPY.
COPY docker/methods/raum /opt/activebench/docker/methods/raum
RUN chmod 0755 /opt/activebench/docker/methods/raum/smoke.sh \
 && chmod -R a+rX /opt/venvs/active-recon-ros312 /opt/raum-native \
 && /usr/bin/python3 -I /opt/activebench/docker/methods/raum/build/ldd_gate.py \
      /opt/venvs/active-recon-ros312 /opt/raum-native --receipt /tmp/ldd-gate.json \
 && cp /tmp/ldd-gate.json /opt/raum-native/receipts/ldd-gate.json \
 && find /opt/raum-native -type f ! -path /opt/raum-native/receipts/SHA256SUMS -print0 | sort -z \
      | xargs -0 sha256sum > /tmp/native.SHA256SUMS \
 && mv /tmp/native.SHA256SUMS /opt/raum-native/receipts/SHA256SUMS \
 && ! find /opt/raum-native -type l | grep -q .
# No global ENV: method variables are local to the job. The method's
# runtime variables (HF_HOME, HF_HUB_OFFLINE, TORCH_HOME, RAUM_NATIVE_CACHE_MODULE, RAUM_NATIVE_EXPOSURE_IMU_MODULE,
# ...) belong to the `environment:` block of the recipe a flight uses; README.md lists them.
# Build-time import check without a GPU (kernels, TensorRT engines and MoGe run in smoke.sh). The
# assembly-cache module replaces raum_backends in the worker, so the two load in separate processes.
RUN cd /tmp && CUDA_VISIBLE_DEVICES= activebench-env /opt/venvs/active-recon-ros312/bin/python -B -c "\
import sys; \
import torch, torchvision, numpy, open3d, cv2, scipy, tensorrt, torch_scatter, sophuspy, glm, lpips, timm, \
       torchmetrics, utils3d_moge, huggingface_hub, rclpy, mpl_toolkits.mplot3d; \
import raum_backends, lietorch_backends, raum_dynamics, lietorch, simple_knn._C, diff_gaussian_rasterization._C, \
       diff_gauss._C, diff_gaussian_rasterization_2d._C; \
assert torch.__version__ == '2.8.0+cu128' and numpy.__version__ == '2.2.6' and open3d.__version__ == '0.19.0'; \
assert tensorrt.__version__ == '10.13.3.9', tensorrt.__version__; \
assert sys.modules['mpl_toolkits.mplot3d'].__file__.startswith('/opt/venvs/active-recon-ros312/'); \
assert rclpy.__file__.startswith('/opt/ros/jazzy/'), rclpy.__file__; \
assert not torch.cuda.is_initialized(); \
print('raum env ok', torch.__version__, tensorrt.__version__, open3d.__version__)" \
 && CUDA_VISIBLE_DEVICES= /opt/venvs/active-recon-ros312/bin/python -B -c "\
import importlib.util, sys, torch; \
s = '.cpython-312-x86_64-linux-gnu.so'; \
mods = [importlib.util.module_from_spec(importlib.util.spec_from_file_location(n, p)) for n, p in ( \
  ('raum_backends_native_profile', '/opt/raum-native/cache/build/raum_backends_native_profile' + s), \
  ('imu_integrator_cpp', '/opt/raum-native/imu/build/imu_integrator_cpp' + s))]; \
assert 'raum_backends' not in sys.modules; \
print('native modules load', [m.__name__ for m in mods])"
LABEL org.activebench.image="raum" \
      org.activebench.methods="RAUM (agent raum)" \
      org.activebench.raum.native="/opt/raum-native (abi312_multiarch_v1 binaries, sm_90 + sm_120 + PTX compute_120)"
