cmake_minimum_required(VERSION 3.10)
project(imu_integrator_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(EIGEN_IMU_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/eigen3_imu")
if(NOT EXISTS "${EIGEN_IMU_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR "Vendored Eigen3.4.0 headers missing")
endif()
find_package(OpenMP REQUIRED)
# Auto-detect pybind11 from the active Python environment (works with conda)
execute_process(
    COMMAND python -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 REQUIRED)

# ----------------------------------------------------------------------
# SOPHUS (header-only, vendored in thirdparty/Sophus — no global install)
# ----------------------------------------------------------------------
# Sophus is used header-only, so we just add its include directory rather
# than find_package()-ing a system/global install. The headers ship with the
# repository as a git submodule.
set(SOPHUS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/Sophus")
if(NOT EXISTS "${SOPHUS_INCLUDE_DIR}/sophus/so3.hpp")
    message(FATAL_ERROR
        "Sophus headers not found at ${SOPHUS_INCLUDE_DIR}.\n"
        "Restore the tracked native/thirdparty/Sophus source tree")
endif()

pybind11_add_module(imu_integrator_cpp
    imu_integrator.cpp
    imu_integrator_bindings.cpp
)

target_include_directories(imu_integrator_cpp PRIVATE ${SOPHUS_INCLUDE_DIR})
target_include_directories(imu_integrator_cpp SYSTEM PRIVATE ${EIGEN_IMU_INCLUDE_DIR})

target_link_libraries(imu_integrator_cpp
    PRIVATE OpenMP::OpenMP_CXX
)

# Aggressive optimization flags
target_compile_options(imu_integrator_cpp PRIVATE
    -O3                    # Maximum optimization
    -march=native          # Optimize for current CPU (AVX2, FMA, etc.)
    -ffast-math            # Aggressive FP optimizations (faster sin/cos/exp)
    -funroll-loops         # Unroll loops
    -ftree-vectorize       # Auto-vectorization
)

target_compile_definitions(imu_integrator_cpp PRIVATE
    EIGEN_NO_DEBUG            # Disable Eigen debug checks
    NDEBUG                   # Disable assertions
    SOPHUS_USE_BASIC_LOGGING # Avoid Sophus's optional fmt dependency (use printf logging)
    SOPHUS_DISABLE_ENSURES   # Disable Sophus runtime checks (SO3-from-matrix orthogonality
                             # check is too strict for numerically-drifted rotations; the code
                             # in imu_integrator.cpp explicitly relies on this being disabled)
)
