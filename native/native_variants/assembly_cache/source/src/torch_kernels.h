#pragma once
// These kernels use ATen tensors, not the C++ neural-network frontend. Keeping
// operator headers explicit avoids parsing all NN/Python APIs inside nvcc.
#ifndef AT_PER_OPERATOR_HEADERS
#define AT_PER_OPERATOR_HEADERS
#endif
#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorOperators.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>

// Match the tensor aliases used by upstream torch/types.h without including
// its complete generated operator catalogue. No solver code is changed.
namespace torch {
using namespace at;
constexpr auto kFloat32 = at::kFloat;
constexpr auto kFloat64 = at::kDouble;
constexpr auto kInt64 = at::kLong;
constexpr auto kInt32 = at::kInt;
}
