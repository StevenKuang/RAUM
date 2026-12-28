#pragma once
#include "torch_kernels.h"
#include <memory>
#include <tuple>

// The sparse CPU solver is kept out of nvcc's device/template parser.
class SparseBlock {
  struct Impl;
  std::shared_ptr<Impl> impl;
  explicit SparseBlock(std::shared_ptr<Impl> value);
public:
  SparseBlock(int N, int M);
  SparseBlock(const SparseBlock& other);
  SparseBlock& operator=(const SparseBlock& other);
  SparseBlock(SparseBlock&&) = default;
  SparseBlock& operator=(SparseBlock&&) = default;
  void update_lhs(torch::Tensor As, torch::Tensor ii, torch::Tensor jj);
  void update_rhs(torch::Tensor bs, torch::Tensor ii);
  SparseBlock operator-(const SparseBlock& other) const;
  std::tuple<torch::Tensor, torch::Tensor> get_dense();
  torch::Tensor solve(float lm=0.0001, float ep=0.1);
};
