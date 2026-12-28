#pragma once
#include "cache_api.h"
#include <Eigen/SparseCore>
namespace native_cache {
Eigen::SparseMatrix<double> assemble(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M,bool shadow=false);
}
