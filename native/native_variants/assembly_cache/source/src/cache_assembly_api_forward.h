#pragma once
#include "torch_kernels.h"
#include <vector>
namespace native_cache {std::vector<torch::Tensor> assembly_shadow_csc(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M);}
