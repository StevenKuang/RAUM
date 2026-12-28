/*
 * DROID-W uncertainty kernels ported from MoyangLi00/DROID-W,
 * c3414af6047d06bafc1a6645d09f23247f3b2cdc, src/lib/droid_kernels.cu.
 * DROID-W contributions: Apache-2.0; see licenses/DROID-W-LICENSE.
 * SE3 helpers: Copyright (c) 2021 Princeton Vision & Learning Lab,
 * BSD-3-Clause; see licenses/DROID-SLAM-LICENSE.
 * Adaptations: independent uncertainty step (no pose solver replacement), local
 * frame indexing, current CUDA stream, stable softplus and checked tensor shapes.
 */
#define AT_PER_OPERATOR_HEADERS
#include <ATen/core/Tensor.h>
#include <ATen/TensorOperators.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#define MIN_DEPTH 0.25
#define THREADS 256
#define GPU_1D_KERNEL_LOOP(k, n) for (size_t k = threadIdx.x; k<n; k += blockDim.x)
namespace {
__device__ void
actSO3(const float *q, const float *X, float *Y) {
  float uv[3];
  uv[0] = 2.0 * (q[1]*X[2] - q[2]*X[1]);
  uv[1] = 2.0 * (q[2]*X[0] - q[0]*X[2]);
  uv[2] = 2.0 * (q[0]*X[1] - q[1]*X[0]);

  Y[0] = X[0] + q[3]*uv[0] + (q[1]*uv[2] - q[2]*uv[1]);
  Y[1] = X[1] + q[3]*uv[1] + (q[2]*uv[0] - q[0]*uv[2]);
  Y[2] = X[2] + q[3]*uv[2] + (q[0]*uv[1] - q[1]*uv[0]);
}

__device__  void
actSE3(const float *t, const float *q, const float *X, float *Y) {
  actSO3(q, X, Y);
  Y[3] = X[3];
  Y[0] += X[3] * t[0];
  Y[1] += X[3] * t[1];
  Y[2] += X[3] * t[2];
}

__device__ void
relSE3(const float *ti, const float *qi, const float *tj, const float *qj, float *tij, float *qij) {
  qij[0] = -qj[3] * qi[0] + qj[0] * qi[3] - qj[1] * qi[2] + qj[2] * qi[1],
  qij[1] = -qj[3] * qi[1] + qj[1] * qi[3] - qj[2] * qi[0] + qj[0] * qi[2],
  qij[2] = -qj[3] * qi[2] + qj[2] * qi[3] - qj[0] * qi[1] + qj[1] * qi[0],
  qij[3] =  qj[3] * qi[3] + qj[0] * qi[0] + qj[1] * qi[1] + qj[2] * qi[2],

  actSO3(qij, ti, tij);
  tij[0] = tj[0] - tij[0];
  tij[1] = tj[1] - tij[1];
  tij[2] = tj[2] - tij[2];
}

__global__ void uncertainty_update_kernel(
    at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> uncertainties,
    at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> temp_y_cdot,
    const at::PackedTensorAccessor32<float,4,at::RestrictPtrTraits> dino_feats,
    const at::PackedTensorAccessor32<float,1,at::RestrictPtrTraits> affine_weights,
    const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> inds)
{
  const int idx = inds[blockIdx.x];
  const int ht = uncertainties.size(1);
  const int wd = uncertainties.size(2);
  const int dim_feat = dino_feats.size(1);
  for (int k=threadIdx.x; k<ht*wd; k+=blockDim.x) {   // blockDim.x should be 256
    float tmp = 0.0;
    for (int c = 0; c < dim_feat; ++c) {
      tmp += affine_weights[c] * dino_feats[idx][c][k/wd][k%wd];
    }
    tmp += affine_weights[dim_feat];
    temp_y_cdot[idx][k/wd][k%wd] = tmp;
    float z = tmp - logf(1.1f);
    float uncer = logf(1.1f) + fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)));  // softplus to ensure positivity + log(1.1) to constrain min(uncer) > 1e-1
    uncertainties[idx][k/wd][k%wd] = uncer;
  }
}

__global__ void dino_feats_projective_transform_kernel(
  const at::PackedTensorAccessor32<float,4,at::RestrictPtrTraits> target,
  const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> uncertainties,
  const at::PackedTensorAccessor32<float,4,at::RestrictPtrTraits> dino_feats,
  const at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> poses,
  const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> disps,
  const at::PackedTensorAccessor32<float,1,at::RestrictPtrTraits> intrinsics,
  const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> ii,
  const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> jj,
  at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> Jii_data,
  at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> Jjj_data,
  at::PackedTensorAccessor32<float,1,at::RestrictPtrTraits> kf_count,
  at::PackedTensorAccessor32<float,1,at::RestrictPtrTraits> loss_data,
  const bool debug)
{
  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = disps.size(1);
  const int wd = disps.size(2);
  const int C = dino_feats.size(1);

  int ix = static_cast<int>(ii[block_id]);
  int jx = static_cast<int>(jj[block_id]);

  // only when the distance between the two frames is larger than or equal to 2, we update the uncertainty
  if (ix == jx) {
    return;
  }

  if (thread_id == 0) {
    atomicAdd(&kf_count[ix], 1.0f);
    atomicAdd(&kf_count[jx], 1.0f);
  }
  __syncthreads();

  __shared__ float fx;
  __shared__ float fy;
  __shared__ float cx;
  __shared__ float cy;

  __shared__ float ti[3], tj[3], tij[3];
  __shared__ float qi[4], qj[4], qij[4];

  // load intrinsics from global memory
  if (thread_id == 0) {
    fx = intrinsics[0];
    fy = intrinsics[1];
    cx = intrinsics[2];
    cy = intrinsics[3];
  }

  __syncthreads();

  // stereo frames
  if (ix == jx) {
    if (thread_id == 0) {
      tij[0] =  -0.1;
      tij[1] =     0;
      tij[2] =     0;
      qij[0] =     0;
      qij[1] =     0;
      qij[2] =     0;
      qij[3] =     1;
    }
  }

  else {

    // load poses from global memory
    if (thread_id < 3) {
      ti[thread_id] = poses[ix][thread_id];
      tj[thread_id] = poses[jx][thread_id];
    }

    if (thread_id < 4) {
      qi[thread_id] = poses[ix][thread_id+3];
      qj[thread_id] = poses[jx][thread_id+3];
    }

    __syncthreads();

    if (thread_id == 0) {
      relSE3(ti, qi, tj, qj, tij, qij);
    }
  }

  __syncthreads();

  //points
  float Xi[4];
  float Xj[4];

  float vi[6], vj[6];

  for (int n=0; n<6; n++) {
    vi[n] = 0;
    vj[n] = 0;
  }

  __syncthreads();

  GPU_1D_KERNEL_LOOP(k, ht*wd) {

    const int i = k / wd;
    const int j = k % wd;

    const float u = static_cast<float>(j);
    const float v = static_cast<float>(i);

    // homogenous coordinates
    Xi[0] = (u - cx) / fx;
    Xi[1] = (v - cy) / fy;
    Xi[2] = 1;
    Xi[3] = disps[ix][i][j];  // homogenous coords [x,y,1,h]

    // transform homogenous point
    actSE3(tij, qij, Xi, Xj);   // frame i to frame j  Xj = (R * Xi * 1/h) + t = 1/h * (R * Xi + h * t)
    // h * Xj = R * Xi + h * t => final we get h * Xj

    const float x = Xj[0];
    const float y = Xj[1];
    const float h = Xj[3];    // disparity of Xi

    const float d = (Xj[2] < MIN_DEPTH) ? 0.0 : 1.0 / Xj[2];

    const float u_i = fx * d * x + cx;
    const float v_i = fy * d * y + cy;

    const bool inside = (u_i >= 0.0f && u_i <= (float)(wd - 1) &&
                        v_i >= 0.0f && v_i <= (float)(ht - 1));
    const bool depth_ok = (Xj[2] >= MIN_DEPTH);

    if (!inside || !depth_ok) {
      continue;
    }

    float dot_sim = 0.0f;

    float fi_norm = 0.0f;
    float fj_norm = 0.0f;

    const int x0 = (int)floorf(u_i);
    const int y0 = (int)floorf(v_i);
    const int x1 = min(x0 + 1, int(wd) - 1);
    const int y1 = min(y0 + 1, int(ht) - 1);

    const float du = u_i - (float)x0;
    const float dv = v_i - (float)y0;

    const float w00 = (1.0f - du) * (1.0f - dv);
    const float w01 = du * (1.0f - dv);
    const float w10 = (1.0f - du) * dv;
    const float w11 = du * dv;

    for (int c = 0; c < C; ++c) {
      float f00 = dino_feats[jx][c][y0][x0];
      float f01 = dino_feats[jx][c][y0][x1];
      float f10 = dino_feats[jx][c][y1][x0];
      float f11 = dino_feats[jx][c][y1][x1];
      const float fj = w00 * f00 + w01 * f01 + w10 * f10 + w11 * f11;
      const float fi = dino_feats[ix][c][i][j];
      // compute cosine similarity
      dot_sim += fi * fj;
      fi_norm += fi * fi;
      fj_norm += fj * fj;
    }

    float uncer_i = uncertainties[ix][i][j];
    float uncer_j00 = uncertainties[jx][y0][x0];
    float uncer_j01 = uncertainties[jx][y0][x1];
    float uncer_j10 = uncertainties[jx][y1][x0];
    float uncer_j11 = uncertainties[jx][y1][x1];
    float uncer_reproj_j = w00 * uncer_j00 + w01 * uncer_j01 + w10 * uncer_j10 + w11 * uncer_j11;

    dot_sim = dot_sim / (sqrtf(fi_norm) * sqrtf(fj_norm) + 1e-6);
    dot_sim = fmaxf(fminf(dot_sim, 1.0f), 0.0f); // clamp to [0,1]
    // clamp to 0 if less than 0.5
    dot_sim = dot_sim > 0.5 ? dot_sim : 0.0;

    bool uncer_decoupling = true;
    if (uncer_decoupling) {
      // loss_data = (1 - dot_sim) / (uncer_i * uncer_reproj_j)
      float res = (1 - dot_sim);
      float denom = (uncer_i * uncer_reproj_j) * (uncer_i * uncer_reproj_j);
      float Ji = - res * uncer_reproj_j / denom;
      float Jj = - res * uncer_i / denom;
      float Jj_00 = Jj * w00;
      float Jj_01 = Jj * w01;
      float Jj_10 = Jj * w10;
      float Jj_11 = Jj * w11;

      Jii_data[block_id][k] = Ji;
      // use atomicAdd to add the value to the J_data
      const int k00 = y0 * wd + x0;
      const int k01 = y0 * wd + x1;
      const int k10 = y1 * wd + x0;
      const int k11 = y1 * wd + x1;  // TODO: check if this is correct

      atomicAdd(&Jjj_data[block_id][k00], Jj_00);
      atomicAdd(&Jjj_data[block_id][k01], Jj_01);
      atomicAdd(&Jjj_data[block_id][k10], Jj_10);
      atomicAdd(&Jjj_data[block_id][k11], Jj_11);
      // computer loss_data for debugging
      if (debug) {
        atomicAdd(&loss_data[block_id], res / (uncer_i * uncer_reproj_j));
      }
    }
    else {
      // loss_data_no_decoupling = (1 - dot_sim) / (uncer_i ** 2)
      float res = (1 - dot_sim);
      float Ji_no_decoupling = - 2 * res / (powf(uncer_i, 3));
      Jii_data[block_id][k] = Ji_no_decoupling;
    }
  }

  __syncthreads();
}

__global__ void prior_regularization_kernel(
  const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> uncertainties,
  at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> J_prior,
  const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> kx,
  at::PackedTensorAccessor32<float,1,at::RestrictPtrTraits> loss_prior,
  const bool debug)
{
  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int idx = kx[block_id];

  const int ht = uncertainties.size(1);
  const int wd = uncertainties.size(2);
  const int num_blocks = gridDim.x;

  const float similarity_threshold = 0.80;

  __syncthreads();

  GPU_1D_KERNEL_LOOP(k, ht*wd) {

    const int i = k / wd;
    const int j = k % wd;

    // prior loss
    float dLp_duncer = 1.0 / (uncertainties[idx][i][j] + 1.0);
    J_prior[block_id][k] = dLp_duncer;

    if (debug) {
      float loss_reg = logf(uncertainties[idx][i][j] + 1.0);
      atomicAdd(&loss_prior[block_id], loss_reg);
    }
  }
  __syncthreads();
}

__global__ void linear_transform_kernel(
  const at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> J_total,
  at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> J_linear,
  const at::PackedTensorAccessor32<float,4,at::RestrictPtrTraits> dino_feats,
  const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> uncertainties,
  const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> temp_y_cdot,
  const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> kx)
{
  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = uncertainties.size(1);
  const int wd = uncertainties.size(2);
  const int dim_feat = dino_feats.size(1);

  const int idx = kx[block_id];

  GPU_1D_KERNEL_LOOP(k, ht*wd) {
    const int i = k / wd;
    const int j = k % wd;
    float uncer = uncertainties[idx][i][j];
    float y_cdot = temp_y_cdot[idx][i][j];
    float duncer_dy = 1.0 / (1.0 + 1.1 * expf(-y_cdot));
    // feature terms
    float dL2dy = J_total[block_id][k] * duncer_dy;
    for (int c = 0; c < dim_feat; ++c) {
      float dL2dw = dL2dy * dino_feats[idx][c][i][j];
      atomicAdd(&J_linear[block_id][c], dL2dw);
    }
    // bias term
    atomicAdd(&J_linear[block_id][dim_feat], dL2dy);
  }
  __syncthreads();
  GPU_1D_KERNEL_LOOP(i, dim_feat + 1) {
    J_linear[block_id][i] /= (ht * wd);
  }
}


// Variant: compute the derivative once, then reduce contiguous pixels without
// contended global atomics. FP32 addition order differs from the parent.
__global__ void linear_derivative_kernel(
 const at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> grad,
 const at::PackedTensorAccessor32<float,3,at::RestrictPtrTraits> logits,
 const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> kx,
 at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> q) {
 const int row=blockIdx.y, idx=kx[row], width=logits.size(2);
 const int pixel=blockIdx.x*blockDim.x+threadIdx.x;
 if (pixel<q.size(1)) {
   float derivative=1.0 / (1.0 + 1.1 * expf(-logits[idx][pixel/width][pixel%width]));
   q[row][pixel]=grad[row][pixel]*derivative;
 }
}
__global__ void linear_reduce_kernel(
 const at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> q,
 const at::PackedTensorAccessor32<float,4,at::RestrictPtrTraits> features,
 const at::PackedTensorAccessor32<long,1,at::RestrictPtrTraits> kx,
 at::PackedTensorAccessor32<float,2,at::RestrictPtrTraits> linear) {
 const int row=blockIdx.y, channel=blockIdx.x, idx=kx[row];
 const int width=features.size(3), pixels=q.size(1), channels=features.size(1);
 float sum=0.f;
 for (int pixel=threadIdx.x;pixel<pixels;pixel+=blockDim.x) {
   float value=q[row][pixel];
   if(channel<channels) value*=features[idx][channel][pixel/width][pixel%width];
   sum+=value;
 }
 for(int offset=16;offset>0;offset/=2) sum+=__shfl_down_sync(0xffffffff,sum,offset);
 __shared__ float warps[THREADS/32];
 if((threadIdx.x%32)==0) warps[threadIdx.x/32]=sum;
 __syncthreads();
 if(threadIdx.x<32) {
   sum=threadIdx.x<THREADS/32?warps[threadIdx.x]:0.f;
   for(int offset=16;offset>0;offset/=2) sum+=__shfl_down_sync(0xffffffff,sum,offset);
   if(threadIdx.x==0) linear[row][channel]=sum/pixels;
 }
}
void launch_linear_reduce(at::Tensor grad, at::Tensor linear, at::Tensor features,
 at::Tensor logits, at::Tensor kx) {
 auto stream=at::cuda::getCurrentCUDAStream();
 auto q=at::empty_like(grad);
 linear_derivative_kernel<<<dim3((grad.size(1)+THREADS-1)/THREADS,grad.size(0)),THREADS,0,stream>>>(
 grad.packed_accessor32<float,2,at::RestrictPtrTraits>(),
 logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),
 kx.packed_accessor32<long,1,at::RestrictPtrTraits>(),
 q.packed_accessor32<float,2,at::RestrictPtrTraits>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 linear_reduce_kernel<<<dim3(features.size(1)+1,grad.size(0)),THREADS,0,stream>>>(
 q.packed_accessor32<float,2,at::RestrictPtrTraits>(),
 features.packed_accessor32<float,4,at::RestrictPtrTraits>(),
 kx.packed_accessor32<long,1,at::RestrictPtrTraits>(),
 linear.packed_accessor32<float,2,at::RestrictPtrTraits>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // anonymous namespace

// Operates on a compact local frame buffer. ii/jj already exclude original
// keyframe separations < 2. u and theta are updated in place.
// collect_losses=false skips diagnostic-only reductions; returned losses are zero.
std::vector<at::Tensor> uncertainty_step_impl(
    at::Tensor poses, at::Tensor disps, at::Tensor intrinsics,
    at::Tensor features, at::Tensor u, at::Tensor theta,
    at::Tensor ii, at::Tensor jj, float gamma_data, float gamma_prior,
    float lr, float weight_decay, bool collect_losses, bool atomic_control) {
  for (const auto& x : {poses, disps, intrinsics, features, u, theta}) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kFloat,
                "state must be contiguous CUDA float32");
    TORCH_CHECK(x.device()==poses.device(), "state tensors must share a device");
  }
  for (const auto& x : {ii, jj}) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kLong,
                "indices must be contiguous CUDA int64");
    TORCH_CHECK(x.device()==poses.device(), "indices must share state device");
  }
  TORCH_CHECK(disps.dim()==3 && features.dim()==4 && poses.dim()==2 && poses.size(1)==7,
              "expected disps [N,H,W], features [N,C,H,W], poses [N,7]");
  const auto n=disps.size(0), h=disps.size(1), w=disps.size(2), c=features.size(1);
  TORCH_CHECK(features.size(0)==n && features.size(2)==h && features.size(3)==w,
              "feature and disparity shapes disagree");
  TORCH_CHECK(u.sizes()==disps.sizes() && poses.size(0)==n && theta.numel()==c+1 && intrinsics.numel()==4,
              "invalid uncertainty state shape");
  TORCH_CHECK(ii.dim()==1 && jj.sizes()==ii.sizes(), "invalid edge shape");
  TORCH_CHECK(ii.numel()>0 && n>0, "empty graph");
  TORCH_CHECK(ii.min().item<long>()>=0 && jj.min().item<long>()>=0 &&
              ii.max().item<long>()<n && jj.max().item<long>()<n, "edge index out of bounds");
  c10::cuda::CUDAGuard guard(poses.device());
  auto stream=at::cuda::getCurrentCUDAStream();
  auto opts=disps.options();
  auto kx=at::arange(n, ii.options());
  auto logits=at::zeros_like(u);
  // Evaluate the SAME affine parameters used by the derivative, including on
  // newly inserted frames; upstream initializes the first temporary logits to 0.
  uncertainty_update_kernel<<<n,THREADS,0,stream>>>(
      u.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      features.packed_accessor32<float,4,at::RestrictPtrTraits>(),
      theta.packed_accessor32<float,1,at::RestrictPtrTraits>(),
      kx.packed_accessor32<long,1,at::RestrictPtrTraits>());
  auto e=ii.numel();
  auto ji=at::zeros({e,h*w},opts), jj_grad=at::zeros_like(ji);
  auto prior=at::zeros({n,h*w},opts), linear=at::zeros({n,c+1},opts);
  auto counts=at::zeros({n},opts);
  auto loss_data=at::zeros({e},opts), loss_prior=at::zeros({n},opts);
  auto target=at::empty({e,2,h,w},opts); // upstream signature, not read
  dino_feats_projective_transform_kernel<<<e,THREADS,0,stream>>>(
      target.packed_accessor32<float,4,at::RestrictPtrTraits>(),
      u.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      features.packed_accessor32<float,4,at::RestrictPtrTraits>(),
      poses.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      disps.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      intrinsics.packed_accessor32<float,1,at::RestrictPtrTraits>(),
      ii.packed_accessor32<long,1,at::RestrictPtrTraits>(),
      jj.packed_accessor32<long,1,at::RestrictPtrTraits>(),
      ji.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      jj_grad.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      counts.packed_accessor32<float,1,at::RestrictPtrTraits>(),
      loss_data.packed_accessor32<float,1,at::RestrictPtrTraits>(), collect_losses);
  prior_regularization_kernel<<<n,THREADS,0,stream>>>(
      u.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      prior.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      kx.packed_accessor32<long,1,at::RestrictPtrTraits>(),
      loss_prior.packed_accessor32<float,1,at::RestrictPtrTraits>(), collect_losses);
  auto grad=at::zeros({n,h*w},opts);
  grad.index_add_(0,ii,ji);
  grad.index_add_(0,jj,jj_grad);
  grad=grad*(gamma_data/(counts+1e-6)).unsqueeze(1)+gamma_prior*prior;
  if (atomic_control) {
  linear_transform_kernel<<<n,THREADS,0,stream>>>(
      grad.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      linear.packed_accessor32<float,2,at::RestrictPtrTraits>(),
      features.packed_accessor32<float,4,at::RestrictPtrTraits>(),
      u.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      kx.packed_accessor32<long,1,at::RestrictPtrTraits>());
  } else { launch_linear_reduce(grad, linear, features, logits, kx); }
  auto theta_grad=linear.mean(0);
  theta.add_(-lr*theta_grad-weight_decay*theta);
  uncertainty_update_kernel<<<n,THREADS,0,stream>>>(
      u.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),
      features.packed_accessor32<float,4,at::RestrictPtrTraits>(),
      theta.packed_accessor32<float,1,at::RestrictPtrTraits>(),
      kx.packed_accessor32<long,1,at::RestrictPtrTraits>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {theta_grad,loss_data,loss_prior,counts};
}

std::vector<at::Tensor> uncertainty_step(
 at::Tensor p,at::Tensor d,at::Tensor i,at::Tensor f,at::Tensor u,at::Tensor t,
 at::Tensor a,at::Tensor b,float gd,float gp,float lr,float wd,bool losses) {
 return uncertainty_step_impl(p,d,i,f,u,t,a,b,gd,gp,lr,wd,losses,false);
}
std::vector<at::Tensor> uncertainty_step_atomic(
 at::Tensor p,at::Tensor d,at::Tensor i,at::Tensor f,at::Tensor u,at::Tensor t,
 at::Tensor a,at::Tensor b,float gd,float gp,float lr,float wd,bool losses) {
 return uncertainty_step_impl(p,d,i,f,u,t,a,b,gd,gp,lr,wd,losses,true);
}
at::Tensor linear_gradient_test(at::Tensor grad,at::Tensor features,at::Tensor logits,at::Tensor kx,bool atomic) {
 for(const auto& x:{grad,features,logits}) {
 TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kFloat,"state must be contiguous CUDA float32");
 TORCH_CHECK(x.device()==grad.device(),"state tensors must share a device");
 }
 TORCH_CHECK(kx.is_cuda() && kx.is_contiguous() && kx.scalar_type()==at::kLong && kx.device()==grad.device(),"kx must be contiguous CUDA int64 on state device");
 TORCH_CHECK(grad.dim()==2 && features.dim()==4 && logits.dim()==3 && kx.dim()==1,"invalid linear dimensions");
 TORCH_CHECK(features.size(0)==logits.size(0) && features.size(2)==logits.size(1) && features.size(3)==logits.size(2),"invalid spatial shapes");
 TORCH_CHECK(grad.size(0)>0 && grad.size(0)==kx.numel() && grad.size(1)>0 && grad.size(1)==logits.size(1)*logits.size(2) && features.size(1)>0,"invalid gradient shape");
 TORCH_CHECK(kx.min().item<long>()>=0 && kx.max().item<long>()<features.size(0),"kx out of bounds");
 c10::cuda::CUDAGuard guard(grad.device());
 auto result=at::zeros({grad.size(0),features.size(1)+1},grad.options());
 if(atomic) {
 linear_transform_kernel<<<grad.size(0),THREADS,0,at::cuda::getCurrentCUDAStream()>>>(
 grad.packed_accessor32<float,2,at::RestrictPtrTraits>(),result.packed_accessor32<float,2,at::RestrictPtrTraits>(),
 features.packed_accessor32<float,4,at::RestrictPtrTraits>(),logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),
 logits.packed_accessor32<float,3,at::RestrictPtrTraits>(),kx.packed_accessor32<long,1,at::RestrictPtrTraits>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 } else launch_linear_reduce(grad,result,features,logits,kx);
 return result;
}
