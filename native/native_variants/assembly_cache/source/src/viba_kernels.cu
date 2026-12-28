#include "cache_api.h" // EXACT_CACHE_INSERTION
#include <c10/cuda/CUDAStream.h> // EXACT_CACHE_INSERTION
#include <c10/cuda/CUDAFunctions.h> // EXACT_CACHE_INSERTION
#include "native_cost_profile.h" // NATIVE_COST_PROFILE_INSERTION
#include "torch_kernels.h"
#include "sparse_block.h"
#include <ATen/ops/_unique.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/argsort.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/clamp.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/full.h>
#include <ATen/ops/full_like.h>
#include <ATen/ops/stack.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime.h>

#include <vector>
#include <iostream>

#include <ATen/Parallel.h>

// #include "utils.cuh"


typedef std::vector<std::vector<long>> graph_t;
typedef std::vector<torch::Tensor> tensor_list_t;



#define MIN_DEPTH 0.25
#define CV_PI 3.1415926

#define THREADS 256
#define NUM_BLOCKS(batch_size) ((batch_size + THREADS - 1) / THREADS)


#define GPU_1D_KERNEL_LOOP(k, n) \
  for (size_t k = threadIdx.x; k<n; k += blockDim.x)


__device__ void warpReduce(volatile float *sdata, unsigned int tid) {
  sdata[tid] += sdata[tid + 32];
  sdata[tid] += sdata[tid + 16];
  sdata[tid] += sdata[tid +  8];
  sdata[tid] += sdata[tid +  4];
  sdata[tid] += sdata[tid +  2];
  sdata[tid] += sdata[tid +  1];
}

__device__ void blockReduce(volatile float *sdata) {
  unsigned int tid = threadIdx.x;
  __syncthreads();

  // if (threadIdx.x < 256) {sdata[tid] += sdata[tid + 256]; } __syncthreads();
  if (threadIdx.x < 128) {sdata[tid] += sdata[tid + 128]; } __syncthreads();
  if (threadIdx.x <  64) {sdata[tid] += sdata[tid +  64]; } __syncthreads();

  if (tid < 32) warpReduce(sdata, tid);
  __syncthreads();
}

__device__ float2 proj(const float *Xj, const float *intrinsics)
{
  float2 xnyn;
  xnyn.x = intrinsics[0] * (Xj[0] / Xj[2]) + intrinsics[2];
  xnyn.y = intrinsics[1] * (Xj[1] / Xj[2]) + intrinsics[3];
  return xnyn;
}

__device__ float2 proj_ba(const float *Xj, const float *intrinsics)
{
  // NUMERICS_FIX_20260929: BA masks these pixels with zero weight below.
  // Avoid division first: zero weight cannot remove an Inf/NaN residual.
  // Valid projections and the separate frame-distance kernels are unchanged.
  if (Xj[2] < MIN_DEPTH)
    return make_float2(intrinsics[2], intrinsics[3]);
  return proj(Xj, intrinsics);
}

__device__ void iproj(float u, float v, const float *intrinsics, float * X, float di)
{
  X[0] = (u - intrinsics[2]) / intrinsics[0];
  X[1] = (v - intrinsics[3]) / intrinsics[1];
  X[2] = 1;
  X[3] = di;
}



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
adjSE3(const float *t, const float *q, const float *X, float *Y) {
  float qinv[4] = {-q[0], -q[1], -q[2], q[3]};
  actSO3(qinv, &X[0], &Y[0]);
  actSO3(qinv, &X[3], &Y[3]);

  float u[3], v[3];
  u[0] = t[2]*X[1] - t[1]*X[2];
  u[1] = t[0]*X[2] - t[2]*X[0];
  u[2] = t[1]*X[0] - t[0]*X[1];

  actSO3(qinv, u, v);
  Y[3] += v[0];
  Y[4] += v[1];
  Y[5] += v[2];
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

  
__device__ void
expSO3(const float *phi, float* q) {
  // SO3 exponential map
  float theta_sq = phi[0]*phi[0] + phi[1]*phi[1] + phi[2]*phi[2];
  float theta_p4 = theta_sq * theta_sq;

  float theta = sqrtf(theta_sq);
  float imag, real;

  if (theta_sq < 1e-8) {
    imag = 0.5 - (1.0/48.0)*theta_sq + (1.0/3840.0)*theta_p4;
    real = 1.0 - (1.0/ 8.0)*theta_sq + (1.0/ 384.0)*theta_p4;
  } else {
    imag = sinf(0.5 * theta) / theta;
    real = cosf(0.5 * theta);
  }

  q[0] = imag * phi[0];
  q[1] = imag * phi[1];
  q[2] = imag * phi[2];
  q[3] = real;

}

__device__ void
crossInplace(const float* a, float *b) {
  float x[3] = {
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0], 
  };

  b[0] = x[0];
  b[1] = x[1];
  b[2] = x[2];
}

__device__ void
expSE3(const float *xi, float* t, float* q) {
  // SE3 exponential map

  expSO3(xi + 3, q);
  float tau[3] = {xi[0], xi[1], xi[2]};
  float phi[3] = {xi[3], xi[4], xi[5]};

  float theta_sq = phi[0]*phi[0] + phi[1]*phi[1] + phi[2]*phi[2];
  float theta = sqrtf(theta_sq);

  t[0] = tau[0]; 
  t[1] = tau[1]; 
  t[2] = tau[2];

  if (theta > 1e-4) {
    float a = (1 - cosf(theta)) / theta_sq;
    crossInplace(phi, tau);
    t[0] += a * tau[0];
    t[1] += a * tau[1];
    t[2] += a * tau[2];

    float b = (theta - sinf(theta)) / (theta * theta_sq);
    crossInplace(phi, tau);
    t[0] += b * tau[0];
    t[1] += b * tau[1];
    t[2] += b * tau[2];
  }
}


__global__ void projective_transform2_kernel(
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> target,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> weight,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> intrinsics,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> jj,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Cii,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> bz)
{
  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = disps.size(1);
  const int wd = disps.size(2);

  int ix = static_cast<int>(ii[block_id]);
  int jx = static_cast<int>(jj[block_id]);

  __shared__ float intrinsics_[4];
  __shared__ float fx;
  __shared__ float fy;

  __shared__ float ti[3], tj[3], tij[3];
  __shared__ float qi[4], qj[4], qij[4];

  // load intrinsics from global memory
  if (thread_id == 0) {
    intrinsics_[0] = intrinsics[0][0];
    intrinsics_[1] = intrinsics[0][1];
    intrinsics_[2] = intrinsics[0][2];
    intrinsics_[3] = intrinsics[0][3];
    fx = intrinsics[0][0];
    fy = intrinsics[0][1];
  }

  __syncthreads();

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

  __syncthreads();

  //points 
  float Xi[4];
  float Xj[4];
  float2 xnyn;

  // jacobians
  float Jp[6];
  float Jz;

  __syncthreads();

  GPU_1D_KERNEL_LOOP(k, ht*wd) {

    const int i = k / wd;
    const int j = k % wd;

    const float u = static_cast<float>(j);
    const float v = static_cast<float>(i);
    
    // homogenous coordinates
    iproj(u, v, intrinsics_, Xi, disps[ix][i][j]);

    // transform homogenous point
    actSE3(tij, qij, Xi, Xj);

    xnyn = proj_ba(Xj, intrinsics_);

    const float x = Xj[0];
    const float y = Xj[1];
    const float z = (Xj[2] < MIN_DEPTH) ? 0.0 : Xj[2];
    const float h = Xj[3];

    const float d = (Xj[2] < MIN_DEPTH) ? 0.0 : 1.0 / Xj[2];
    const float d2 = d * d;

    float wu = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][0][i][j];
    float wv = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][1][i][j];
    const float ru = target[block_id][0][i][j] - xnyn.x;
    const float rv = target[block_id][1][i][j] - xnyn.y;

    // assume pinhole
    Jp[0] = fx * d;
    Jp[1] = 0;
    Jp[2] = fx * (-x * d2);
    Jp[3] = 0;
    Jp[4] = fy * d;
    Jp[5] = fy * (-y * d2);

    // x - coordinate
    Jz = Jp[0] * tij[0] + Jp[1] * tij[1] + Jp[2] * tij[2];
    Cii[block_id][k] = wu * Jz * Jz;
    bz[block_id][k] = wu * ru * Jz;

    // y - coordinate
    Jz = Jp[3] * tij[0] + Jp[4] * tij[1] + Jp[5] * tij[2];
    Cii[block_id][k] += wv * Jz * Jz;
    bz[block_id][k] += wv * rv * Jz;
  }
}

__global__ void projective_transform_kernel(
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> target,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> weight,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> jj,
    torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> Hs,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> vs,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Eii,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Eij,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Cii,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> bz)
{
  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = disps.size(1);
  const int wd = disps.size(2);

  int ix = static_cast<int>(ii[block_id]);
  int jx = static_cast<int>(jj[block_id]);

  __shared__ float intrinsics_[4];
  __shared__ float fx;
  __shared__ float fy;

  __shared__ float ti[3], tj[3], tij[3];
  __shared__ float qi[4], qj[4], qij[4];

  // load intrinsics from global memory
  if (thread_id == 0) {
    intrinsics_[0] = intrinsics[0];
    intrinsics_[1] = intrinsics[1];
    intrinsics_[2] = intrinsics[2];
    intrinsics_[3] = intrinsics[3];
    fx = intrinsics[0];
    fy = intrinsics[1];
  }

  __syncthreads();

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

  __syncthreads();

  //points 
  float Xi[4];
  float Xj[4];
  float2 xnyn;

  // jacobians
  float Jp[6];
  float Jx[12];
  float Jz;

  float* Ji = &Jx[0];
  float* Jj = &Jx[6];

  // hessians
  float hij[12*(12+1)/2];

  float vi[6], vj[6];

  int l;
  for (l=0; l<12*(12+1)/2; l++) {
    hij[l] = 0;
  }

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
    iproj(u, v, intrinsics_, Xi, disps[ix][i][j]);

    // transform homogenous point
    actSE3(tij, qij, Xi, Xj);

    xnyn = proj_ba(Xj, intrinsics_);

    const float x = Xj[0];
    const float y = Xj[1];
    const float z = (Xj[2] < MIN_DEPTH) ? 0.0 : Xj[2];
    const float h = Xj[3];

    const float d = (Xj[2] < MIN_DEPTH) ? 0.0 : 1.0 / Xj[2];
    const float d2 = d * d;

    float wu = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][0][i][j];
    float wv = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][1][i][j];
    const float ru = target[block_id][0][i][j] - xnyn.x;
    const float rv = target[block_id][1][i][j] - xnyn.y;

    // assume pinhole
    Jp[0] = fx * d;
    Jp[1] = 0;
    Jp[2] = fx * (-x * d2);
    Jp[3] = 0;
    Jp[4] = fy * d;
    Jp[5] = fy * (-y * d2);

    // x - coordinate
    Jj[0] = Jp[0] * h;
    Jj[1] = Jp[1] * h;
    Jj[2] = Jp[2] * h;
    Jj[3] = -Jp[1] * z + Jp[2] * y;
    Jj[4] =  Jp[0] * z - Jp[2] * x;
    Jj[5] = -Jp[0] * y + Jp[1] * x;

    Jz = Jp[0] * tij[0] + Jp[1] * tij[1] + Jp[2] * tij[2];
    Cii[block_id][k] = wu * Jz * Jz;
    bz[block_id][k] = wu * ru * Jz;

    if (ix == jx) wu = 0;

    adjSE3(tij, qij, Jj, Ji);
    for (int n=0; n<6; n++) Ji[n] *= -1;

    l=0;
    for (int n=0; n<12; n++) {
      for (int m=0; m<=n; m++) {
        hij[l] += wu * Jx[n] * Jx[m];
        l++;
      }
    }

    for (int n=0; n<6; n++) {
      vi[n] += wu * ru * Ji[n];
      vj[n] += wu * ru * Jj[n];

      Eii[block_id][n][k] = wu * Jz * Ji[n];
      Eij[block_id][n][k] = wu * Jz * Jj[n];
    }

    // y - coordinate
    Jj[0] = Jp[3] * h;
    Jj[1] = Jp[4] * h;
    Jj[2] = Jp[5] * h;
    Jj[3] = -Jp[4] * z + Jp[5] * y;
    Jj[4] =  Jp[3] * z - Jp[5] * x;
    Jj[5] = -Jp[3] * y + Jp[4] * x;

    Jz = Jp[3] * tij[0] + Jp[4] * tij[1] + Jp[5] * tij[2];
    Cii[block_id][k] += wv * Jz * Jz;
    bz[block_id][k] += wv * rv * Jz;

    if (ix == jx) wv = 0;

    adjSE3(tij, qij, Jj, Ji);
    for (int n=0; n<6; n++) Ji[n] *= -1;

    l=0;
    for (int n=0; n<12; n++) {
      for (int m=0; m<=n; m++) {
        hij[l] += wv * Jx[n] * Jx[m];
        l++;
      }
    }

    for (int n=0; n<6; n++) {
      vi[n] += wv * rv * Ji[n];
      vj[n] += wv * rv * Jj[n];

      Eii[block_id][n][k] += wv * Jz * Ji[n];
      Eij[block_id][n][k] += wv * Jz * Jj[n];
    }


  }

  __syncthreads();

  __shared__ float sdata[THREADS];
  for (int n=0; n<6; n++) {
    sdata[threadIdx.x] = vi[n];
    blockReduce(sdata);
    if (threadIdx.x == 0) {
      vs[0][block_id][n] = sdata[0];
    }

    __syncthreads();

    sdata[threadIdx.x] = vj[n];
    blockReduce(sdata);
    if (threadIdx.x == 0) {
      vs[1][block_id][n] = sdata[0];
    }

  }

  l=0;
  for (int n=0; n<12; n++) {
    for (int m=0; m<=n; m++) {
      sdata[threadIdx.x] = hij[l];
      blockReduce(sdata);

      if (threadIdx.x == 0) {
        if (n<6 && m<6) {
          Hs[0][block_id][n][m] = sdata[0];
          Hs[0][block_id][m][n] = sdata[0];
        }
        else if (n >=6 && m<6) {
          Hs[1][block_id][m][n-6] = sdata[0];
          Hs[2][block_id][n-6][m] = sdata[0];
        }
        else {
          Hs[3][block_id][n-6][m-6] = sdata[0];
          Hs[3][block_id][m-6][n-6] = sdata[0];
        }
      }

      l++;
    }
  }
}


__global__ void frame_distance_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> jj,
    torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> dist,
    const float beta) {

  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = disps.size(1);
  const int wd = disps.size(2);

  __shared__ int ix;
  __shared__ int jx;

  __shared__ float intrinsics_[4];

  __shared__ float ti[3], tj[3], tij[3];
  __shared__ float qi[4], qj[4], qij[4];

  // load intrinsics from global memory
  if (thread_id == 0) {
    ix = static_cast<int>(ii[block_id]);
    jx = static_cast<int>(jj[block_id]);
    intrinsics_[0] = intrinsics[0];
    intrinsics_[1] = intrinsics[1];
    intrinsics_[2] = intrinsics[2];
    intrinsics_[3] = intrinsics[3];
  }

  __syncthreads();


  //points 
  float Xi[4];
  float Xj[4];

  __shared__ float accum[THREADS]; accum[thread_id] = 0;
  __shared__ float valid[THREADS]; valid[thread_id] = 0;
  __shared__ float total[THREADS]; total[thread_id] = 0;

  __syncthreads();

  for (int n=0; n<1; n++) {

    if (thread_id < 3) {
      ti[thread_id] = poses[ix][thread_id];
      tj[thread_id] = poses[jx][thread_id];
    }

    if (thread_id < 4) {
      qi[thread_id] = poses[ix][thread_id+3];
      qj[thread_id] = poses[jx][thread_id+3];
    }

    __syncthreads();


    relSE3(ti, qi, tj, qj, tij, qij);

    float d, du, dv;
    float2 xnyn;

    GPU_1D_KERNEL_LOOP(k, ht*wd) {
      const int i = k / wd;
      const int j = k % wd;

      const float u = static_cast<float>(j);
      const float v = static_cast<float>(i);


      // if (disps[ix][i][j] < 0.01) {
      //   continue;
      // }
      
      // homogenous coordinates
      iproj(u, v, intrinsics_, Xi, disps[ix][i][j]);

      // transform homogenous point
      actSE3(tij, qij, Xi, Xj);

      xnyn = proj(Xj, intrinsics_);
      du = xnyn.x - u;
      dv = xnyn.y - v;
      d = sqrtf(du*du + dv*dv);

      total[threadIdx.x] += beta;
      
      if (Xj[2] > MIN_DEPTH) {
        accum[threadIdx.x] += beta * d;
        valid[threadIdx.x] += beta;
      }

      // homogenous coordinates
      iproj(u, v, intrinsics_, Xi, disps[ix][i][j]);

      Xj[0] = Xi[0] + Xi[3] * tij[0];
      Xj[1] = Xi[1] + Xi[3] * tij[1];
      Xj[2] = Xi[2] + Xi[3] * tij[2];

      xnyn = proj(Xj, intrinsics_);
      du = xnyn.x - u;
      dv = xnyn.y - v;
      d = sqrtf(du*du + dv*dv);

      total[threadIdx.x] += (1 - beta);
      
      if (Xj[2] > MIN_DEPTH) {
        accum[threadIdx.x] += (1 - beta) * d;
        valid[threadIdx.x] += (1 - beta);
      }
    }

    if (threadIdx.x == 0) {
      int tmp = ix;
      ix = jx;
      jx = tmp;
    }

    __syncthreads();

  }
  __syncthreads(); blockReduce(accum);
  __syncthreads(); blockReduce(total);
  __syncthreads(); blockReduce(valid);

  __syncthreads();

  if (thread_id == 0) {
    dist[block_id] = (valid[0] / (total[0] + 1e-8) < 0.75) ? 1000.0 : accum[0] / valid[0];
  }
}

__global__ void covis_distance_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,
    torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> dist) {

  const int block_id = blockIdx.x;
  const int thread_id = threadIdx.x;

  const int ht = disps.size(1);
  const int wd = disps.size(2);

  __shared__ int ix;
  __shared__ int jx1, jx2;

  __shared__ float intrinsics_[4];

  __shared__ float ti[3], tj1[3], tij1[3], tj2[3], tij2[3];
  __shared__ float qi[4], qj1[4], qij1[4], qj2[4], qij2[4];

  // load intrinsics from global memory
  if (thread_id == 0) {
    ix = static_cast<int>(ii[block_id]);
    jx1 = ix - 1;
    jx2 = ix + 1;
    intrinsics_[0] = intrinsics[0];
    intrinsics_[1] = intrinsics[1];
    intrinsics_[2] = intrinsics[2];
    intrinsics_[3] = intrinsics[3];
  }

  __syncthreads();

  //points 
  float Xi[4];
  float Xj1[4], Xj2[4];

  __shared__ float accum[THREADS]; accum[thread_id] = 0;

  __syncthreads();

  for (int n=0; n<1; n++) {

    if (thread_id < 3) {
      ti[thread_id] = poses[ix][thread_id];
      tj1[thread_id] = poses[jx1][thread_id];
      tj2[thread_id] = poses[jx2][thread_id];
    }

    if (thread_id < 4) {
      qi[thread_id] = poses[ix][thread_id+3];
      qj1[thread_id] = poses[jx1][thread_id+3];
      qj2[thread_id] = poses[jx2][thread_id+3];
    }

    __syncthreads();

    relSE3(ti, qi, tj1, qj1, tij1, qij1);
    relSE3(ti, qi, tj2, qj2, tij2, qij2);

    float2 xnyn1, xnyn2;

    GPU_1D_KERNEL_LOOP(k, ht*wd) {
      const int i = k / wd;
      const int j = k % wd;

      const float u = static_cast<float>(j);
      const float v = static_cast<float>(i);

      // homogenous coordinates
      iproj(u, v, intrinsics_, Xi, disps[ix][i][j]);

      // transform homogenous point
      actSE3(tij1, qij1, Xi, Xj1);
      actSE3(tij2, qij2, Xi, Xj2);

      xnyn1 = proj(Xj1, intrinsics_);
      xnyn2 = proj(Xj2, intrinsics_);
      bool out1 = xnyn1.x < 0 || xnyn1.x >= wd || xnyn1.y < 0 || xnyn1.y >= ht;
      bool out2 = xnyn2.x < 0 || xnyn2.x >= wd || xnyn2.y < 0 || xnyn2.y >= ht;
      if (out1 && out2) {
        accum[threadIdx.x] += 1;
      }
    }

    __syncthreads();
  }
  __syncthreads(); blockReduce(accum);
  __syncthreads();

  if (thread_id == 0) {
    dist[block_id] = accum[0] / (ht*wd);
  }
}



__global__ void depth_filter_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> inds,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> thresh,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> counter)
{

  const int block_id = blockIdx.x;
  const int neigh_id = blockIdx.y;
  const int index = blockIdx.z * blockDim.x + threadIdx.x;

  // if (threadIdx.x == 0) {
  //   printf("%d %d %d %d\n", blockIdx.x, blockIdx.y, blockDim.x, threadIdx.x);
  // }

  const int num = disps.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  __shared__ int ix;
  __shared__ int jx;

  __shared__ float intrinsics_[4];

  __shared__ float ti[3], tj[3], tij[3];
  __shared__ float qi[4], qj[4], qij[4];

  if (threadIdx.x == 0) {
    ix = static_cast<int>(inds[block_id]);
    jx = (neigh_id < 3) ? ix - neigh_id - 1 : ix + neigh_id;
    intrinsics_[0] = intrinsics[0];
    intrinsics_[1] = intrinsics[1];
    intrinsics_[2] = intrinsics[2];
    intrinsics_[3] = intrinsics[3];
  }

  __syncthreads();

  if (jx < 0 || jx >= num) {
    return;
  }

  const float t = thresh[block_id];

  // load poses from global memory
  if (threadIdx.x < 3) {
    ti[threadIdx.x] = poses[ix][threadIdx.x];
    tj[threadIdx.x] = poses[jx][threadIdx.x];
  }

  if (threadIdx.x < 4) {
    qi[threadIdx.x] = poses[ix][threadIdx.x+3];
    qj[threadIdx.x] = poses[jx][threadIdx.x+3];
  }

  __syncthreads();

  if (threadIdx.x == 0) {
    relSE3(ti, qi, tj, qj, tij, qij);
  }

  //points 
  float Xi[4];
  float Xj[4];
  float2 xnyn;

  __syncthreads();

  if (index < ht*wd) {
    const int i = index / wd;
    const int j = index % wd;

    const float ui = static_cast<float>(j);
    const float vi = static_cast<float>(i);
    const float di = disps[ix][i][j];
    
    // homogenous coordinates
    iproj(ui, vi, intrinsics_, Xi, di);

    // transform homogenous point
    actSE3(tij, qij, Xi, Xj);

    xnyn = proj(Xj, intrinsics_);
    const float uj = xnyn.x;
    const float vj = xnyn.y;
    const float dj = Xj[3] / Xj[2];

    const int u0 = static_cast<int>(floor(uj));
    const int v0 = static_cast<int>(floor(vj));

    if (u0 >= 0 && v0 >= 0 && u0 < wd-1 && v0 < ht-1) {
      const float wx = ceil(uj) - uj;
      const float wy = ceil(vj) - vj;

      const float d00 = disps[jx][v0+0][u0+0];
      const float d01 = disps[jx][v0+0][u0+1];
      const float d10 = disps[jx][v0+1][u0+0];
      const float d11 = disps[jx][v0+1][u0+1];

      const float dj_hat = wy*wx*d00 + wy*(1-wx)*d01 + (1-wy)*wx*d10 + (1-wy)*(1-wx)*d11;

      const float err = abs(1.0/dj - 1.0/dj_hat);
      if       (abs(1.0/dj - 1.0/d00) < t) atomicAdd(&counter[block_id][i][j], 1.0f);
      else if  (abs(1.0/dj - 1.0/d01) < t) atomicAdd(&counter[block_id][i][j], 1.0f);
      else if  (abs(1.0/dj - 1.0/d10) < t) atomicAdd(&counter[block_id][i][j], 1.0f);
      else if  (abs(1.0/dj - 1.0/d11) < t) atomicAdd(&counter[block_id][i][j], 1.0f);
    }
  }
}



__global__ void iproj_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
    torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> points)

{

  const int block_id = blockIdx.x;
  const int index = blockIdx.y * blockDim.x + threadIdx.x;


  const int num = disps.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  __shared__ float intrinsics_[4];

  __shared__ float t[3];
  __shared__ float q[4];

  if (threadIdx.x == 0) {
    intrinsics_[0] = intrinsics[0];
    intrinsics_[1] = intrinsics[1];
    intrinsics_[2] = intrinsics[2];
    intrinsics_[3] = intrinsics[3];
  }

  __syncthreads();


  // load poses from global memory
  if (threadIdx.x < 3) {
    t[threadIdx.x] = poses[block_id][threadIdx.x];
  }

  if (threadIdx.x < 4) {
    q[threadIdx.x] = poses[block_id][threadIdx.x+3];
  }

  __syncthreads();

  //points 
  float Xi[4];
  float Xj[4];

  if (index < ht*wd) {
    const int i = index / wd;
    const int j = index % wd;

    const float ui = static_cast<float>(j);
    const float vi = static_cast<float>(i);
    const float di = disps[block_id][i][j];
    
    // homogenous coordinates
    iproj(ui, vi, intrinsics_, Xi, di);

    // transform homogenous point
    actSE3(t, q, Xi, Xj);

    points[block_id][i][j][0] = Xj[0] / Xj[3];
    points[block_id][i][j][1] = Xj[1] / Xj[3];
    points[block_id][i][j][2] = Xj[2] / Xj[3];

  }
}

__global__ void bi_inter_kernel(
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> scales,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> grids,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> outputs,
    torch::PackedTensorAccessor32<float,5,torch::RestrictPtrTraits> Jacobis)

{

  const int block_id = blockIdx.x;
  const int index = blockIdx.y * blockDim.x + threadIdx.x;

  const int num = grids.size(0);
  const int ht = grids.size(1);
  const int wd = grids.size(2);

  __syncthreads();

  if (index < ht*wd) {
    const int i = index / wd;
    const int j = index % wd;

    const float xind = grids[block_id][i][j][0];
    const float yind = grids[block_id][i][j][1];

    int x0 = floor(xind);
    int y0 = floor(yind);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float wa = (x1 - xind) * (y1 - yind);
    float wb = (x1 - xind) * (yind - y0);
    float wc = (xind - x0) * (y1 - yind);
    float wd = (xind - x0) * (yind - y0);

    outputs[block_id][i][j] = wa * scales[block_id][y0][x0] + wb * scales[block_id][y1][x0] + wc * scales[block_id][y0][x1] + wd * scales[block_id][y1][x1];
    Jacobis[block_id][i][j][y0][x0] = wa;
    Jacobis[block_id][i][j][y1][x0] = wb;
    Jacobis[block_id][i][j][y0][x1] = wc;
    Jacobis[block_id][i][j][y1][x1] = wd;
  }
}



__global__ void accum_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> inps,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ptrs,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> idxs,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> outs)
{
  
  const int block_id = blockIdx.x;
  const int D = inps.size(2);

  const int start = ptrs[block_id];
  const int end = ptrs[block_id+1];

  for (int k=threadIdx.x; k<D; k+=blockDim.x) {
    float x = 0;
    for (int i=start; i<end; i++) {
      x += inps[idxs[i]][k];
    }
    outs[block_id][k] = x;
  }  
}


__device__ void
retrSE3(const float *xi, const float* t, const float* q, float* t1, float* q1) {
  // retraction on SE3 manifold

  float dt[3] = {0, 0, 0};
  float dq[4] = {0, 0, 0, 1};
  
  expSE3(xi, dt, dq);

  q1[0] = dq[3] * q[0] + dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1];
  q1[1] = dq[3] * q[1] + dq[1] * q[3] + dq[2] * q[0] - dq[0] * q[2];
  q1[2] = dq[3] * q[2] + dq[2] * q[3] + dq[0] * q[1] - dq[1] * q[0];
  q1[3] = dq[3] * q[3] - dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2];

  actSO3(dq, t, t1);
  t1[0] += dt[0];
  t1[1] += dt[1];
  t1[2] += dt[2];
}


__global__ void pose_retr_kernel(
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> poses,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> dx,
    const int t0, const int t1, const bool fix_pose)  
{

  for (int k=t0+threadIdx.x; k<t1; k+=blockDim.x) {
    if (fix_pose) {
      // Skip updating poses if fix_pose is true
      continue;
    }
    float xi[6], q[4], q1[4], t[3], t1[3];

    t[0] = poses[k][0];
    t[1] = poses[k][1];
    t[2] = poses[k][2];

    q[0] = poses[k][3];
    q[1] = poses[k][4];
    q[2] = poses[k][5];
    q[3] = poses[k][6];
    
    for (int n=0; n<6; n++) {
      xi[n] = dx[k-t0][n];
    }

    retrSE3(xi, t, q, t1, q1);

    poses[k][0] = t1[0];
    poses[k][1] = t1[1];
    poses[k][2] = t1[2];

    poses[k][3] = q1[0];
    poses[k][4] = q1[1];
    poses[k][5] = q1[2];
    poses[k][6] = q1[3];
  }
}

__global__ void disp_retr_kernel(
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> dz,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> inds) 
{
  const int i = inds[blockIdx.x];
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  for (int k=threadIdx.x; k<ht*wd; k+=blockDim.x) {
    float d = disps[i][k/wd][k%wd] + dz[blockIdx.x][k];
    disps[i][k/wd][k%wd] = d;
  }
}

torch::Tensor accum_cuda(torch::Tensor data, torch::Tensor ix, torch::Tensor jx) {
  native_cost::Scope cost_accum_cuda_0("accum_index_D2H","transfer_D2H",true); // NATIVE_COST_PROFILE_INSERTION
  cost_accum_cuda_0.transfer((ix.is_cuda()?ix.numel()*ix.element_size():0)+(jx.is_cuda()?jx.numel()*jx.element_size():0)); // NATIVE_COST_PROFILE_INSERTION
  torch::Tensor ix_cpu = ix.to(torch::kCPU);
  torch::Tensor jx_cpu = jx.to(torch::kCPU);
  cost_accum_cuda_0.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_accum_cuda_1("accum_sort_group","cpu_index_grouping",false); // NATIVE_COST_PROFILE_INSERTION
  torch::Tensor inds = torch::argsort(ix_cpu);

  long* ix_data = ix_cpu.data_ptr<long>();
  long* jx_data = jx_cpu.data_ptr<long>();
  long* kx_data = inds.data_ptr<long>();

  int count = jx.size(0);
  std::vector<int> cols;

  torch::Tensor ptrs_cpu = torch::zeros({count+1}, 
    torch::TensorOptions().dtype(torch::kInt64));
  
  long* ptrs_data = ptrs_cpu.data_ptr<long>();
  ptrs_data[0] = 0;

  int i = 0;
  for (int j=0; j<count; j++) {
    while (i < ix.size(0) && ix_data[kx_data[i]] <= jx_data[j]) {
      if (ix_data[kx_data[i]] == jx_data[j])
        cols.push_back(kx_data[i]);
      i++;
    }
    ptrs_data[j+1] = cols.size();
  }

  torch::Tensor idxs_cpu = torch::zeros({long(cols.size())}, 
    torch::TensorOptions().dtype(torch::kInt64));

  long* idxs_data = idxs_cpu.data_ptr<long>();

  for (int i=0; i<cols.size(); i++) {
    idxs_data[i] = cols[i];
  }

  cost_accum_cuda_1.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_accum_cuda_2("accum_index_H2D_and_output_allocation","transfer_H2D_and_allocation",true); // NATIVE_COST_PROFILE_INSERTION
  cost_accum_cuda_2.transfer(ptrs_cpu.numel()*ptrs_cpu.element_size()+idxs_cpu.numel()*idxs_cpu.element_size()); // NATIVE_COST_PROFILE_INSERTION
  torch::Tensor ptrs = ptrs_cpu.to(torch::kCUDA);
  torch::Tensor idxs = idxs_cpu.to(torch::kCUDA);

  torch::Tensor out = torch::zeros({jx.size(0), data.size(1)},
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

  cost_accum_cuda_2.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_accum_cuda_3("accum_device_reduce","device_grouped_reduction",true); // NATIVE_COST_PROFILE_INSERTION
  accum_kernel<<<count, THREADS>>>(
    data.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    ptrs.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    idxs.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    out.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  return out;
}


__global__ void EEt6x6_kernel(
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> E,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Q,
    const torch::PackedTensorAccessor32<long,2,torch::RestrictPtrTraits> idx,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> S)
{

  // indicices
  const int ix = idx[blockIdx.x][0];
  const int jx = idx[blockIdx.x][1];
  const int kx = idx[blockIdx.x][2];

  const int d = E.size(1);
  const int D = E.size(2);

  float dS[15][15];
  float ei[15];
  float ej[15];

  for (int i=0; i<d; i++) {
    for (int j=0; j<d; j++) {
      dS[i][j] = 0;
    }
  }

  for (int k=threadIdx.x; k<D; k+=blockDim.x) {
    const float q = Q[kx][k];
      
    // coalesced memory read
    for (int n=0; n<d; n++) {
      ei[n] = E[ix][n][k] * q;
      ej[n] = E[jx][n][k];
    }

    // block EEt
    for (int n=0; n<d; n++) {
      for (int m=0; m<d; m++) {
        dS[n][m] += ei[n] * ej[m];
      }
    }
  }

  __syncthreads();
  __shared__ float sdata[THREADS];

  for (int n=0; n<d; n++) {
    for (int m=0; m<d; m++) {
      sdata[threadIdx.x] = dS[n][m];

      blockReduce(sdata);

      if (threadIdx.x == 0) {
        S[blockIdx.x][n][m] = sdata[0];
      }
    }
  }
}


__global__ void Ev6x1_kernel(
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> E,
    const torch::PackedTensorAccessor32<float, 2,torch::RestrictPtrTraits> Q,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> w,
    const torch::PackedTensorAccessor32<long,2,torch::RestrictPtrTraits> idx,
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> v)
{
  const int d = E.size(1);
  const int D = E.size(2);
  const int kx = idx[blockIdx.x][0];

  float b[15];
  for (int n=0; n<d; n++) {
    b[n] = 0.0;
  }

  for (int k=threadIdx.x; k<D; k+=blockDim.x) {
    const float q_w = Q[kx][k] * w[kx][k];

    for (int n=0; n<d; n++) {
      b[n] += q_w * E[blockIdx.x][n][k];
    }
  }

  __syncthreads();
  __shared__ float sdata[THREADS];

  for (int n=0; n<d; n++) {
    sdata[threadIdx.x] = b[n];
    blockReduce(sdata);

    if (threadIdx.x == 0) {
      v[blockIdx.x][n] += sdata[0];
    }
  }
}

__global__ void EvT6x1_kernel(
  const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> E,
  const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> x,
  const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> idx,
  torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> w)
{
  const int d = E.size(1);
  const int D = E.size(2);
  const int ix = idx[blockIdx.x];

  if (idx[blockIdx.x] <= 0 || idx[blockIdx.x] >= x.size(0))
    return;

  for (int k=threadIdx.x; k<D; k+=blockDim.x) {
    float dw = 0;
    for (int n=0; n<d; n++) {
      dw += E[blockIdx.x][n][k] * x[ix][n];
    }
    w[blockIdx.x][k] = dw;
  }
}



SparseBlock schur_block(torch::Tensor E,
                        torch::Tensor Q,
                        torch::Tensor w,
                        torch::Tensor ii,
                        torch::Tensor jj,
                        torch::Tensor kk,
                        const int t0,
                        const int t1)
{
  exact_cache::RoleGuard cache_schur_role(1);
  torch::Tensor ii_cpu = ii.to(torch::kCPU);
  torch::Tensor jj_cpu = jj.to(torch::kCPU);
  torch::Tensor kk_cpu = kk.to(torch::kCPU);
  const int D = E.size(1);
  const int P = t1 - t0;
  TORCH_CHECK(E.is_cuda()&&Q.is_cuda()&&w.is_cuda()&&E.device()==Q.device()&&E.device()==w.device(),"Schur requires common CUDA device");
  TORCH_CHECK(E.scalar_type()==torch::kFloat32&&Q.scalar_type()==torch::kFloat32&&w.scalar_type()==torch::kFloat32&&E.dim()==3&&D>0&&D<=15&&Q.dim()==2&&w.dim()==2&&E.size(0)==ii_cpu.numel()&&Q.sizes()==w.sizes()&&E.size(2)==Q.size(1),"unsupported Schur numeric layout");
  TORCH_CHECK(ii_cpu.scalar_type()==torch::kInt64&&jj_cpu.scalar_type()==torch::kInt64&&kk_cpu.scalar_type()==torch::kInt64&&ii_cpu.dim()==1&&jj_cpu.dim()==1&&kk_cpu.dim()==1,"Schur indices must be int64 vectors");
  TORCH_CHECK(E.device().index()==c10::cuda::current_device(),"unsupported Schur current-device mismatch");
  TORCH_CHECK(c10::cuda::getCurrentCUDAStream(E.device().index())==c10::cuda::getDefaultCUDAStream(E.device().index()),"unsupported Schur nondefault stream");
  ii_cpu=ii_cpu.contiguous();jj_cpu=jj_cpu.contiguous();kk_cpu=kk_cpu.contiguous();
  exact_cache::Key key;key.scalars={t0,t1,D,E.size(0),E.size(2),Q.size(0),Q.size(1),w.size(0),w.size(1),E.device().index()};
  for(auto stride:E.strides())key.scalars.push_back(stride);for(auto stride:Q.strides())key.scalars.push_back(stride);for(auto stride:w.strides())key.scalars.push_back(stride);
  key.arrays.emplace_back(ii_cpu.data_ptr<int64_t>(),ii_cpu.data_ptr<int64_t>()+ii_cpu.numel());key.arrays.emplace_back(jj_cpu.data_ptr<int64_t>(),jj_cpu.data_ptr<int64_t>()+jj_cpu.numel());key.arrays.emplace_back(kk_cpu.data_ptr<int64_t>(),kk_cpu.data_ptr<int64_t>()+kk_cpu.numel());
  std::string cache_path;auto cache_topology=native_cache::topology(key,false,cache_path);
  torch::Tensor ix_cuda=cache_topology->ix_cuda;
  torch::Tensor jx_cuda=cache_topology->jx_cuda;
  torch::Tensor ii2_cpu=cache_topology->ii_cpu;
  torch::Tensor jj2_cpu=cache_topology->jj_cpu;

  torch::Tensor S = torch::zeros({ix_cuda.size(0), D, D}, 
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

  torch::Tensor v = torch::zeros({jx_cuda.size(0), D},
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

  EEt6x6_kernel<<<ix_cuda.size(0), THREADS>>>(
    E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Q.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    ix_cuda.packed_accessor32<long,2,torch::RestrictPtrTraits>(),
    S.packed_accessor32<float,3,torch::RestrictPtrTraits>());

  Ev6x1_kernel<<<jx_cuda.size(0), THREADS>>>(
    E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Q.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    w.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    jx_cuda.packed_accessor32<long,2,torch::RestrictPtrTraits>(),
    v.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  // schur block
  SparseBlock A(P, D);
  A.update_lhs(S, ii2_cpu, jj2_cpu);
  A.update_rhs(v, jj_cpu - t0);

  native_cache::schur_shadow(E, Q, w, cache_topology, S, v, P, D);
  return A;
}

std::vector<torch::Tensor> proj_trans_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics,
    torch::Tensor targets,
    torch::Tensor weights,
    torch::Tensor ii,
    torch::Tensor jj)
{
  auto opts = poses.options();
  const int num = ii.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  std::tuple<torch::Tensor, torch::Tensor> kuniq = torch::_unique(ii, true, true);
  torch::Tensor kx = std::get<0>(kuniq);

  // initialize buffers
  torch::Tensor Cii = torch::zeros({num, ht*wd}, opts);
  torch::Tensor wi = torch::zeros({num, ht*wd}, opts);

  projective_transform2_kernel<<<num, THREADS>>>(
    targets.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    weights.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    Cii.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    wi.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  torch::Tensor C = accum_cuda(Cii, ii, kx);
  torch::Tensor w = accum_cuda(wi, ii, kx);

  return {C, w};
}


std::vector<torch::Tensor> ba_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics,
    torch::Tensor targets,
    torch::Tensor weights,
    torch::Tensor eta,
    torch::Tensor ii,
    torch::Tensor jj,
    const int t0,
    const int t1,
    const int iterations,
    const float lm,
    const float ep,
    const bool motion_only,
    const bool fix_pose)
{
  exact_cache::NativeGuard cache_native_context(1); // EXACT_CACHE_INSERTION
  auto opts = poses.options();
  const int num = ii.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  torch::Tensor ts = torch::arange(t0, t1).to(torch::kCUDA);
  torch::Tensor ii_exp = torch::cat({ts, ii}, 0);
  torch::Tensor jj_exp = torch::cat({ts, jj}, 0);

  std::tuple<torch::Tensor, torch::Tensor> kuniq = 
    torch::_unique(ii_exp, true, true);

  torch::Tensor kx = std::get<0>(kuniq);
  torch::Tensor kk_exp = std::get<1>(kuniq);

  // torch::Tensor dx;
  torch::Tensor dx = torch::zeros({t1 - t0, 6}, opts);
  torch::Tensor dz;
  torch::Tensor Linv, dzcov;

  // initialize buffers
  torch::Tensor Hs = torch::zeros({4, num, 6, 6}, opts);
  torch::Tensor vs = torch::zeros({2, num, 6}, opts);
  torch::Tensor Eii = torch::zeros({num, 6, ht*wd}, opts);
  torch::Tensor Eij = torch::zeros({num, 6, ht*wd}, opts);
  torch::Tensor Cii = torch::zeros({num, ht*wd}, opts);
  torch::Tensor wi = torch::zeros({num, ht*wd}, opts);

  for (int itr=0; itr<iterations; itr++) {
  exact_cache::native.iteration=itr; // EXACT_CACHE_INSERTION

    projective_transform_kernel<<<num, THREADS>>>(
      targets.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
      weights.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
      poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
      ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      Hs.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
      vs.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Eii.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Eij.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Cii.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      wi.packed_accessor32<float,2,torch::RestrictPtrTraits>());


    // pose x pose block
    SparseBlock A(t1 - t0, 6);

    A.update_lhs(Hs.reshape({-1, 6, 6}), 
        torch::cat({ii, ii, jj, jj}) - t0, 
        torch::cat({ii, jj, ii, jj}) - t0);

    A.update_rhs(vs.reshape({-1, 6}), 
        torch::cat({ii, jj}) - t0);

    if (motion_only) {
      dx = A.solve(lm, ep);

      // update poses
      pose_retr_kernel<<<1, THREADS>>>(
        poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
        dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(), t0, t1, fix_pose);
    }
    else if (fix_pose) {
      torch::Tensor C = accum_cuda(Cii, ii, kx);
      torch::Tensor w = accum_cuda(wi, ii, kx);
      torch::Tensor Q = 1.0 / (C + eta.view({-1, ht*wd}));
      dx = torch::zeros_like(dx, dx.options().device(torch::kCUDA));  // No pose updates
      dz = Q * w; 
      // update disparity maps
      disp_retr_kernel<<<kx.size(0), THREADS>>>(
        disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
        dz.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
        kx.packed_accessor32<long,1,torch::RestrictPtrTraits>());
        
    }
    else {
      torch::Tensor C = accum_cuda(Cii, ii, kx);
      torch::Tensor w = accum_cuda(wi, ii, kx);
      torch::Tensor Q = 1.0 / (C + eta.view({-1, ht*wd}));

      torch::Tensor Ei = accum_cuda(Eii.view({num, 6*ht*wd}), ii, ts).view({t1-t0, 6, ht*wd});
      torch::Tensor E = torch::cat({Ei, Eij}, 0);

      if (fix_pose) {
        dx = torch::zeros_like(dx, dx.options().device(torch::kCUDA));  // No pose updates
      } else {
        SparseBlock S = schur_block(E, Q, w, ii_exp, jj_exp, kk_exp, t0, t1);
        dx = (A - S).solve(lm, ep);
      }

      // SparseBlock S = schur_block(E, Q, w, ii_exp, jj_exp, kk_exp, t0, t1);
      // dx = (A - S).solve(lm, ep);

      torch::Tensor ix = jj_exp - t0;
      torch::Tensor dw = torch::zeros({ix.size(0), ht*wd}, opts);

      EvT6x1_kernel<<<ix.size(0), THREADS>>>(
        E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
        dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
        ix.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        dw.packed_accessor32<float,2,torch::RestrictPtrTraits>());

      // dz = Q * (w - accum_cuda(dw, ii_exp, kx));

      // if (fix_pose) {
      //   // // Pixelwise regularization
      //   // torch::Tensor damping_factor = torch::full({ht * wd}, 1e-4, opts);

      //   // torch::Tensor lambda = torch::full_like(C, damping_factor);  // Add a small damping factor
      //   // // Disparity update step
      //   // dz = Q * w / (C + lambda);
      //   // torch::Tensor damping_factor = torch::full_like(C, 1e-4, C.options());
      //   // dz = Q * w / torch::clamp(C + damping_factor, 1e-6, std::numeric_limits<float>::max());

      //   dz = Q * w;  // Simplified update when poses are fixed
      // } else {
      //   dz = Q * (w - accum_cuda(dw, ii_exp, kx));
      // }

      if (fix_pose) {
        dz = Q * w;  // Simplified update when poses are fixed
      } else {
        dz = Q * (w - accum_cuda(dw, ii_exp, kx));
      }

      // update poses
      pose_retr_kernel<<<1, THREADS>>>(
        poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
        dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(), t0, t1, fix_pose);

      // update disparity maps
      disp_retr_kernel<<<kx.size(0), THREADS>>>(
        disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
        dz.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
        kx.packed_accessor32<long,1,torch::RestrictPtrTraits>());
    }

  }

  return {dx, dz, dzcov};
}


__global__ void body_centric_projective_transform_kernel(
  const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> target,
  const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> weight,
  const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
  const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intrinsics,
  const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Tij,
  const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Tibj,
  const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> Tcb,
  const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,
  const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> jj,
  torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> Hs,
  torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> vs,
  torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Eii,
  torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Eij,
  torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Cii,
  torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> bz)
{
const int block_id = blockIdx.x;
const int thread_id = threadIdx.x;

const int ht = disps.size(1);
const int wd = disps.size(2);

int ix = static_cast<int>(ii[block_id]);
int jx = static_cast<int>(jj[block_id]);

__shared__ float intrinsics_[4];

__shared__ float fx;
__shared__ float fy;

__shared__ float tij[3], tibj[3], tcb[3];
__shared__ float qij[4], qibj[4], qcb[4];
__shared__ float basesize;

// load intrinsics from global memory
if (thread_id == 0) {
  intrinsics_[0] = intrinsics[0];
  intrinsics_[1] = intrinsics[1];
  intrinsics_[2] = intrinsics[2];
  intrinsics_[3] = intrinsics[3];
  fx = intrinsics[0];
  fy = intrinsics[1];
}

__syncthreads();


if (thread_id < 3) {
  tij[thread_id] = Tij[block_id][thread_id];
  tibj[thread_id] = Tibj[block_id][thread_id];
  tcb[thread_id] = Tcb[thread_id];
}

if (thread_id < 4) {
  qij[thread_id] = Tij[block_id][thread_id+3];
  qibj[thread_id] = Tibj[block_id][thread_id+3];
  qcb[thread_id] = Tcb[thread_id+3];
}

__syncthreads();

if (thread_id == 0) {
  basesize = sqrtf(tij[0] * tij[0] + tij[1] * tij[1] + tij[2] * tij[2]) * 40;
  basesize = (basesize < 5.) ? 5. : basesize;
  basesize = (basesize > 100.) ? 100. : basesize;
  basesize = 1. / basesize;
}

__syncthreads();

//points 
float Xi[4];
float Xj[4];
float2 xnyn;

// jacobians
float Jp[6];
float Jx[12];
float Jjc[6];
float Jz;

float* Ji = &Jx[0];
float* Jj = &Jx[6];

// hessians
float hij[12*(12+1)/2];

float vi[6], vj[6];

int l;
for (l=0; l<12*(12+1)/2; l++) {
  hij[l] = 0;
}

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
  float di = disps[ix][i][j];
  iproj(u, v, intrinsics_, Xi, di);

  // transform homogenous point
  actSE3(tij, qij, Xi, Xj);

  if (Xi[3] > basesize && Xj[3] > basesize) {

    xnyn = proj_ba(Xj, intrinsics_);
    const float x = Xj[0];
    const float y = Xj[1];
    const float z = (Xj[2] < MIN_DEPTH) ? 0.0 : Xj[2];
    const float hb = Xj[3];

    float wu = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][0][i][j];
    float wv = (Xj[2] < MIN_DEPTH) ? 0.0 : .001 * weight[block_id][1][i][j];
    const float ru = target[block_id][0][i][j] - xnyn.x;
    const float rv = target[block_id][1][i][j] - xnyn.y;

    const float d = (Xj[2] < MIN_DEPTH) ? 0.0 : 1.0 / Xj[2];
    const float d2 = d * d;
    Jp[0] = fx * d;
    Jp[1] = 0;
    Jp[2] = fx * (-x * d2);
    Jp[3] = 0;
    Jp[4] = fy * d;
    Jp[5] = fy * (-y * d2);

    Jz = Jp[0] * tij[0] + Jp[1] * tij[1] + Jp[2] * tij[2];
    Cii[block_id][k] = wu * Jz * Jz;
    bz[block_id][k] = wu * ru * Jz;

    if (ix != jx) {
      Jjc[0] = Jp[0] * hb;
      Jjc[1] = Jp[1] * hb;
      Jjc[2] = Jp[2] * hb;
      Jjc[3] = Jp[1] * -z + Jp[2] * y;
      Jjc[4] = Jp[0] * z + Jp[2] * -x;
      Jjc[5] = Jp[0] * -y + Jp[1] * x;

      adjSE3(tibj, qibj, Jjc, Ji);
      adjSE3(tcb, qcb, Jjc, Jj);
      for (int n=0; n<6; n++) Ji[n] *= -1;

      l=0;
      for (int n=0; n<12; n++) {
        for (int m=0; m<=n; m++) {
          hij[l] += wu * Jx[n] * Jx[m];
          l++;
        }
      }

      for (int n=0; n<6; n++) {
        vi[n] += wu * ru * Ji[n];
        vj[n] += wu * ru * Jj[n];

        Eii[block_id][n][k] = wu * Jz * Ji[n];
        Eij[block_id][n][k] = wu * Jz * Jj[n];
      }
    }

    // y - coordinate
    Jz = Jp[3] * tij[0] + Jp[4] * tij[1] + Jp[5] * tij[2];
    Cii[block_id][k] += wv * Jz * Jz;
    bz[block_id][k] += wv * rv * Jz;

    if (ix != jx) {
      Jjc[0] = Jp[3] * hb;
      Jjc[1] = Jp[4] * hb;
      Jjc[2] = Jp[5] * hb;
      Jjc[3] = Jp[4] * -z + Jp[5] * y;
      Jjc[4] = Jp[3] * z + Jp[5] * -x;
      Jjc[5] = Jp[3] * -y + Jp[4] * x;

      adjSE3(tibj, qibj, Jjc, Ji);
      adjSE3(tcb, qcb, Jjc, Jj);
      for (int n=0; n<6; n++) Ji[n] *= -1;

      l=0;
      for (int n=0; n<12; n++) {
        for (int m=0; m<=n; m++) {
          hij[l] += wv * Jx[n] * Jx[m];
          l++;
        }
      }

      for (int n=0; n<6; n++) {
        vi[n] += wv * rv * Ji[n];
        vj[n] += wv * rv * Jj[n];

        Eii[block_id][n][k] += wv * Jz * Ji[n];
        Eij[block_id][n][k] += wv * Jz * Jj[n];
      }
    }
  }
}

__syncthreads();

__shared__ float sdata[THREADS];
for (int n=0; n<6; n++) {
  sdata[threadIdx.x] = vi[n];
  blockReduce(sdata);
  if (threadIdx.x == 0) {
    vs[0][block_id][n] = sdata[0];
  }

  __syncthreads();

  sdata[threadIdx.x] = vj[n];
  blockReduce(sdata);
  if (threadIdx.x == 0) {
    vs[1][block_id][n] = sdata[0];
  }

}

l=0;
for (int n=0; n<12; n++) {
  for (int m=0; m<=n; m++) {
    sdata[threadIdx.x] = hij[l];
    blockReduce(sdata);

    if (threadIdx.x == 0) {
      if (n<6 && m<6) {
        Hs[0][block_id][n][m] = sdata[0];
        Hs[0][block_id][m][n] = sdata[0];
      }
      else if (n >=6 && m<6) {
        Hs[1][block_id][m][n-6] = sdata[0];
        Hs[2][block_id][n-6][m] = sdata[0];
      }
      else {
        Hs[3][block_id][n-6][m-6] = sdata[0];
        Hs[3][block_id][m-6][n-6] = sdata[0];
      }
    }

    l++;
  }
}
}


torch::Tensor inertial_ba_cuda(
  torch::Tensor poses,
  torch::Tensor disps,
  torch::Tensor intrinsics,
  torch::Tensor Tij,
  torch::Tensor Tibj,
  torch::Tensor Tcb,
  torch::Tensor Hint,
  torch::Tensor vint,
  torch::Tensor targets,
  torch::Tensor weights,
  torch::Tensor eta,
  torch::Tensor ii,
  torch::Tensor jj,
  const int t0,
  const int t1,
  const int iterations,
  const float lm,
  const float ep,
  const bool fix_pose
  )
{
  exact_cache::NativeGuard cache_native_context(2); // EXACT_CACHE_INSERTION
native_cost::Scope cost_setup("inertial_device_setup","device_setup",true); // NATIVE_COST_PROFILE_INSERTION
auto opts = poses.options();
const int num = ii.size(0);
const int ht = disps.size(1);
const int wd = disps.size(2);
const int D = 15;

torch::Tensor ts = torch::arange(t0, t1).to(torch::kCUDA);
torch::Tensor ii_exp = torch::cat({ts, ii}, 0);
torch::Tensor jj_exp = torch::cat({ts, jj}, 0);

std::tuple<torch::Tensor, torch::Tensor> kuniq = 
  torch::_unique(ii_exp, true, true);

torch::Tensor kx = std::get<0>(kuniq);
torch::Tensor kk_exp = std::get<1>(kuniq);
  
torch::Tensor dx;
torch::Tensor dz;

// initialize buffers
torch::Tensor Hs = torch::zeros({4, num, D, D}, opts);
torch::Tensor vs = torch::zeros({2, num, D}, opts);
torch::Tensor Eii = torch::zeros({num, D, ht*wd}, opts);
torch::Tensor Eij = torch::zeros({num, D, ht*wd}, opts);
torch::Tensor Cii = torch::zeros({num, ht*wd}, opts);
torch::Tensor wi = torch::zeros({num, ht*wd}, opts);

cost_setup.finish(); // NATIVE_COST_PROFILE_INSERTION
for (int itr=0; itr<iterations; itr++) {
  exact_cache::native.iteration=itr; // EXACT_CACHE_INSERTION

  native_cost::current_iteration=itr; // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_iteration("inertial_iteration","iteration"); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_linearization("inertial_linearization","device_linearization",true); // NATIVE_COST_PROFILE_INSERTION
  body_centric_projective_transform_kernel<<<num, THREADS>>>(
    targets.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    weights.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    Tij.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    Tibj.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    Tcb.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    Hs.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    vs.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Eii.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Eij.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Cii.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    wi.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  cost_linearization.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_constraints("inertial_constraint_pack","device_constraint_pack",true); // NATIVE_COST_PROFILE_INSERTION
  // pose x pose block
  SparseBlock A(t1 - t0, D);

  // add constraints
  torch::Tensor Hs_all = torch::cat({Hs.reshape({-1,D,D}), Hint.reshape({-1,D,D})});
  torch::Tensor vs_all = torch::cat({vs.reshape({-1,D}), vint.reshape({-1,D})});

  torch::Tensor iii = torch::arange(t0-1, t1-1).to(torch::kCUDA);
  torch::Tensor jji = iii + 1;
  torch::Tensor ind1_all = torch::cat({ii, ii, jj, jj, iii, iii, jji, jji, iii, iii, jji, jji, iii, iii});
  torch::Tensor ind2_all = torch::cat({ii, jj, ii, jj, iii, jji, iii, jji, iii, jji, iii, jji, iii, iii});
  torch::Tensor ind3_all = torch::cat({ii, jj, iii, jji, iii, jji, iii});

  cost_constraints.finish(); // NATIVE_COST_PROFILE_INSERTION
  A.update_lhs(Hs_all, ind1_all - t0, ind2_all - t0);
  A.update_rhs(vs_all, ind3_all - t0);

  // solve system
  torch::Tensor C = accum_cuda(Cii, ii, kx);
  torch::Tensor w = accum_cuda(wi, ii, kx);
  torch::Tensor Q = 1.0 / (C + eta.view({-1, ht*wd}));

  torch::Tensor Ei = accum_cuda(Eii.view({num, D*ht*wd}), ii, ts).view({t1-t0, D, ht*wd});
  torch::Tensor E = torch::cat({Ei, Eij}, 0);

  SparseBlock S = schur_block(E, Q, w, ii_exp, jj_exp, kk_exp, t0, t1);
  dx = (A - S).solve(lm, ep);

  native_cost::Scope cost_backsub("inertial_depth_backsubstitution","device_backsubstitution",true); // NATIVE_COST_PROFILE_INSERTION
  torch::Tensor ix = jj_exp - t0;
  torch::Tensor dw = torch::zeros({ix.size(0), ht*wd}, opts);

  EvT6x1_kernel<<<ix.size(0), THREADS>>>(
    E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    ix.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    dw.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  dz = Q * (w - accum_cuda(dw, ii_exp, kx));

  cost_backsub.finish(); // NATIVE_COST_PROFILE_INSERTION
  native_cost::Scope cost_update("inertial_pose_disparity_update","device_update",true); // NATIVE_COST_PROFILE_INSERTION
  // update poses
  pose_retr_kernel<<<1, THREADS>>>(
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(), t0, t1, fix_pose);

  // update disparity maps
  disp_retr_kernel<<<kx.size(0), THREADS>>>(
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    dz.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    kx.packed_accessor32<long,1,torch::RestrictPtrTraits>());
}

return dx;
}

std::vector<torch::Tensor> pgba_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor eta,
    torch::Tensor Hs,
    torch::Tensor vs,
    torch::Tensor Eii,
    torch::Tensor Eij,
    torch::Tensor Cii,
    torch::Tensor wi,
    torch::Tensor Hsp,
    torch::Tensor vsp,
    torch::Tensor ii,
    torch::Tensor jj,
    torch::Tensor iip,
    torch::Tensor jjp,
    const int t0,
    const int t1,
    const float lm,
    const float ep,
    const bool use_vision_constraints)
{
  exact_cache::NativeGuard cache_native_context(3); // EXACT_CACHE_INSERTION
  exact_cache::native.iteration=0; // EXACT_CACHE_INSERTION
  auto opts = poses.options();
  const int num = ii.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);
  const int D = 7;

  torch::Tensor ts = torch::arange(t0, t1).to(torch::kCUDA);
  torch::Tensor ii_exp = torch::cat({ts, ii}, 0);
  torch::Tensor jj_exp = torch::cat({ts, jj}, 0);

  std::tuple<torch::Tensor, torch::Tensor> kuniq =
    torch::_unique(ii_exp, true, true);

  torch::Tensor kx = std::get<0>(kuniq);
  torch::Tensor kk_exp = std::get<1>(kuniq);

  torch::Tensor dx, dz;
  torch::Tensor Linv, dzcov;

  // pose x pose block
  SparseBlock A(t1 - t0, D);

  // add constraints
  torch::Tensor iii = torch::arange(0, t1-1).to(torch::kCUDA);
  torch::Tensor jji = iii + 1;

  torch::Tensor Hs_all, vs_all, ind1_all, ind2_all, ind3_all;
  if (use_vision_constraints) {
    Hs_all = torch::cat({Hs.reshape({-1,D,D}), Hsp.reshape({-1,D,D})});
    vs_all = torch::cat({vs.reshape({-1,D}), vsp.reshape({-1,D})});
    ind1_all = torch::cat({ii, ii, jj, jj, iip, iip, jjp, jjp});
    ind2_all = torch::cat({ii, jj, ii, jj, iip, jjp, iip, jjp});
    ind3_all = torch::cat({ii, jj, iip, jjp});
  } else {
    Hs_all = Hsp.reshape({-1,D,D});
    vs_all = vsp.reshape({-1,D});
    ind1_all = torch::cat({iip, iip, jjp, jjp});
    ind2_all = torch::cat({iip, jjp, iip, jjp});
    ind3_all = torch::cat({iip, jjp});
  }

  // // DEBUG: print iip, jjp, and first Hs_all block
  // {
  //   auto iip_cpu = iip.to(torch::kCPU);
  //   auto jjp_cpu = jjp.to(torch::kCPU);
  //   std::cout << "[PGBA DEBUG] t0=" << t0 << " t1=" << t1
  //             << " use_vision=" << use_vision_constraints << std::endl;
  //   std::cout << "[PGBA DEBUG] iip: " << iip_cpu << std::endl;
  //   std::cout << "[PGBA DEBUG] jjp: " << jjp_cpu << std::endl;
  //   if (Hs_all.size(0) > 0) {
  //     auto H0_cpu = Hs_all[0].to(torch::kCPU).to(torch::kFloat64);
  //     std::cout << "[PGBA DEBUG] Hs_all[0] (7x7):\n" << H0_cpu << std::endl;
  //   }
  //   std::cout << "[PGBA DEBUG] Hs_all shape: " << Hs_all.sizes()
  //             << " dtype: " << Hs_all.dtype() << std::endl;
  // }

  A.update_lhs(Hs_all, ind1_all - t0, ind2_all - t0);
  A.update_rhs(vs_all, ind3_all - t0);

  // solve system
  torch::Tensor C = accum_cuda(Cii, ii, kx);
  torch::Tensor w = accum_cuda(wi, ii, kx);
  torch::Tensor Q = 1.0 / (C + eta.view({-1, ht*wd}));

  torch::Tensor Ei = accum_cuda(Eii.view({num, D*ht*wd}), ii, ts).view({t1-t0, D, ht*wd});
  torch::Tensor E = torch::cat({Ei, Eij}, 0);

  SparseBlock S = schur_block(E, Q, w, ii_exp, jj_exp, kk_exp, t0, t1);
  // When not using vision constraints, A contains only IMU/LC terms.
  // Subtracting the visual Schur complement S from a vision-free A makes
  // B = A - S indefinite (S can dominate), causing SimplicialLLT to fail.
  SparseBlock B = use_vision_constraints ? A - S : A;
  dx = B.solve(lm, ep);
  torch::Tensor ix = jj_exp - t0;
  torch::Tensor dw = torch::zeros({ix.size(0), ht*wd}, opts);

  EvT6x1_kernel<<<ix.size(0), THREADS>>>(
    E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    dx.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    ix.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    dw.packed_accessor32<float,2,torch::RestrictPtrTraits>());

  dz = Q * (w - accum_cuda(dw, ii_exp, kx));

  // update disparity maps
  disp_retr_kernel<<<kx.size(0), THREADS>>>(
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    dz.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    kx.packed_accessor32<long,1,torch::RestrictPtrTraits>());

  return {dx, dz};
}


torch::Tensor frame_distance_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics,
    torch::Tensor ii,
    torch::Tensor jj,
    const float beta)
{
  auto opts = poses.options();
  const int num = ii.size(0);

  torch::Tensor dist = torch::zeros({num}, opts);

  frame_distance_kernel<<<num, THREADS>>>(
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    dist.packed_accessor32<float,1,torch::RestrictPtrTraits>(), beta);

  return dist;
}

torch::Tensor covis_distance_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics,
    torch::Tensor ii)
{
  auto opts = poses.options();
  const int num = ii.size(0);

  torch::Tensor dist = torch::zeros({num}, opts);

  covis_distance_kernel<<<num, THREADS>>>(
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    dist.packed_accessor32<float,1,torch::RestrictPtrTraits>());

  return dist;
}


torch::Tensor depth_filter_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics,
    torch::Tensor ix,
    torch::Tensor thresh)
{
  const int num = ix.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  torch::Tensor counter = torch::zeros({num, ht, wd}, disps.options());

  dim3 blocks(num, 6, NUM_BLOCKS(ht * wd));

  depth_filter_kernel<<<blocks, THREADS>>>(
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    ix.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
    thresh.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    counter.packed_accessor32<float,3,torch::RestrictPtrTraits>());

  return counter;
}


torch::Tensor iproj_cuda(
    torch::Tensor poses,
    torch::Tensor disps,
    torch::Tensor intrinsics)
{

  const int nm = disps.size(0);
  const int ht = disps.size(1);
  const int wd = disps.size(2);

  auto opts = disps.options();
  torch::Tensor points = torch::zeros({nm, ht, wd, 3}, opts);

  dim3 blocks(nm, NUM_BLOCKS(ht * wd));

  iproj_kernel<<<blocks, THREADS>>>(
    poses.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
    disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    intrinsics.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
    points.packed_accessor32<float,4,torch::RestrictPtrTraits>());

  return points;

}

std::vector<torch::Tensor> bi_inter_cuda(
    torch::Tensor scales,
    torch::Tensor grids)
{

  const int nm = grids.size(0);
  const int ht = grids.size(1);
  const int wd = grids.size(2);
  const int hs = scales.size(1);
  const int ws = scales.size(2);

  auto opts = grids.options();
  torch::Tensor outputs = torch::zeros({nm, ht, wd}, opts);
  torch::Tensor Jacobis = torch::zeros({nm, ht, wd, hs, ws}, opts);

  dim3 blocks(nm, NUM_BLOCKS(ht * wd));

  bi_inter_kernel<<<blocks, THREADS>>>(
    scales.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    grids.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    outputs.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    Jacobis.packed_accessor32<float,5,torch::RestrictPtrTraits>());

  return {outputs, Jacobis};

}


// ============================================================================
// Bias Prior Factors CUDA Kernel
// Computes H = J^T @ info @ J and v = J^T @ info @ err for bias prior factors
// where J is a sparse 6x15 matrix with eye(6) in columns 9:15
// ============================================================================

__global__ void bias_prior_factors_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> biass,  // (N, 6) all biases
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,      // (num,) indices
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> H,            // (num, 15, 15) output Hessians
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> v,            // (num, 15) output residuals
    const float preint_scale)
{
  const int k = blockIdx.x;  // edge index
  const int tid = threadIdx.x;

  if (k >= ii.size(0)) return;

  const long idx = ii[k];

  // Information matrix diagonal values (preint_scale already applied)
  // info = diag([1e3, 1e3, 1e3, 1e2, 1e2, 1e2]) * preint_scale
  const float info_vals[6] = {
    1e3f * preint_scale, 1e3f * preint_scale, 1e3f * preint_scale,
    1e2f * preint_scale, 1e2f * preint_scale, 1e2f * preint_scale
  };

  // Compute error: err = bias_ref - bias[idx] (bias_ref is biass[0])
  // J = [0_{6x9} | I_6], so:
  // H = J^T @ info @ J has only 6x6 block at [9:15, 9:15] = info
  // v = J^T @ info @ err has only 6 elements at [9:15] = info @ err

  // Each thread handles part of the work
  // Thread 0-5: compute error and diagonal H, and v
  if (tid < 6) {
    const float err = biass[0][tid] - biass[idx][tid];
    const float info_val = info_vals[tid];

    // H[9+tid, 9+tid] = info[tid, tid] (diagonal)
    H[k][9 + tid][9 + tid] = info_val;

    // v[9+tid] = info[tid,tid] * err[tid]
    v[k][9 + tid] = info_val * err;
  }

  // Zero out all other elements (H is 15x15, v is 15)
  // Threads work in parallel to zero the non-diagonal elements of the 6x6 block
  // and the rest of H and v
  GPU_1D_KERNEL_LOOP(i, 15) {
    // Zero out v[0:9]
    if (i < 9) {
      v[k][i] = 0.0f;
    }

    // Zero out H rows 0-8 (all columns)
    for (int j = 0; j < 15; j++) {
      if (i < 9) {
        H[k][i][j] = 0.0f;
      }
    }

    // Zero out H columns 0-8 for rows 9-14
    if (i >= 9) {
      for (int j = 0; j < 9; j++) {
        H[k][i][j] = 0.0f;
      }
      // Zero out off-diagonal elements in the 6x6 block
      for (int j = 9; j < 15; j++) {
        if (i != j) {
          H[k][i][j] = 0.0f;
        }
      }
    }
  }
}

std::vector<torch::Tensor> bias_prior_factors_cuda(
    torch::Tensor biass,     // (N, 6) bias states for all keyframes
    torch::Tensor ii,        // (num,) indices for which to compute factors
    const float preint_scale)
{
  auto opts = biass.options();
  const int num = ii.size(0);
  const int D = 15;

  // Output tensors: H is (num, 15, 15), v is (num, 15)
  torch::Tensor H = torch::zeros({num, D, D}, opts);
  torch::Tensor v = torch::zeros({num, D}, opts);

  if (num > 0) {
    bias_prior_factors_kernel<<<num, THREADS>>>(
      biass.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      H.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      v.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      preint_scale);
  }

  // Add batch dimension to match Python API: (1, num, 15, 15), (1, num, 15)
  return {H.unsqueeze(0), v.unsqueeze(0)};
}


// ============================================================================
// Bias Consistency Factors CUDA Kernel
// Computes H and v for bias consistency factors between consecutive frames
// J_i = [0_{6x9} | I_6], J_j = -J_i
// ============================================================================

__global__ void bias_factors_kernel(
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> biass,   // (N, 6) all biases
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> info2s,  // (num, 6, 6) info matrices
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> ii,       // (num,) source indices
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> jj,       // (num,) target indices
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Hii,           // (num, 15, 15) output
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Hij,           // (num, 15, 15) output
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Hji,           // (num, 15, 15) output
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> Hjj,           // (num, 15, 15) output
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> vi,            // (num, 15) output
    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> vj,            // (num, 15) output
    const float preint_scale)
{
  const int k = blockIdx.x;  // edge index
  const int tid = threadIdx.x;

  if (k >= ii.size(0)) return;

  const long idx_i = ii[k];
  const long idx_j = jj[k];

  // Compute error: err = bias[j] - bias[i]
  // J_i = [0 | I_6], J_j = -J_i = [0 | -I_6]
  //
  // H_ii = J_i^T @ info @ J_i -> 9:15 x 9:15 block = info
  // H_ij = J_i^T @ info @ J_j -> 9:15 x 9:15 block = -info
  // H_ji = J_j^T @ info @ J_i -> 9:15 x 9:15 block = -info
  // H_jj = J_j^T @ info @ J_j -> 9:15 x 9:15 block = info
  // v_i = J_i^T @ info @ err -> 9:15 = info @ err
  // v_j = J_j^T @ info @ err -> 9:15 = -info @ err

  // Use shared memory for info matrix and error
  __shared__ float s_info[6][6];
  __shared__ float s_err[6];
  __shared__ float s_info_err[6];

  // Load info matrix and compute error (threads 0-35 load info, 0-5 compute error)
  if (tid < 36) {
    int row = tid / 6;
    int col = tid % 6;
    s_info[row][col] = preint_scale * info2s[k][row][col];
  }
  if (tid < 6) {
    s_err[tid] = biass[idx_j][tid] - biass[idx_i][tid];
  }
  __syncthreads();

  // Compute info @ err
  if (tid < 6) {
    float sum = 0.0f;
    for (int c = 0; c < 6; c++) {
      sum += s_info[tid][c] * s_err[c];
    }
    s_info_err[tid] = sum;
  }
  __syncthreads();

  // Fill H matrices and v vectors
  // Each thread handles multiple elements
  GPU_1D_KERNEL_LOOP(idx, 15 * 15 + 15 + 15) {
    if (idx < 15 * 15) {
      // H matrix elements
      int row = idx / 15;
      int col = idx % 15;

      if (row >= 9 && row < 15 && col >= 9 && col < 15) {
        // 6x6 block at [9:15, 9:15]
        int r6 = row - 9;
        int c6 = col - 9;
        float info_val = s_info[r6][c6];

        Hii[k][row][col] = info_val;
        Hij[k][row][col] = -info_val;
        Hji[k][row][col] = -info_val;
        Hjj[k][row][col] = info_val;
      } else {
        // Zero elsewhere
        Hii[k][row][col] = 0.0f;
        Hij[k][row][col] = 0.0f;
        Hji[k][row][col] = 0.0f;
        Hjj[k][row][col] = 0.0f;
      }
    } else if (idx < 15 * 15 + 15) {
      // vi elements
      int i = idx - 15 * 15;
      if (i >= 9 && i < 15) {
        vi[k][i] = s_info_err[i - 9];
      } else {
        vi[k][i] = 0.0f;
      }
    } else {
      // vj elements
      int i = idx - 15 * 15 - 15;
      if (i >= 9 && i < 15) {
        vj[k][i] = -s_info_err[i - 9];
      } else {
        vj[k][i] = 0.0f;
      }
    }
  }
}

std::vector<torch::Tensor> bias_factors_cuda(
    torch::Tensor biass,      // (N, 6) bias states for all keyframes
    torch::Tensor info2s,     // (num, 6, 6) info matrices from preintegrators
    torch::Tensor ii,         // (num,) source indices
    torch::Tensor jj,         // (num,) target indices
    const float preint_scale)
{
  auto opts = biass.options();
  const int num = ii.size(0);
  const int D = 15;

  // Output tensors
  torch::Tensor Hii = torch::zeros({num, D, D}, opts);
  torch::Tensor Hij = torch::zeros({num, D, D}, opts);
  torch::Tensor Hji = torch::zeros({num, D, D}, opts);
  torch::Tensor Hjj = torch::zeros({num, D, D}, opts);
  torch::Tensor vi = torch::zeros({num, D}, opts);
  torch::Tensor vj = torch::zeros({num, D}, opts);

  if (num > 0) {
    bias_factors_kernel<<<num, THREADS>>>(
      biass.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      info2s.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      Hii.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Hij.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Hji.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      Hjj.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      vi.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      vj.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
      preint_scale);
  }

  // Add batch dimension to match Python API
  return {Hii.unsqueeze(0), Hij.unsqueeze(0), Hji.unsqueeze(0), Hjj.unsqueeze(0),
          vi.unsqueeze(0), vj.unsqueeze(0)};
}

// EXACT_CACHE_CUDA_HELPER_BEGIN
#include "cache_api.h"
#include "cache_assembly_api_forward.h"
#include "native_cost_profile.h"
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAStream.h>
#include <cstring>
namespace native_cache {
namespace {
thread_local exact_cache::LRU<TopologyPayload> store,shadow_store;
thread_local exact_cache::Counters stats,shadow_stats;
thread_local std::vector<exact_cache::Record> records;
uint64_t hash_bytes(torch::Tensor tensor){tensor=tensor.to(torch::kCPU).contiguous();const unsigned char* data=static_cast<const unsigned char*>(tensor.data_ptr());uint64_t h=1469598103934665603ULL;for(int64_t i=0;i<tensor.numel()*tensor.element_size();i++){h^=data[i];h*=1099511628211ULL;}return h;}
bool same(torch::Tensor a,torch::Tensor b){a=a.to(torch::kCPU).contiguous();b=b.to(torch::kCPU).contiguous();return a.sizes()==b.sizes()&&a.scalar_type()==b.scalar_type()&&(!a.numel()||std::memcmp(a.data_ptr(),b.data_ptr(),a.numel()*a.element_size())==0);}
torch::Tensor index_cpu(const std::vector<int64_t>& values){if(values.empty())return torch::zeros({0},torch::TensorOptions().dtype(torch::kInt64));return torch::from_blob(const_cast<int64_t*>(values.data()),{int64_t(values.size())},torch::TensorOptions().dtype(torch::kInt64)).clone();}
}
void reset_topology(){store.clear(stats);shadow_store.clear(shadow_stats);records.clear();}
void reset_shadow_topology(){shadow_store.clear(shadow_stats);}
exact_cache::Counters topology_stats(){return stats;}
std::vector<exact_cache::Record> topology_records(){return records;}
std::shared_ptr<const TopologyPayload> topology(const exact_cache::Key& key,bool shadow,std::string& path){
 exact_cache::validate_topology(key);auto& active_stats=shadow?shadow_stats:stats;auto& active_store=shadow?shadow_store:store;
 ++active_stats.calls;const auto actual=key.hash(),lookup=limits.collision?0:actual;bool enabled=shadow||variant=="schur";
 std::shared_ptr<const TopologyPayload> hit;if(enabled){++active_stats.lookups;hit=active_store.find(key,lookup);if(hit){++active_stats.hits;path="hit";}else{++active_stats.misses;path="miss";}}else path="control";
 if(!hit){
  ++active_stats.reference_calls;auto cpu=exact_cache::build_topology(key);uint64_t bytes=0;bool safe=exact_cache::topology_bytes(key,cpu,bytes);
  auto fresh=std::make_shared<TopologyPayload>();fresh->key=key;fresh->lookup_hash=lookup;fresh->cpu=std::move(cpu);
  fresh->ix_cuda=index_cpu(fresh->cpu.idx).to(torch::kCUDA).view({-1,3});
  fresh->jx_cuda=index_cpu(key.arrays[2]).view({-1,1}).to(torch::kCUDA);
  fresh->ii_cpu=index_cpu(fresh->cpu.ii_list);fresh->jj_cpu=index_cpu(fresh->cpu.jj_list);
  fresh->logical_bytes=bytes;
  if(enabled){if(!safe||limits.entries==0||bytes>limits.bytes){++active_stats.bypasses;path="bypass";}else{++active_stats.builds;active_store.insert(fresh,limits,active_stats);}}
  hit=fresh;
 }
 if(!shadow)records.push_back({"schur",path,exact_cache::digest(actual),exact_cache::digest(lookup),exact_cache::category(),exact_cache::role(),key.scalars[1]*key.scalars[2]-key.scalars[0]*key.scalars[2],key.scalars[2],exact_cache::native.iteration});
 return hit;
}
void schur_shadow(torch::Tensor E,torch::Tensor Q,torch::Tensor w,const std::shared_ptr<const TopologyPayload>& baseline,torch::Tensor S,torch::Tensor v,int P,int D){
 if(!wants_schur_check(P*D))return;
 ShadowCheck check;check.context=capture_context();check.dimension=P*D;check.M=D;check.iteration=exact_cache::native.iteration;check.pair_count=baseline->cpu.ii_list.size();check.key_digest=exact_cache::digest(baseline->key.hash());
 auto S_cpu=S.to(torch::kCPU).contiguous();auto v_cpu=v.to(torch::kCPU).contiguous();check.S_digest=exact_cache::digest(hash_bytes(S_cpu));check.v_digest=exact_cache::digest(hash_bytes(v_cpu));
 reset_shadow_topology();
 std::vector<torch::Tensor> baseline_csc=captured_schur_csc(P*D);
 auto run=[&](bool warm){auto begin=native_cost::now();std::string path;auto candidate=topology(baseline->key,true,path);
  torch::Tensor Ss=torch::zeros({candidate->ix_cuda.size(0),D,D},E.options());torch::Tensor vs=torch::zeros({candidate->jx_cuda.size(0),D},E.options());
  EEt6x6_kernel<<<candidate->ix_cuda.size(0), THREADS>>>(E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),Q.packed_accessor32<float,2,torch::RestrictPtrTraits>(),candidate->ix_cuda.packed_accessor32<long,2,torch::RestrictPtrTraits>(),Ss.packed_accessor32<float,3,torch::RestrictPtrTraits>());
  Ev6x1_kernel<<<candidate->jx_cuda.size(0), THREADS>>>(E.packed_accessor32<float,3,torch::RestrictPtrTraits>(),Q.packed_accessor32<float,2,torch::RestrictPtrTraits>(),w.packed_accessor32<float,2,torch::RestrictPtrTraits>(),candidate->jx_cuda.packed_accessor32<long,2,torch::RestrictPtrTraits>(),vs.packed_accessor32<float,2,torch::RestrictPtrTraits>());
  auto cpuS=Ss.to(torch::kCPU).contiguous();auto cpuv=vs.to(torch::kCPU).contiguous();
  bool cpu_equal=candidate->cpu.idx==baseline->cpu.idx&&candidate->cpu.ii_list==baseline->cpu.ii_list&&candidate->cpu.jj_list==baseline->cpu.jj_list;
  bool gpu_equal=same(candidate->ix_cuda,baseline->ix_cuda)&&same(candidate->jx_cuda,baseline->jx_cuda);
  auto csc=assembly_shadow_csc(cpuS.to(torch::kFloat64),candidate->ii_cpu,candidate->jj_cpu,P,D);
  bool csc_equal=same(csc[0],baseline_csc[0])&&same(csc[1],baseline_csc[1])&&same(csc[2],baseline_csc[2]);
  bool s_equal=same(cpuS,S_cpu),v_equal=same(cpuv,v_cpu);
  if(!warm){check.cpu_indices=cpu_equal;check.gpu_indices=gpu_equal;check.S_equal=s_equal;check.v_equal=v_equal;check.csc_equal=csc_equal;check.cold_path=path;check.cold_wall_s=native_cost::now()-begin;}
  else{check.cpu_indices&=cpu_equal;check.gpu_indices&=gpu_equal;check.S_equal&=s_equal;check.v_equal&=v_equal;check.csc_equal&=csc_equal;check.warm_path=path;check.warm_wall_s=native_cost::now()-begin;}
 };
 run(false);run(true);add_check(check);
 TORCH_CHECK(check.cpu_indices&&check.gpu_indices&&check.S_equal&&check.v_equal&&check.csc_equal,"inline Schur topology/numerical/CSC exactness failed");
}
}

// EXACT_CACHE_CUDA_HELPER_END
