// Shared `__device__ __forceinline__` BF16, warp reduction, activation, and RoPE helpers
// for Qwen4-35B-A3B decode and prefill CUDA kernels (0 spills, single-TU inlining).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4math {

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  const uint32_t bits = static_cast<uint32_t>(u) << 16u;
  return __int_as_float(static_cast<int>(bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
  const __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u = 0u;
  memcpy(&u, &b, sizeof(uint16_t));
  return u;
}

__device__ __forceinline__ float bf16_round_f32(float f) {
  return bf16_to_f32(f32_to_bf16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void apply_norm_rope_head(const float* __restrict__ src,
                                                     const float* __restrict__ norm_w,
                                                     const float* __restrict__ cos_row,
                                                     const float* __restrict__ sin_row,
                                                     float* __restrict__ dst_f32,
                                                     uint16_t* __restrict__ dst_bf16, uint32_t hd,
                                                     uint32_t rot_dim, float eps) {
  const uint32_t tid = threadIdx.x;
  __shared__ float s_wsum[4];
  __shared__ float s_buf[256];
  float sq = 0.0f;
  for (uint32_t i = tid; i < hd; i += blockDim.x) {
    const float v = src[i];
    s_buf[i] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();
  const float r =
      rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) / static_cast<float>(hd) + eps);
  for (uint32_t i = tid; i < hd; i += blockDim.x) {
    s_buf[i] = s_buf[i] * r * norm_w[i];
  }
  __syncthreads();
  const uint32_t half = rot_dim >> 1u;
  for (uint32_t i = tid; i < hd; i += blockDim.x) {
    float out_v;
    if (i < half) {
      out_v = s_buf[i] * cos_row[i] - s_buf[i + half] * sin_row[i];
    } else if (i < rot_dim) {
      const uint32_t j = i - half;
      out_v = s_buf[i] * cos_row[j] + s_buf[j] * sin_row[j];
    } else {
      out_v = s_buf[i];
    }
    if (dst_f32 != nullptr) dst_f32[i] = out_v;
    if (dst_bf16 != nullptr) dst_bf16[i] = f32_to_bf16_rn(out_v);
  }
}

}  // namespace q4math
