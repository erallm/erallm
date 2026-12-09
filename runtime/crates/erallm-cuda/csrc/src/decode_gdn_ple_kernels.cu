// Stateful Single-Token GDN Recurrence & Layer-1 PLE Dilated Conv Decode Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
// clang-format on

namespace q4dec {
using namespace q4math;

// =============================================================================
// 1. GDN 4-tap depthwise conv1d + SiLU stateful single-token step
//    conv_state: [conv_dim, klen - 1] f32 (shifted in-place), conv_w: [conv_dim, klen] f32.
//    Grid: ((conv_dim + 255) / 256), Block: 256.
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_gdn_conv_silu_step(
    const float* __restrict__ qkv_in,  // [conv_dim]
    float* __restrict__ conv_state,    // [conv_dim, klen - 1]
    const float* __restrict__ conv_w,  // [conv_dim, klen]
    float* __restrict__ conv_out,      // [conv_dim]
    uint32_t conv_dim, uint32_t klen) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const uint32_t hist = klen - 1u;
  float* st = conv_state + static_cast<size_t>(c) * hist;
  const float* w = conv_w + static_cast<size_t>(c) * klen;
  float acc = 0.0f;
  for (uint32_t i = 0u; i < hist; ++i) {
    acc = fmaf(st[i], w[i], acc);
  }
  const float cur = qkv_in[c];
  acc = fmaf(cur, w[hist], acc);
  for (uint32_t i = 0u; i + 1u < hist; ++i) {
    st[i] = st[i + 1u];
  }
  if (hist > 0u) {
    st[hist - 1u] = cur;
  }
  conv_out[c] = silu_f32(acc);
}

// =============================================================================
// 2. GDN FP32 single-token recurrence step (1 coalesced read + 1 write of state, 0 stack frame!)
//    Grid: (nv, dv / 32), Block: 128 threads (4 warps split DK, 32 lanes cover 32 v-cols).
// =============================================================================
template <uint32_t DK>
__global__ __launch_bounds__(128, 4) void k_gdn_recur_step(
    const float* __restrict__ conv_out,  // [2*nk*DK + nv*dv]
    const float* __restrict__ a_in,      // [nv]
    const float* __restrict__ b_in,      // [nv]
    const float* __restrict__ a_log,     // [nv]
    const float* __restrict__ dt_bias,   // [nv]
    float* __restrict__ state,           // [nv, DK, dv] FP32 in-place
    float* __restrict__ y_raw_out,       // [nv, dv] FP32
    uint32_t nk, uint32_t nv, uint32_t dv) {
  constexpr uint32_t K_PER_WARP = DK >> 2u;  // 16 or 32
  const uint32_t hv = blockIdx.x;
  const uint32_t vb = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (hv >= nv) return;

  const uint32_t ratio = nv / nk;
  const uint32_t hk = hv / ratio;
  const uint32_t key_dim = nk * DK;
  const uint32_t v_col = vb * 32u + lane;

  __shared__ float s_q[DK];
  __shared__ float s_k[DK];
  __shared__ float s_red[4][32];
  __shared__ float s_g;
  __shared__ float s_beta;

  const float* q_src = conv_out + hk * DK;
  const float* k_src = conv_out + key_dim + hk * DK;

  if (warp_id == 0u) {
    float q2 = 0.0f;
    float k2 = 0.0f;
#pragma unroll
    for (uint32_t i = lane; i < DK; i += 32u) {
      const float qv = q_src[i];
      const float kv = k_src[i];
      q2 = fmaf(qv, qv, q2);
      k2 = fmaf(kv, kv, k2);
    }
    q2 = warp_sum(q2);
    k2 = warp_sum(k2);
    const float q_inv = rsqrtf(q2 + 1e-6f) * rsqrtf(static_cast<float>(DK));
    const float k_inv = rsqrtf(k2 + 1e-6f);
#pragma unroll
    for (uint32_t i = lane; i < DK; i += 32u) {
      s_q[i] = q_src[i] * q_inv;
      s_k[i] = k_src[i] * k_inv;
    }
  } else if (tid == 32u) {
    const float a_exp = expf(a_log[hv]);
    s_g = expf(-a_exp * softplus_f32(a_in[hv] + dt_bias[hv]));
    s_beta = sigmoid_f32(b_in[hv]);
  }
  __syncthreads();

  const float g = s_g;
  const float beta = s_beta;
  const float v_val = conv_out[2u * key_dim + hv * dv + v_col];

  const uint32_t k0 = warp_id * K_PER_WARP;
  float* st_hv =
      state + static_cast<size_t>(hv) * static_cast<size_t>(DK) * static_cast<size_t>(dv);

  float r_st[K_PER_WARP];
  float kv_part = 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
    const uint32_t kk = k0 + i;
    const float st_v = st_hv[static_cast<size_t>(kk) * dv + v_col] * g;
    r_st[i] = st_v;
    kv_part = fmaf(st_v, s_k[kk], kv_part);
  }
  s_red[warp_id][lane] = kv_part;
  __syncthreads();

  const float kv_mem = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
  const float delta = (v_val - kv_mem) * beta;

  float y_part = 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
    const uint32_t kk = k0 + i;
    const float st_new = fmaf(s_k[kk], delta, r_st[i]);
    st_hv[static_cast<size_t>(kk) * dv + v_col] = st_new;
    y_part = fmaf(st_new, s_q[kk], y_part);
  }
  __syncthreads();
  s_red[warp_id][lane] = y_part;
  __syncthreads();

  if (warp_id == 0u) {
    y_raw_out[hv * dv + v_col] = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
  }
}

cudaError_t launch_gdn_recur_step(const float* conv_out, const float* a_in, const float* b_in,
                                  const float* a_log, const float* dt_bias, float* state,
                                  float* y_raw_out, uint32_t nk, uint32_t nv, uint32_t dk,
                                  uint32_t dv, cudaStream_t stream) {
  if (nv == 0u || nk == 0u || (nv % nk) != 0u || dv == 0u || (dv & 31u) != 0u ||
      (dv >> 5u) > 65535u)
    return cudaErrorInvalidValue;
  const dim3 grd(nv, dv >> 5u, 1u);
  const dim3 blk(128u, 1u, 1u);
  if (dk == 64u) {
    k_gdn_recur_step<64u><<<grd, blk, 0, stream>>>(conv_out, a_in, b_in, a_log, dt_bias, state,
                                                   y_raw_out, nk, nv, dv);
  } else if (dk == 128u) {
    k_gdn_recur_step<128u><<<grd, blk, 0, stream>>>(conv_out, a_in, b_in, a_log, dt_bias, state,
                                                    y_raw_out, nk, nv, dv);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// =============================================================================
// 3. GDN RMSNorm-Gated (`y_raw [nv, dv]`, `z [nv, dv]`, `norm_w [dv]`, direct w, sigmoid, BF16 rounded output)
//    Grid: (nv), Block: 128.
// =============================================================================
__global__ __launch_bounds__(128, 4) void k_rms_gated_sigmoid(const float* __restrict__ y_raw,
                                                              const float* __restrict__ z_in,
                                                              const float* __restrict__ norm_w,
                                                              float* __restrict__ out, uint32_t nv,
                                                              uint32_t dv, float eps) {
  const uint32_t hv = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (hv >= nv) return;

  __shared__ float s_wsum[4];
  float sq = 0.0f;
  for (uint32_t i = tid; i < dv; i += blockDim.x) {
    const float v = y_raw[hv * dv + i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();

  float mean_sq = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) / static_cast<float>(dv);
  const float r = rsqrtf(mean_sq + eps);
  for (uint32_t i = tid; i < dv; i += blockDim.x) {
    const uint32_t idx = hv * dv + i;
    out[idx] = bf16_round_f32(y_raw[idx] * r * norm_w[i] * sigmoid_f32(z_in[idx]));
  }
}

// =============================================================================
// 4. Layer 1 PLE dilated depthwise conv1d + residual (`gated + silu(conv(normed))`)
//    Grid: ((H + 255) / 256), Block: 256.
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_ple_dilated_conv_step(
    const float* __restrict__ gated, const float* __restrict__ normed,
    float* __restrict__ ple_state, const float* __restrict__ conv_w, float* __restrict__ out,
    uint32_t H, uint32_t klen, uint32_t dil) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const uint32_t hist = (klen - 1u) * dil;
  float* st = ple_state + static_cast<size_t>(c) * hist;
  const float* w = conv_w + static_cast<size_t>(c) * klen;
  float acc = 0.0f;
  for (uint32_t j = 0u; j + 1u < klen; ++j) {
    acc = fmaf(st[j * dil], w[j], acc);
  }
  const float cur = normed[c];
  acc = fmaf(cur, w[klen - 1u], acc);
  for (uint32_t i = 0u; i + 1u < hist; ++i) {
    st[i] = st[i + 1u];
  }
  if (hist > 0u) {
    st[hist - 1u] = cur;
  }
  out[c] = gated[c] + silu_f32(acc);
}

// =============================================================================
// Pure-CUDA C++17 Launch Wrappers
// =============================================================================
cudaError_t launch_gdn_decode_step(const float* qkv_in, const float* z_in, const float* a_in,
                                   const float* b_in, float* conv_state, const float* conv_w,
                                   const float* a_log, const float* dt_bias, const float* norm_w,
                                   float* gdn_state, float* conv_out, float* y_raw, float* out_in,
                                   uint32_t conv_dim, uint32_t klen, uint32_t nk, uint32_t nv,
                                   uint32_t dk, uint32_t dv, float eps, cudaStream_t stream) {
  if (conv_dim == 0u || klen == 0u || (dk != 64u && dk != 128u) || dv == 0u || (dv & 31u) != 0u ||
      nk == 0u || (nv % nk) != 0u) {
    return cudaErrorInvalidValue;
  }
  k_gdn_conv_silu_step<<<dim3((conv_dim + 255u) / 256u), dim3(256u), 0, stream>>>(
      qkv_in, conv_state, conv_w, conv_out, conv_dim, klen);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  err = launch_gdn_recur_step(conv_out, a_in, b_in, a_log, dt_bias, gdn_state, y_raw, nk, nv, dk,
                              dv, stream);
  if (err != cudaSuccess) return err;

  k_rms_gated_sigmoid<<<dim3(nv), dim3(128u), 0, stream>>>(y_raw, z_in, norm_w, out_in, nv, dv,
                                                           eps);
  return cudaGetLastError();
}

// Fused GDN 4-tap depthwise conv1d+SiLU AND in_proj_a/b BF16 GEMV in ONE 96-CTA launch!
// Blocks [0 .. conv_blks-1]: conv_silu_step (256 threads);
// Blocks [conv_blks .. conv_blks + 2*nv - 1]: in_proj_a (first nv) & in_proj_b (next nv) BF16 GEMV.
// Eliminates 30 kernel launches per token across Qwen4-35B GDN layers!
__global__ __launch_bounds__(256, 4) void k_gdn_conv_silu_and_ab(
    const float* __restrict__ qkv_in,       // [conv_dim]
    float* __restrict__ conv_state,         // [conv_dim, klen - 1]
    const float* __restrict__ conv_w,       // [conv_dim, klen]
    float* __restrict__ conv_out,           // [conv_dim]
    const uint16_t* __restrict__ xa_bf16,   // [K = D]
    const uint16_t* __restrict__ w_a_bf16,  // [nv, K]
    const uint16_t* __restrict__ w_b_bf16,  // [nv, K]
    float* __restrict__ a_out,              // [nv]
    float* __restrict__ b_out,              // [nv]
    uint32_t conv_dim, uint32_t klen, uint32_t nv, uint32_t K, uint32_t conv_blks) {
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (bid < conv_blks) {
    const uint32_t c = bid * 256u + tid;
    if (c >= conv_dim) return;
    const uint32_t hist = klen - 1u;
    float* st = conv_state + static_cast<size_t>(c) * hist;
    const float* w = conv_w + static_cast<size_t>(c) * klen;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < hist; ++i) {
      acc = fmaf(st[i], w[i], acc);
    }
    const float cur = qkv_in[c];
    acc = fmaf(cur, w[hist], acc);
    for (uint32_t i = 0u; i + 1u < hist; ++i) {
      st[i] = st[i + 1u];
    }
    if (hist > 0u) st[hist - 1u] = cur;
    conv_out[c] = silu_f32(acc);
    return;
  }

  const uint32_t r = bid - conv_blks;
  if (r >= 2u * nv) return;
  const bool is_a = (r < nv);
  const uint32_t row = is_a ? r : (r - nv);
  const uint16_t* w_row = (is_a ? w_a_bf16 : w_b_bf16) + static_cast<size_t>(row) * K;
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  const uint4* xv = reinterpret_cast<const uint4*>(xa_bf16);
  const uint32_t k_vec8 = K >> 3u;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ float s_w[8];
  float acc = 0.0f;
  for (uint32_t vi = tid; vi < k_vec8; vi += 256u) {
    const uint4 w4 = __ldg(wv + vi);
    const uint4 x4 = __ldg(xv + vi);
    acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), bf16_to_f32(x4.x & 0xFFFFu), acc);
    acc = fmaf(bf16_to_f32(w4.x >> 16u), bf16_to_f32(x4.x >> 16u), acc);
    acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), bf16_to_f32(x4.y & 0xFFFFu), acc);
    acc = fmaf(bf16_to_f32(w4.y >> 16u), bf16_to_f32(x4.y >> 16u), acc);
    acc = fmaf(bf16_to_f32(w4.z & 0xFFFFu), bf16_to_f32(x4.z & 0xFFFFu), acc);
    acc = fmaf(bf16_to_f32(w4.z >> 16u), bf16_to_f32(x4.z >> 16u), acc);
    acc = fmaf(bf16_to_f32(w4.w & 0xFFFFu), bf16_to_f32(x4.w & 0xFFFFu), acc);
    acc = fmaf(bf16_to_f32(w4.w >> 16u), bf16_to_f32(x4.w >> 16u), acc);
  }
  acc = warp_sum(acc);
  if (lane == 0u) s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0u) {
    const float res =
        bf16_round_f32(s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7]);
    if (is_a)
      a_out[row] = res;
    else
      b_out[row] = res;
  }
}

cudaError_t launch_gdn_conv_ab_and_recur_step(const float* qkv_in, const uint16_t* xa_bf16,
                                              const uint16_t* w_a_bf16, const uint16_t* w_b_bf16,
                                              float* a_buf, float* b_buf, float* conv_state,
                                              const float* conv_w, const float* a_log,
                                              const float* dt_bias, float* gdn_state,
                                              float* conv_out, float* y_raw, uint32_t conv_dim,
                                              uint32_t klen, uint32_t D, uint32_t nk, uint32_t nv,
                                              uint32_t dk, uint32_t dv, cudaStream_t stream) {
  if (conv_dim == 0u || klen == 0u || (D & 7u) != 0u || (dk != 64u && dk != 128u) || dv == 0u ||
      (dv & 31u) != 0u || nk == 0u || (nv % nk) != 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t conv_blks = (conv_dim + 255u) / 256u;
  k_gdn_conv_silu_and_ab<<<dim3(conv_blks + 2u * nv), dim3(256u), 0, stream>>>(
      qkv_in, conv_state, conv_w, conv_out, xa_bf16, w_a_bf16, w_b_bf16, a_buf, b_buf, conv_dim,
      klen, nv, D, conv_blks);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  return launch_gdn_recur_step(conv_out, a_buf, b_buf, a_log, dt_bias, gdn_state, y_raw, nk, nv, dk,
                               dv, stream);
}

cudaError_t launch_ple_conv_step(const float* gated, const float* normed, float* ple_state,
                                 const float* conv_w, float* out, uint32_t H, uint32_t klen,
                                 uint32_t dil, cudaStream_t stream) {
  if (H == 0u || klen == 0u || dil == 0u) return cudaErrorInvalidValue;
  k_ple_dilated_conv_step<<<dim3((H + 255u) / 256u), dim3(256u), 0, stream>>>(
      gated, normed, ple_state, conv_w, out, H, klen, dil);
  return cudaGetLastError();
}

}  // namespace q4dec
