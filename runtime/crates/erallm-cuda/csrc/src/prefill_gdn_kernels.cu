// Pure-CUDA GDN Prefill Conv1d+SiLU, Norm/Gate Prep, & Stateful FP32 Recurrence Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "wave6d_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
// clang-format on

namespace q4pre {
using namespace q4math;

// =============================================================================
// 4. GDN Prefill: Conv1d+SiLU, In-Place Q/K Norm + G/Beta, FP32 Stateful Recurrence, RMS-Gated
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_gdn_conv1d_silu_prefill(
    const float* __restrict__ mixed_qkv, const float* __restrict__ conv_state,
    const float* __restrict__ conv_w, float* __restrict__ conv_out, uint32_t T, uint32_t conv_dim,
    uint32_t klen) {
  const size_t total = static_cast<size_t>(T) * conv_dim;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / conv_dim);
  const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(t) * conv_dim);
  const uint32_t hist = klen - 1u;
  const float* st = conv_state + static_cast<size_t>(c) * hist;
  const float* cw = conv_w + static_cast<size_t>(c) * klen;

  float acc = 0.0f;
  for (uint32_t j = 0u; j < klen; ++j) {
    const uint32_t p = t + j;
    const float x = (p < hist) ? st[p] : mixed_qkv[static_cast<size_t>(p - hist) * conv_dim + c];
    acc = fmaf(x, cw[j], acc);
  }
  conv_out[idx] = silu_f32(acc);
}

__global__ __launch_bounds__(128, 4) void k_gdn_norm_qk_inplace(float* __restrict__ conv_out,
                                                                uint32_t T, uint32_t nk,
                                                                uint32_t dk, uint32_t conv_dim) {
  const uint32_t bid = blockIdx.x;
  const uint32_t per_t = 2u * nk;
  if (bid >= T * per_t) return;
  const uint32_t t = bid / per_t;
  const uint32_t rem = bid - t * per_t;
  const bool is_k = (rem >= nk);
  const uint32_t hk = is_k ? (rem - nk) : rem;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  // 64-bit head offset (the plan bounds 2 * nk * dk <= 2^31 - 2, so this is a hardening, not a value change).
  float* vec = conv_out + static_cast<size_t>(t) * conv_dim +
               (is_k ? static_cast<size_t>(nk) * dk : 0u) + static_cast<size_t>(hk) * dk;
  __shared__ float s_w[4];
  float sq = 0.0f;
  for (uint32_t i = tid; i < dk; i += 128u) {
    const float v = vec[i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if (lane == 0u) s_w[warp_id] = sq;
  __syncthreads();

  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  const float inv =
      is_k ? rsqrtf(tot + 1e-6f) : (rsqrtf(tot + 1e-6f) * rsqrtf(static_cast<float>(dk)));
  for (uint32_t i = tid; i < dk; i += 128u) {
    vec[i] *= inv;
  }
}

__global__ __launch_bounds__(256, 4) void k_gdn_gate_beta_prefill(
    const uint16_t* __restrict__ a_bf16, const uint16_t* __restrict__ b_bf16,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ g_out,
    float* __restrict__ beta_out, uint32_t T, uint32_t nv) {
  const uint32_t idx =
      blockIdx.x * 256u + threadIdx.x;  // < ceil(T * nv / 256) * 256 <= 2^32 - 1 (plan)
  if (idx >= T * nv) return;            // T * nv <= 2^32 - 256 (plan): no wrap
  const uint32_t hv = idx % nv;
  const float a = bf16_to_f32(a_bf16[idx]);
  const float b = bf16_to_f32(b_bf16[idx]);
  const float a_exp = expf(a_log[hv]);
  g_out[idx] = expf(-a_exp * softplus_f32(a + dt_bias[hv]));
  beta_out[idx] = sigmoid_f32(b);
}

// Pure-CUDA exact replacement for Triton `_gdn_stateful_kernel` (FP32 state 100% register-resident, 0 spills!).
// Grid: (HV, (DV + 15) / 16), Block: 128 (8 k-groups x 16 v-lanes).
template <uint32_t DK>
__global__ __launch_bounds__(128, 4) void k_gdn_prefill_stateful_fp32(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G, const float* __restrict__ B,
    float* __restrict__ state,  // [HV, DK, DV] FP32 in-place
    float* __restrict__ Y,      // [T, HV, DV] FP32
    uint32_t T, uint32_t HK, uint32_t HV, uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
    uint32_t v_stride_t) {
  constexpr uint32_t K_PER_GRP = DK >> 3u;  // 8 for DK=64, 16 for DK=128
  const uint32_t hv = blockIdx.x;
  const uint32_t vb = blockIdx.y;
  if (hv >= HV) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t v_local = tid & 15u;
  const uint32_t k_grp = tid >> 4u;  // 0..7
  const uint32_t v_col = vb * 16u + v_local;
  const uint32_t k0 = k_grp * K_PER_GRP;

  const uint32_t ratio = HV / HK;
  const uint32_t hk = hv / ratio;

  __shared__ float s_q[DK];
  __shared__ float s_k[DK];
  __shared__ float s_red1[4][16];
  __shared__ float s_red2[4][16];

  float* st_hv =
      state + static_cast<size_t>(hv) * static_cast<size_t>(DK) * static_cast<size_t>(DV);
  float r_st[K_PER_GRP];
  if (v_col < DV) {
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
      r_st[i] = st_hv[static_cast<size_t>(k0 + i) * DV + v_col];
    }
  } else {
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
      r_st[i] = 0.0f;
    }
  }

  for (uint32_t ti = 0u; ti < T; ++ti) {
    if (tid < DK) {
      s_q[tid] = Q[w6d::gdn_head_elem_offset(ti, q_stride_t, hk, DK, tid)];
      s_k[tid] = K[w6d::gdn_head_elem_offset(ti, k_stride_t, hk, DK, tid)];
    }
    __syncthreads();

    const float gt = G[static_cast<size_t>(ti) * HV + hv];
    const float bt = B[static_cast<size_t>(ti) * HV + hv];
    const float vt =
        (v_col < DV) ? V[w6d::gdn_head_elem_offset(ti, v_stride_t, hv, DV, v_col)] : 0.0f;

    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
      r_st[i] *= gt;
      kv_part = fmaf(r_st[i], s_k[k0 + i], kv_part);
    }
    kv_part += __shfl_xor_sync(0xFFFFFFFFu, kv_part, 16);
    if ((tid & 16u) == 0u) s_red1[warp_id][v_local] = kv_part;
    __syncthreads();

    const float kv_mem =
        s_red1[0][v_local] + s_red1[1][v_local] + s_red1[2][v_local] + s_red1[3][v_local];
    const float delta = (vt - kv_mem) * bt;

    float y_part = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
      r_st[i] = fmaf(s_k[k0 + i], delta, r_st[i]);
      y_part = fmaf(r_st[i], s_q[k0 + i], y_part);
    }
    y_part += __shfl_xor_sync(0xFFFFFFFFu, y_part, 16);
    if ((tid & 16u) == 0u) s_red2[warp_id][v_local] = y_part;
    __syncthreads();

    if (k_grp == 0u && v_col < DV) {
      Y[(static_cast<size_t>(ti) * HV + hv) * DV + v_col] =
          s_red2[0][v_local] + s_red2[1][v_local] + s_red2[2][v_local] + s_red2[3][v_local];
    }
  }

  if (v_col < DV) {
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
      st_hv[static_cast<size_t>(k0 + i) * DV + v_col] = r_st[i];
    }
  }
}

__global__ __launch_bounds__(128, 4) void k_rms_gated_sigmoid_2d(const float* __restrict__ y_raw,
                                                                 const float* __restrict__ z_in,
                                                                 const float* __restrict__ norm_w,
                                                                 float* __restrict__ out,
                                                                 uint32_t T, uint32_t nv,
                                                                 uint32_t dv, float eps) {
  const uint32_t row = blockIdx.x;
  if (row >= T * nv) return;
  const uint32_t tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row) * dv;

  __shared__ float s_wsum[4];
  float sq = 0.0f;
  for (uint32_t i = tid; i < dv; i += 128u) {
    const float v = y_raw[base + i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();

  const float r =
      rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) / static_cast<float>(dv) + eps);
  for (uint32_t i = tid; i < dv; i += 128u) {
    const size_t idx = base + i;
    out[idx] = bf16_round_f32(y_raw[idx] * r * norm_w[i] * sigmoid_f32(z_in[idx]));
  }
}

// =============================================================================
// Pure-CUDA C++17 Launch Wrappers
// =============================================================================
// Wave 6D: one validated entry (`w6d::gdn_conv_prep_plan`, before any launch) for conv1d + SiLU + Q / K norm,
// conv-state update and gate / beta. klen == 4 with dk <= 128 and T <= 65535 * kConvTT runs the fused conv + norm
// kernel (one mixed_qkv read, one conv_out write); every other valid shape (other klen, dk > 128, or more token
// tiles than grid y allows) runs the conv kernel then the in-place norm kernel. Both give the same
// conv_out bits; the shape selects the kernel, an invalid argument returns cudaErrorInvalidValue. The conv-state
// update reads mixed_qkv only and runs after the conv has read the pre-chunk history.
cudaError_t launch_gdn_conv_prep(const float* mixed_qkv, float* conv_state, const float* conv_w,
                                 float* conv_out, const uint16_t* a_bf16, const uint16_t* b_bf16,
                                 const float* a_log, const float* dt_bias, float* g_out,
                                 float* beta_out, uint32_t T, uint32_t conv_dim, uint32_t klen,
                                 uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv,
                                 cudaStream_t stream) {
  const w6d::ConvPlan p =
      w6d::gdn_conv_prep_plan(mixed_qkv, conv_state, conv_w, conv_out, a_bf16, b_bf16, a_log,
                              dt_bias, g_out, beta_out, T, conv_dim, klen, nk, nv, dk, dv);
  cudaError_t err = cudaErrorInvalidValue;
  if (p.verdict == w6d::ConvVerdict::fused) {
    err = w6d::launch_gdn_conv_norm_prefill(mixed_qkv, conv_state, conv_w, conv_out, T, conv_dim,
                                            nk, dk, stream);
  } else if (p.verdict == w6d::ConvVerdict::generic) {
    const uint64_t total = static_cast<uint64_t>(T) * conv_dim;  // <= 2^32 - 256 (plan)
    k_gdn_conv1d_silu_prefill<<<dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256u), 0,
                                stream>>>(mixed_qkv, conv_state, conv_w, conv_out, T, conv_dim,
                                          klen);
    err = cudaGetLastError();
    if (err == cudaSuccess) {
      k_gdn_norm_qk_inplace<<<dim3(T * 2u * nk), dim3(128u), 0, stream>>>(conv_out, T, nk, dk,
                                                                          conv_dim);
      err = cudaGetLastError();
    }
  }
  if (err != cudaSuccess) return err;
  if (klen > 1u) {
    err = launch_update_conv_state_from_2d(conv_state, mixed_qkv, T, conv_dim, klen - 1u, stream);
    if (err != cudaSuccess) return err;
  }
  const uint32_t tot_v = T * nv;  // <= 2^32 - 256 (plan)
  k_gdn_gate_beta_prefill<<<dim3((tot_v + 255u) / 256u), dim3(256u), 0, stream>>>(
      a_bf16, b_bf16, a_log, dt_bias, g_out, beta_out, T, nv);
  return cudaGetLastError();
}

cudaError_t launch_gdn_prefill_stateful_fp32(const float* Q, const float* K, const float* V,
                                             const float* G, const float* B, float* state, float* Y,
                                             uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                             uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                             uint32_t v_stride_t, cudaStream_t stream) {
  // Wave 6D: every argument is validated first (`w6d::gdn_prefill_plan`); aligned Q / K run the bit-identical
  // warp-only cp.async kernel, misaligned ones the scalar kernel above (same op order, same bits).
  const w6d::GdnPlan p = w6d::gdn_prefill_plan(Q, K, V, G, B, state, Y, T, HK, HV, DK, DV,
                                               q_stride_t, k_stride_t, v_stride_t);
  if (p.verdict == w6d::GdnVerdict::launch) {
    return w6d::launch_gdn_prefill_stateful_warp(Q, K, V, G, B, state, Y, T, HK, HV, DK, DV,
                                                 q_stride_t, k_stride_t, v_stride_t, stream);
  }
  if (p.verdict != w6d::GdnVerdict::misaligned) return cudaErrorInvalidValue;
  const dim3 grd(p.gx, p.gy, 1u);
  if (DK == 64u) {
    k_gdn_prefill_stateful_fp32<64u><<<grd, dim3(128u), 0, stream>>>(
        Q, K, V, G, B, state, Y, T, HK, HV, DV, q_stride_t, k_stride_t, v_stride_t);
  } else {
    k_gdn_prefill_stateful_fp32<128u><<<grd, dim3(128u), 0, stream>>>(
        Q, K, V, G, B, state, Y, T, HK, HV, DV, q_stride_t, k_stride_t, v_stride_t);
  }
  return cudaGetLastError();
}

cudaError_t launch_rms_gated_sigmoid_2d(const float* y_raw, const float* z_in, const float* norm_w,
                                        float* out, uint32_t T, uint32_t nv, uint32_t dv, float eps,
                                        cudaStream_t stream) {
  if (T == 0u || nv == 0u || dv == 0u) return cudaErrorInvalidValue;
  const uint64_t blks64 = static_cast<uint64_t>(T) * nv;
  if (blks64 > 0xFFFFFFFFull) return cudaErrorInvalidValue;
  k_rms_gated_sigmoid_2d<<<dim3(static_cast<uint32_t>(blks64)), dim3(128u), 0, stream>>>(
      y_raw, z_in, norm_w, out, T, nv, dv, eps);
  return cudaGetLastError();
}

}  // namespace q4pre
