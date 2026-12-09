// Pure-CUDA Argmax, Elementwise, PLE Prefill/Decode, & MoE Prefill Utility Kernels (sm_89, 0 spills).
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
// 1. Deterministic 2-Stage GPU Argmax (CUDA Graph Capturable, 8-Byte D2H Output)
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_argmax_stage1_f32(const float* __restrict__ logits,
                                                              float* __restrict__ tmp_vals,
                                                              uint32_t* __restrict__ tmp_idxs,
                                                              uint32_t n) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t stride = gridDim.x * 256u;

  float best_v = -INFINITY;
  uint32_t best_i = 0xFFFFFFFFu;
  for (uint32_t i = blockIdx.x * 256u + tid; i < n; i += stride) {
    const float v = logits[i];
    if (isfinite(v) && (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i))) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (oi != 0xFFFFFFFFu &&
        (best_i == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  if (lane == 0u) {
    s_v[warp_id] = best_v;
    s_i[warp_id] = best_i;
  }
  __syncthreads();

  if (tid == 0u) {
    float gv = s_v[0];
    uint32_t gi = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      const float ov = s_v[w];
      const uint32_t oi = s_i[w];
      if (oi != 0xFFFFFFFFu && (gi == 0xFFFFFFFFu || ov > gv || (ov == gv && oi < gi))) {
        gv = ov;
        gi = oi;
      }
    }
    tmp_vals[blockIdx.x] = gv;
    tmp_idxs[blockIdx.x] = gi;
  }
}

__global__ __launch_bounds__(256, 1) void k_argmax_stage2_f32(const float* __restrict__ tmp_vals,
                                                              const uint32_t* __restrict__ tmp_idxs,
                                                              int64_t* __restrict__ out_idx,
                                                              uint32_t n_blocks) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  float best_v = (tid < n_blocks) ? tmp_vals[tid] : -INFINITY;
  uint32_t best_i = (tid < n_blocks && isfinite(best_v)) ? tmp_idxs[tid] : 0xFFFFFFFFu;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (oi != 0xFFFFFFFFu &&
        (best_i == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  if (lane == 0u) {
    s_v[warp_id] = best_v;
    s_i[warp_id] = best_i;
  }
  __syncthreads();

  if (tid == 0u) {
    float gv = s_v[0];
    uint32_t gi = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      const float ov = s_v[w];
      const uint32_t oi = s_i[w];
      if (oi != 0xFFFFFFFFu && (gi == 0xFFFFFFFFu || ov > gv || (ov == gv && oi < gi))) {
        gv = ov;
        gi = oi;
      }
    }
    out_idx[0] = (gi == 0xFFFFFFFFu) ? 0LL : static_cast<int64_t>(gi);
  }
}

// =============================================================================
// 2. Small Elementwise Helpers
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_repeat_hc_bf16(const uint16_t* __restrict__ emb_bf16,
                                                           uint16_t* __restrict__ h_bf16,
                                                           uint32_t T, uint32_t D, uint32_t hc) {
  const uint32_t H = hc * D;
  const size_t total = static_cast<size_t>(T) * H;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / H);
  const uint32_t rem = static_cast<uint32_t>(idx - static_cast<size_t>(t) * H);
  const uint32_t d = rem % D;
  h_bf16[idx] = emb_bf16[static_cast<size_t>(t) * D + d];
}

__global__ __launch_bounds__(256, 4) void k_scale_bf16(const uint16_t* __restrict__ in_bf16,
                                                       uint16_t* __restrict__ out_bf16, uint32_t n,
                                                       float scale) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  out_bf16[idx] = f32_to_bf16_rn(bf16_to_f32(in_bf16[idx]) * scale);
}

__global__ __launch_bounds__(256, 4) void k_bf16_to_f32(const uint16_t* __restrict__ in_bf16,
                                                        float* __restrict__ out_f32, uint32_t n) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  out_f32[idx] = bf16_to_f32(in_bf16[idx]);
}

__global__ __launch_bounds__(256, 4) void k_add_inplace_f32(float* __restrict__ dst,
                                                            const float* __restrict__ src,
                                                            uint32_t n) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  dst[idx] += src[idx];
}

__global__ __launch_bounds__(256, 4) void k_div_silu_bf16_inplace(uint16_t* __restrict__ x_bf16,
                                                                  uint32_t n, float hc_f) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  const float v = bf16_round_f32(bf16_to_f32(x_bf16[idx]) / hc_f);
  x_bf16[idx] = f32_to_bf16_rn(silu_f32(v));
}

__global__ __launch_bounds__(256, 4) void k_div_2sigmoid_bf16_inplace(uint16_t* __restrict__ x_bf16,
                                                                      uint32_t n, float hc_f) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  const float v = bf16_round_f32(bf16_to_f32(x_bf16[idx]) / hc_f);
  x_bf16[idx] = f32_to_bf16_rn(2.0f * sigmoid_f32(v));
}

// =============================================================================
// 3. Layer-1 PLE Fused Gate + RMSNorm (Decode & Prefill) + Dilated Conv1d Prefill
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_ple_gate_norm_decode(
    const float* __restrict__ h_f32, const float* __restrict__ keys_raw_f32,
    const float* __restrict__ vals_f32, const float* __restrict__ norm_key,
    const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
    float* __restrict__ gated_out, float* __restrict__ normed_out, uint32_t D, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t base = s * D;

  __shared__ float s_wk[8];
  __shared__ float s_wq[8];

  float sq_k = 0.0f;
  float sq_q = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kv = keys_raw_f32[base + i];
    const float qv = h_f32[base + i];
    sq_k = fmaf(kv, kv, sq_k);
    sq_q = fmaf(qv, qv, sq_q);
  }
  sq_k = warp_sum(sq_k);
  sq_q = warp_sum(sq_q);
  if (lane == 0u) {
    s_wk[warp_id] = sq_k;
    s_wq[warp_id] = sq_q;
  }
  __syncthreads();

  const float tot_k = s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + s_wk[4] + s_wk[5] + s_wk[6] + s_wk[7];
  const float tot_q = s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + s_wq[4] + s_wq[5] + s_wq[6] + s_wq[7];
  const float rk = rsqrtf(tot_k / static_cast<float>(D) + eps);
  const float rq = rsqrtf(tot_q / static_cast<float>(D) + eps);

  float dot = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kn = keys_raw_f32[base + i] * rk * norm_key[base + i];
    const float qn = h_f32[base + i] * rq * norm_query[base + i];
    dot = fmaf(kn, qn, dot);
  }
  dot = warp_sum(dot);
  if (lane == 0u) s_wk[warp_id] = dot;
  __syncthreads();

  const float g_raw =
      (s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + s_wk[4] + s_wk[5] + s_wk[6] + s_wk[7]) *
      rsqrtf(static_cast<float>(D));
  const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
  const float sig = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g_raw), 1e-6f)));

  float sq_g = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float gv = sig * vals_f32[i];
    gated_out[base + i] = gv;
    sq_g = fmaf(gv, gv, sq_g);
  }
  sq_g = warp_sum(sq_g);
  if (lane == 0u) s_wq[warp_id] = sq_g;
  __syncthreads();

  const float tot_g = s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + s_wq[4] + s_wq[5] + s_wq[6] + s_wq[7];
  const float rg = rsqrtf(tot_g / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_out[base + i] = gated_out[base + i] * rg * norm_conv[base + i];
  }
}

__global__ __launch_bounds__(256, 4) void k_ple_gate_norm_prefill(
    const uint16_t* __restrict__ h_bf16, const uint16_t* __restrict__ keys_raw_bf16,
    const uint16_t* __restrict__ vals_bf16, const float* __restrict__ norm_key,
    const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
    float* __restrict__ gated_out, float* __restrict__ normed_out, uint32_t T, uint32_t D,
    uint32_t hc, float eps) {
  const uint32_t g = blockIdx.x;
  if (g >= T * hc) return;
  const uint32_t t = g / hc;
  const uint32_t s = g - t * hc;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const size_t val_base = static_cast<size_t>(t) * D;
  const uint32_t w_base = s * D;

  __shared__ float s_wk[8];
  __shared__ float s_wq[8];

  float sq_k = 0.0f;
  float sq_q = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kv = bf16_to_f32(keys_raw_bf16[row_base + i]);
    const float qv = bf16_to_f32(h_bf16[row_base + i]);
    sq_k = fmaf(kv, kv, sq_k);
    sq_q = fmaf(qv, qv, sq_q);
  }
  sq_k = warp_sum(sq_k);
  sq_q = warp_sum(sq_q);
  if (lane == 0u) {
    s_wk[warp_id] = sq_k;
    s_wq[warp_id] = sq_q;
  }
  __syncthreads();

  const float tot_k = s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + s_wk[4] + s_wk[5] + s_wk[6] + s_wk[7];
  const float tot_q = s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + s_wq[4] + s_wq[5] + s_wq[6] + s_wq[7];
  const float rk = rsqrtf(tot_k / static_cast<float>(D) + eps);
  const float rq = rsqrtf(tot_q / static_cast<float>(D) + eps);

  float dot = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kn = bf16_to_f32(keys_raw_bf16[row_base + i]) * rk * norm_key[w_base + i];
    const float qn = bf16_to_f32(h_bf16[row_base + i]) * rq * norm_query[w_base + i];
    dot = fmaf(kn, qn, dot);
  }
  dot = warp_sum(dot);
  if (lane == 0u) s_wk[warp_id] = dot;
  __syncthreads();

  const float g_raw =
      (s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + s_wk[4] + s_wk[5] + s_wk[6] + s_wk[7]) *
      rsqrtf(static_cast<float>(D));
  const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
  const float sig = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g_raw), 1e-6f)));

  float sq_g = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float gv = sig * bf16_to_f32(vals_bf16[val_base + i]);
    gated_out[row_base + i] = gv;
    sq_g = fmaf(gv, gv, sq_g);
  }
  sq_g = warp_sum(sq_g);
  if (lane == 0u) s_wq[warp_id] = sq_g;
  __syncthreads();

  const float tot_g = s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + s_wq[4] + s_wq[5] + s_wq[6] + s_wq[7];
  const float rg = rsqrtf(tot_g / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_out[row_base + i] = gated_out[row_base + i] * rg * norm_conv[w_base + i];
  }
}

__global__ __launch_bounds__(256, 4) void k_ple_dilated_conv_prefill(
    uint16_t* __restrict__ h_bf16, const float* __restrict__ gated,
    const float* __restrict__ normed, const float* __restrict__ ple_state,
    const float* __restrict__ conv_w, uint32_t T, uint32_t H, uint32_t klen, uint32_t dil) {
  const size_t total = static_cast<size_t>(T) * H;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / H);
  const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(t) * H);
  const uint32_t hist = (klen - 1u) * dil;
  const float* st = ple_state + static_cast<size_t>(c) * hist;
  const float* cw = conv_w + static_cast<size_t>(c) * klen;

  float acc = 0.0f;
  for (uint32_t j = 0u; j < klen; ++j) {
    const uint32_t p = t + j * dil;
    const float x = (p < hist) ? st[p] : normed[static_cast<size_t>(p - hist) * H + c];
    acc = fmaf(x, cw[j], acc);
  }
  h_bf16[idx] = f32_to_bf16_rn(bf16_to_f32(h_bf16[idx]) + gated[idx] + silu_f32(acc));
}

__global__ __launch_bounds__(256, 4) void k_update_conv_state_from_2d(
    float* __restrict__ state,      // [C, hist]
    const float* __restrict__ seq,  // [T, C]
    uint32_t T, uint32_t C, uint32_t hist) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= C || hist == 0u) return;
  float* st = state + static_cast<size_t>(c) * hist;
  for (uint32_t i = 0u; i < hist; ++i) {
    const uint32_t src = T + i;
    st[i] = (src < hist) ? st[src] : seq[static_cast<size_t>(src - hist) * C + c];
  }
}

// =============================================================================
// 6. MoE Prefill Router Top-K + Shared SwiGLU + Combine
// =============================================================================
__global__ __launch_bounds__(256, 2) void k_moe_prefill_router_topk(
    const uint16_t* __restrict__ r_logits_bf16, const uint16_t* __restrict__ sh_logits_bf16,
    int32_t* __restrict__ r_idx_out, float* __restrict__ r_sc_out, float* __restrict__ sh_g_out,
    uint32_t T, uint32_t ne, uint32_t topk, bool norm_topk_prob) {
  const uint32_t t = blockIdx.x;
  if (t >= T) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ float s_w[8];
  __shared__ uint32_t s_wi[8];
  __shared__ float s_gmx;
  __shared__ float s_inv_tot;
  __shared__ uint32_t s_win_idx;
  __shared__ float s_wsum;

  const float logit =
      (tid < ne) ? bf16_to_f32(r_logits_bf16[static_cast<size_t>(t) * ne + tid]) : -1e38f;
  float mx = warp_max(logit);
  if (lane == 0u) s_w[warp_id] = mx;
  __syncthreads();
  if (tid == 0u) {
    float gmx = s_w[0];
    for (uint32_t i = 1u; i < 8u; ++i) gmx = fmaxf(gmx, s_w[i]);
    s_gmx = gmx;
  }
  __syncthreads();

  const float ex = (tid < ne) ? expf(logit - s_gmx) : 0.0f;
  float sm = warp_sum(ex);
  if (lane == 0u) s_w[warp_id] = sm;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) tot += s_w[i];
    s_inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    s_wsum = 0.0f;
  }
  __syncthreads();

  float p_val = (tid < ne) ? (ex * s_inv_tot) : -1.0f;
  int32_t* dst_idx = r_idx_out + static_cast<size_t>(t) * topk;
  float* dst_sc = r_sc_out + static_cast<size_t>(t) * topk;

  for (uint32_t k = 0u; k < topk; ++k) {
    float bv = p_val;
    uint32_t bi = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      s_w[warp_id] = bv;
      s_wi[warp_id] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
      float gv = s_w[0];
      uint32_t gi = s_wi[0];
      for (uint32_t w = 1u; w < 8u; ++w) {
        if (s_w[w] > gv || (s_w[w] == gv && s_wi[w] < gi)) {
          gv = s_w[w];
          gi = s_wi[w];
        }
      }
      s_win_idx = gi;
      dst_idx[k] = static_cast<int32_t>(gi);
      dst_sc[k] = gv;
      s_wsum += gv;
    }
    __syncthreads();
    if (tid == s_win_idx) p_val = -1.0f;
  }

  if (tid == 0u) {
    const float inv_w = (norm_topk_prob && s_wsum > 0.0f) ? (1.0f / s_wsum) : 1.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
      dst_sc[k] = bf16_round_f32(dst_sc[k] * inv_w);
    }
    sh_g_out[t] = sigmoid_f32(bf16_to_f32(sh_logits_bf16[t]));
  }
}

__global__ __launch_bounds__(256, 4) void k_swiglu_bf16_round_f32(const float* __restrict__ gate,
                                                                  const float* __restrict__ up,
                                                                  float* __restrict__ out,
                                                                  uint32_t n) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n) return;
  out[idx] = bf16_round_f32(silu_f32(gate[idx]) * up[idx]);
}

__global__ __launch_bounds__(256, 4) void k_moe_prefill_sum_shared(
    const float* __restrict__ y_moe_slots, const float* __restrict__ sh_g,
    const float* __restrict__ sd, float* __restrict__ bm_out, uint32_t T, uint32_t topk,
    uint32_t D) {
  const size_t total = static_cast<size_t>(T) * D;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / D);
  const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(t) * D);
  float s = 0.0f;
  for (uint32_t k = 0u; k < topk; ++k) {
    s += y_moe_slots[(static_cast<size_t>(t) * topk + k) * D + d];
  }
  bm_out[idx] = fmaf(sh_g[t], sd[idx], s);
}

// =============================================================================
// Pure-CUDA C++17 Launch Wrappers
// =============================================================================
cudaError_t launch_argmax_f32(const float* logits, float* tmp_vals_256, uint32_t* tmp_idxs_256,
                              int64_t* out_idx, uint32_t n, cudaStream_t stream) {
  if (n == 0u) return cudaErrorInvalidValue;
  const uint32_t n_blk = 256u;
  k_argmax_stage1_f32<<<dim3(n_blk), dim3(256u), 0, stream>>>(logits, tmp_vals_256, tmp_idxs_256,
                                                              n);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_argmax_stage2_f32<<<dim3(1u), dim3(256u), 0, stream>>>(tmp_vals_256, tmp_idxs_256, out_idx,
                                                           n_blk);
  return cudaGetLastError();
}

cudaError_t launch_repeat_hc_bf16(const uint16_t* emb_bf16, uint16_t* h_bf16, uint32_t T,
                                  uint32_t D, uint32_t hc, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(T) * hc * D;
  if (total == 0u) return cudaErrorInvalidValue;
  k_repeat_hc_bf16<<<dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256u), 0, stream>>>(
      emb_bf16, h_bf16, T, D, hc);
  return cudaGetLastError();
}

cudaError_t launch_scale_bf16(const uint16_t* in_bf16, uint16_t* out_bf16, uint32_t n, float scale,
                              cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_scale_bf16<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(in_bf16, out_bf16, n, scale);
  return cudaGetLastError();
}

cudaError_t launch_bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t n,
                               cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_bf16_to_f32<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(in_bf16, out_f32, n);
  return cudaGetLastError();
}

__global__ __launch_bounds__(256, 4) void k_f32_to_bf16(const float* __restrict__ in_f32,
                                                        uint16_t* __restrict__ out_bf16,
                                                        uint32_t n) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i < n) out_bf16[i] = f32_to_bf16_rn(in_f32[i]);
}

cudaError_t launch_f32_to_bf16(const float* in_f32, uint16_t* out_bf16, uint32_t n,
                               cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_f32_to_bf16<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(in_f32, out_bf16, n);
  return cudaGetLastError();
}

cudaError_t launch_add_inplace_f32(float* dst, const float* src, uint32_t n, cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_add_inplace_f32<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(dst, src, n);
  return cudaGetLastError();
}

cudaError_t launch_div_silu_bf16_inplace(uint16_t* x_bf16, uint32_t n, float hc_f,
                                         cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_div_silu_bf16_inplace<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(x_bf16, n, hc_f);
  return cudaGetLastError();
}

cudaError_t launch_div_2sigmoid_bf16_inplace(uint16_t* x_bf16, uint32_t n, float hc_f,
                                             cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_div_2sigmoid_bf16_inplace<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(x_bf16, n, hc_f);
  return cudaGetLastError();
}

cudaError_t launch_ple_gate_norm_decode(const float* h_f32, const float* keys_raw_f32,
                                        const float* vals_f32, const float* norm_key,
                                        const float* norm_query, const float* norm_conv,
                                        float* gated_out, float* normed_out, uint32_t D,
                                        uint32_t hc, float eps, cudaStream_t stream) {
  if (D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_ple_gate_norm_decode<<<dim3(hc), dim3(256u), 0, stream>>>(h_f32, keys_raw_f32, vals_f32,
                                                              norm_key, norm_query, norm_conv,
                                                              gated_out, normed_out, D, eps);
  return cudaGetLastError();
}

cudaError_t launch_ple_gate_norm_prefill(const uint16_t* h_bf16, const uint16_t* keys_raw_bf16,
                                         const uint16_t* vals_bf16, const float* norm_key,
                                         const float* norm_query, const float* norm_conv,
                                         float* gated_out, float* normed_out, uint32_t T,
                                         uint32_t D, uint32_t hc, float eps, cudaStream_t stream) {
  if (T == 0u || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_ple_gate_norm_prefill<<<dim3(T * hc), dim3(256u), 0, stream>>>(
      h_bf16, keys_raw_bf16, vals_bf16, norm_key, norm_query, norm_conv, gated_out, normed_out, T,
      D, hc, eps);
  return cudaGetLastError();
}

cudaError_t launch_ple_dilated_conv_prefill(uint16_t* h_bf16, const float* gated,
                                            const float* normed, float* ple_state,
                                            const float* conv_w, uint32_t T, uint32_t H,
                                            uint32_t klen, uint32_t dil, cudaStream_t stream) {
  if (T == 0u || H == 0u || klen == 0u || dil == 0u) return cudaErrorInvalidValue;
  const size_t total = static_cast<size_t>(T) * H;
  k_ple_dilated_conv_prefill<<<dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256u), 0,
                               stream>>>(h_bf16, gated, normed, ple_state, conv_w, T, H, klen, dil);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  const uint32_t hist = (klen - 1u) * dil;
  if (hist > 0u) {
    k_update_conv_state_from_2d<<<dim3((H + 255u) / 256u), dim3(256u), 0, stream>>>(
        ple_state, normed, T, H, hist);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

cudaError_t launch_update_conv_state_from_2d(float* state, const float* seq, uint32_t T, uint32_t C,
                                             uint32_t hist, cudaStream_t stream) {
  if (C == 0u || hist == 0u) return cudaSuccess;
  k_update_conv_state_from_2d<<<dim3(static_cast<uint32_t>((static_cast<uint64_t>(C) + 255u) /
                                                           256u)),
                                dim3(256u), 0, stream>>>(state, seq, T, C, hist);
  return cudaGetLastError();
}

cudaError_t launch_moe_prefill_router_topk(const uint16_t* r_logits_bf16,
                                           const uint16_t* sh_logits_bf16, int32_t* r_idx_out,
                                           float* r_sc_out, float* sh_g_out, uint32_t T,
                                           uint32_t ne, uint32_t topk, bool norm_topk_prob,
                                           cudaStream_t stream) {
  if (T == 0u || ne == 0u || ne > 256u || topk == 0u || topk > ne) return cudaErrorInvalidValue;
  k_moe_prefill_router_topk<<<dim3(T), dim3(256u), 0, stream>>>(
      r_logits_bf16, sh_logits_bf16, r_idx_out, r_sc_out, sh_g_out, T, ne, topk, norm_topk_prob);
  return cudaGetLastError();
}

cudaError_t launch_swiglu_bf16_round_f32(const float* gate, const float* up, float* out, uint32_t n,
                                         cudaStream_t stream) {
  if (n == 0u) return cudaSuccess;
  k_swiglu_bf16_round_f32<<<dim3((n + 255u) / 256u), dim3(256u), 0, stream>>>(gate, up, out, n);
  return cudaGetLastError();
}

cudaError_t launch_moe_prefill_sum_shared(const float* y_moe_slots, const float* sh_g,
                                          const float* sd, float* bm_out, uint32_t T, uint32_t topk,
                                          uint32_t D, cudaStream_t stream) {
  // Wave 6D: validated first (`w6d::moe_sum_plan`); D % 4 == 0 with aligned buffers runs the float4 evict-first
  // kernel, other valid shapes this scalar kernel (same bits either way).
  const w6d::MoeSumPlan p = w6d::moe_sum_plan(y_moe_slots, sh_g, sd, bm_out, T, topk, D);
  if (p.verdict == w6d::MoeSumVerdict::vec4) {
    return w6d::launch_moe_sum_shared_v4(y_moe_slots, sh_g, sd, bm_out, T, topk, D, stream);
  }
  if (p.verdict != w6d::MoeSumVerdict::scalar) return cudaErrorInvalidValue;
  k_moe_prefill_sum_shared<<<dim3(p.gx), dim3(256u), 0, stream>>>(y_moe_slots, sh_g, sd, bm_out, T,
                                                                  topk, D);
  return cudaGetLastError();
}

}  // namespace q4pre
