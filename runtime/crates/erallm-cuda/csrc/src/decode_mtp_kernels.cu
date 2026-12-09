// Multi-Row (M=1..6) Causal QSA Verify, Argmax+MaxSoftmax, and Native Qwen4 MTP Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "wave6_mtp_prefill.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace q4spec {
using namespace q4math;

static constexpr uint32_t MAX_M = 8u;

// =============================================================================
// 2. Multi-Row Finite-Only Argmax + Exact Max-Softmax Confidence (`p_hat` for Dinkelbach!)
//    Pass 1: Grid (256, M), Block 256 -> partial (max_v, max_idx, sum_exp)
//    Pass 2: Grid (M), Block 256 -> final tok[t] & prob[t]
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_argmax_prob_part_m(
    const float* __restrict__ logits_m,  // [M, vocab]
    float* __restrict__ part_vals,       // [M, 256]
    uint32_t* __restrict__ part_idxs,    // [M, 256]
    float* __restrict__ part_lse,        // [M, 256] (sum exp(v - max_v))
    uint32_t M, uint32_t vocab) {
  const uint32_t bid = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;

  const float* row = logits_m + static_cast<size_t>(t) * vocab;
  const uint32_t stride = 256u * 256u;
  float bv = -INFINITY;
  uint32_t bi = 0u;
  bool has_fin = false;
  for (uint32_t i = bid * 256u + tid; i < vocab; i += stride) {
    const float v = row[i];
    if (isfinite(v)) {
      if (!has_fin || v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
        has_fin = true;
      }
    }
  }

  __shared__ float s_v[256];
  __shared__ uint32_t s_i[256];
  __shared__ float s_l[256];
  s_v[tid] = has_fin ? bv : -INFINITY;
  s_i[tid] = bi;
  __syncthreads();

  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      const float ov = s_v[tid + s];
      const uint32_t oi = s_i[tid + s];
      if (isfinite(ov) &&
          (!isfinite(s_v[tid]) || ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid]))) {
        s_v[tid] = ov;
        s_i[tid] = oi;
      }
    }
    __syncthreads();
  }

  const float blk_max = s_v[0];
  float lsum = 0.0f;
  if (isfinite(blk_max)) {
    for (uint32_t i = bid * 256u + tid; i < vocab; i += stride) {
      const float v = row[i];
      if (isfinite(v)) lsum += expf(v - blk_max);
    }
  }
  s_l[tid] = lsum;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) s_l[tid] += s_l[tid + s];
    __syncthreads();
  }

  if (tid == 0u) {
    part_vals[static_cast<size_t>(t) * 256u + bid] = blk_max;
    part_idxs[static_cast<size_t>(t) * 256u + bid] = isfinite(blk_max) ? s_i[0] : 0u;
    part_lse[static_cast<size_t>(t) * 256u + bid] = s_l[0];
  }
}

__global__ __launch_bounds__(256, 4) void k_argmax_prob_final_m(
    const float* __restrict__ part_vals, const uint32_t* __restrict__ part_idxs,
    const float* __restrict__ part_lse, uint32_t* __restrict__ out_toks,
    float* __restrict__ out_probs, uint32_t M) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;

  __shared__ float s_v[256];
  __shared__ uint32_t s_i[256];
  __shared__ float s_l[256];
  const float pv = part_vals[static_cast<size_t>(t) * 256u + tid];
  const uint32_t pi = part_idxs[static_cast<size_t>(t) * 256u + tid];
  const float pl = part_lse[static_cast<size_t>(t) * 256u + tid];
  s_v[tid] = pv;
  s_i[tid] = pi;
  __syncthreads();

  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      const float ov = s_v[tid + s];
      const uint32_t oi = s_i[tid + s];
      if (isfinite(ov) &&
          (!isfinite(s_v[tid]) || ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid]))) {
        s_v[tid] = ov;
        s_i[tid] = oi;
      }
    }
    __syncthreads();
  }

  const float gmax = s_v[0];
  s_l[tid] = (isfinite(gmax) && isfinite(pv)) ? (pl * expf(pv - gmax)) : 0.0f;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) s_l[tid] += s_l[tid + s];
    __syncthreads();
  }
  if (tid == 0u) {
    out_toks[t] = isfinite(gmax) ? s_i[0] : 0u;
    if (out_probs != nullptr) {
      out_probs[t] = (isfinite(gmax) && s_l[0] > 0.0f) ? (1.0f / s_l[0]) : 0.0f;
    }
  }
}

// =============================================================================
// 3. Native Qwen4 MTP Kernels (`k_mtp_in_f32`, `k_affine_gemv_rows`, `k_mtp_fuse_f32`)
//    Matches `erallm-metal/src/q38c/mtp.rs` bit-for-bit:
//    - en[t, i] = rms_norm(emb[t], eps) * pre_fc_norm_emb[i]  (over D)
//    - hs[t, i] = rms_global(h[t], eps) * pre_fc_norm_hid[i]  (ONE RMS over hc*D!)
//    - pe[t] = fc_emb(en[t]), ph[t, s] = fc_hid(hs[t, s])
//    - h_mtp[t, s, i] = pe[t, i] + ph[t, s, i]
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_mtp_in_f32(
    const uint16_t* __restrict__ emb_bf16_m,  // [M, D]
    const float* __restrict__ w_emb,          // [D]
    const float* __restrict__ h_f32_m,        // [M, hc * D] (or nullptr if h_bf16_m != nullptr)
    const uint16_t* __restrict__ h_bf16_m,    // [M, hc * D] (for prefill) or nullptr
    const float* __restrict__ w_hid,          // [hc * D]
    float* __restrict__ en_out,               // [M, D]
    float* __restrict__ hs_out,               // [M, hc * D]
    uint32_t M, uint32_t D, uint32_t H, float eps) {
  const uint32_t kind = blockIdx.x;  // 0 = emb, 1 = hid
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;

  __shared__ float s_wsum[8];
  if (kind == 0u) {
    const uint16_t* es = emb_bf16_m + static_cast<size_t>(t) * D;
    float* ed = en_out + static_cast<size_t>(t) * D;
    float sq = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) {
      const float v = bf16_to_f32(es[i]);
      sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
    __syncthreads();
    const float r = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4] + s_wsum[5] +
                            s_wsum[6] + s_wsum[7]) /
                               static_cast<float>(D) +
                           eps);
    for (uint32_t i = tid; i < D; i += 256u) {
      ed[i] = bf16_to_f32(es[i]) * r * w_emb[i];
    }
  } else {
    float* hd = hs_out + static_cast<size_t>(t) * H;
    float sq = 0.0f;
    if (h_f32_m != nullptr) {
      const float* hs = h_f32_m + static_cast<size_t>(t) * H;
      for (uint32_t i = tid; i < H; i += 256u) sq = fmaf(hs[i], hs[i], sq);
    } else {
      const uint16_t* hb = h_bf16_m + static_cast<size_t>(t) * H;
      for (uint32_t i = tid; i < H; i += 256u) {
        const float v = bf16_to_f32(hb[i]);
        sq = fmaf(v, v, sq);
      }
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
    __syncthreads();
    const float r = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4] + s_wsum[5] +
                            s_wsum[6] + s_wsum[7]) /
                               static_cast<float>(H) +
                           eps);
    if (h_f32_m != nullptr) {
      const float* hs = h_f32_m + static_cast<size_t>(t) * H;
      for (uint32_t i = tid; i < H; i += 256u) hd[i] = hs[i] * r * w_hid[i];
    } else {
      const uint16_t* hb = h_bf16_m + static_cast<size_t>(t) * H;
      for (uint32_t i = tid; i < H; i += 256u) hd[i] = bf16_to_f32(hb[i]) * r * w_hid[i];
    }
  }
}

// Affine-8b g64 or BF16 multi-row GEMV (`X [rows, K] FP32 @ W [N, K]^T -> Y [rows, N] FP32`)
// Processes up to 4 rows per weight read! Grid: (N, ceil(rows / 4)), Block: 256
__global__ __launch_bounds__(256, 4) void k_affine_gemv_rows(
    const float* __restrict__ x_f32,        // [rows, K]
    const uint32_t* __restrict__ w_packed,  // [N, K / 4] when is_a8
    const uint16_t* __restrict__ scales,    // [N, K / 64] when is_a8
    const uint16_t* __restrict__ biases,    // [N, K / 64] when is_a8
    const uint16_t* __restrict__ w_bf16,    // [N, K] when !is_a8
    float* __restrict__ y_f32,              // [rows, N]
    uint32_t rows, uint32_t N, uint32_t K, bool is_a8) {
  const uint32_t out_r = blockIdx.x;
  const uint32_t r0 = blockIdx.y * 4u;
  if (out_r >= N || r0 >= rows) return;
  const uint32_t r_cnt = ((rows - r0) < 4u) ? (rows - r0) : 4u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (is_a8) {
    const uint32_t k_words = K >> 2u;
    const uint32_t k_groups = K >> 6u;
    const uint32_t* wr = w_packed + static_cast<size_t>(out_r) * k_words;
    const uint16_t* sr = scales + static_cast<size_t>(out_r) * k_groups;
    const uint16_t* br = biases + static_cast<size_t>(out_r) * k_groups;
    for (uint32_t wi = tid; wi < k_words; wi += 256u) {
      const uint32_t g = wi >> 4u;
      const float sc = bf16_to_f32(__ldg(sr + g));
      const float bi = bf16_to_f32(__ldg(br + g));
      const uint32_t p = __ldg(wr + wi);
      const float w0 = fmaf(static_cast<float>(p & 0xFFu), sc, bi);
      const float w1 = fmaf(static_cast<float>((p >> 8u) & 0xFFu), sc, bi);
      const float w2 = fmaf(static_cast<float>((p >> 16u) & 0xFFu), sc, bi);
      const float w3 = fmaf(static_cast<float>(p >> 24u), sc, bi);
      const uint32_t col = wi << 2u;
#pragma unroll
      for (uint32_t t = 0u; t < 4u; ++t) {
        if (t < r_cnt) {
          const float* xr = x_f32 + static_cast<size_t>(r0 + t) * K + col;
          acc[t] = fmaf(w0, xr[0], acc[t]);
          acc[t] = fmaf(w1, xr[1], acc[t]);
          acc[t] = fmaf(w2, xr[2], acc[t]);
          acc[t] = fmaf(w3, xr[3], acc[t]);
        }
      }
    }
  } else {
    const uint16_t* wr = w_bf16 + static_cast<size_t>(out_r) * K;
    for (uint32_t col = tid; col < K; col += 256u) {
      const float wv = bf16_to_f32(__ldg(wr + col));
#pragma unroll
      for (uint32_t t = 0u; t < 4u; ++t) {
        if (t < r_cnt) {
          acc[t] = fmaf(wv, x_f32[static_cast<size_t>(r0 + t) * K + col], acc[t]);
        }
      }
    }
  }

  __shared__ float s_w[4][8];
#pragma unroll
  for (uint32_t t = 0u; t < 4u; ++t) {
    if (t < r_cnt) {
      const float ws = warp_sum(acc[t]);
      if (lane == 0u) s_w[t][warp_id] = ws;
    }
  }
  __syncthreads();
  if (tid < r_cnt) {
    const float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] + s_w[tid][4] +
                      s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
    y_f32[static_cast<size_t>(r0 + tid) * N + out_r] = tot;
  }
}

__global__ __launch_bounds__(256, 4) void k_mtp_fuse_f32(const float* __restrict__ pe,  // [M, D]
                                                         const float* __restrict__ ph,  // [M, H]
                                                         float* __restrict__ h_out,     // [M, H]
                                                         uint32_t M, uint32_t D, uint32_t H) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (c >= H || t >= M) return;
  h_out[static_cast<size_t>(t) * H + c] =
      pe[static_cast<size_t>(t) * D + (c % D)] + ph[static_cast<size_t>(t) * H + c];
}

// Launch Wrappers
cudaError_t launch_argmax_prob_m(const float* logits_m, float* part_vals, uint32_t* part_idxs,
                                 float* part_lse, uint32_t* out_toks, float* out_probs, uint32_t M,
                                 uint32_t vocab, cudaStream_t stream) {
  if (M == 0u || M > MAX_M || vocab == 0u) return cudaErrorInvalidValue;
  k_argmax_prob_part_m<<<dim3(256u, M, 1u), dim3(256u), 0, stream>>>(logits_m, part_vals, part_idxs,
                                                                     part_lse, M, vocab);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_argmax_prob_final_m<<<dim3(M), dim3(256u), 0, stream>>>(part_vals, part_idxs, part_lse,
                                                            out_toks, out_probs, M);
  return cudaGetLastError();
}

cudaError_t launch_mtp_input_fuse(const uint16_t* emb_bf16_m, const float* w_emb,
                                  const float* h_f32_m, const uint16_t* h_bf16_m,
                                  const float* w_hid, const uint32_t* fce_w, const uint16_t* fce_sc,
                                  const uint16_t* fce_bi, const uint16_t* fce_bf16, bool fce_is_a8,
                                  const uint32_t* fch_w, const uint16_t* fch_sc,
                                  const uint16_t* fch_bi, const uint16_t* fch_bf16, bool fch_is_a8,
                                  float* en_buf, float* hs_buf, float* pe_buf, float* ph_buf,
                                  float* h_out, uint32_t M, uint32_t D, uint32_t hc, float eps,
                                  cudaStream_t stream) {
  if (M == 0u || D == 0u || hc == 0u || (h_f32_m == nullptr && h_bf16_m == nullptr)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = launch_mtp_input_norms(emb_bf16_m, w_emb, h_f32_m, h_bf16_m, w_hid, en_buf,
                                           hs_buf, M, D, hc, eps, stream);
  if (err != cudaSuccess) return err;

  k_affine_gemv_rows<<<dim3(D, (M + 3u) / 4u, 1u), dim3(256u), 0, stream>>>(
      en_buf, fce_w, fce_sc, fce_bi, fce_bf16, pe_buf, M, D, D, fce_is_a8);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const uint32_t hid_rows = M * hc;
  k_affine_gemv_rows<<<dim3(D, (hid_rows + 3u) / 4u, 1u), dim3(256u), 0, stream>>>(
      hs_buf, fch_w, fch_sc, fch_bi, fch_bf16, ph_buf, hid_rows, D, D, fch_is_a8);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  return launch_mtp_fuse(pe_buf, ph_buf, h_out, M, D, hc, stream);
}

cudaError_t launch_mtp_input_norms(const uint16_t* emb_bf16_m, const float* w_emb,
                                   const float* h_f32_m, const uint16_t* h_bf16_m,
                                   const float* w_hid, float* en_buf, float* hs_buf, uint32_t M,
                                   uint32_t D, uint32_t hc, float eps, cudaStream_t stream) {
  if (M == 0u || M > 65535u || D == 0u || hc == 0u || (h_f32_m == nullptr && h_bf16_m == nullptr)) {
    return cudaErrorInvalidValue;
  }
  k_mtp_in_f32<<<dim3(2u, M, 1u), dim3(256u), 0, stream>>>(
      emb_bf16_m, w_emb, h_f32_m, h_bf16_m, w_hid, en_buf, hs_buf, M, D, hc * D, eps);
  return cudaGetLastError();
}

cudaError_t launch_mtp_fuse(const float* pe_buf, const float* ph_buf, float* h_out, uint32_t M,
                            uint32_t D, uint32_t hc, cudaStream_t stream) {
  if (M == 0u || M > 65535u || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  const uint32_t H = hc * D;
  k_mtp_fuse_f32<<<dim3((H + 255u) / 256u, M, 1u), dim3(256u), 0, stream>>>(pe_buf, ph_buf, h_out,
                                                                            M, D, H);
  return cudaGetLastError();
}

namespace {
__global__ __launch_bounds__(256) void k_affine_dequant_f32(const uint32_t* __restrict__ w_u32,
                                                            const uint16_t* __restrict__ scales,
                                                            const uint16_t* __restrict__ biases,
                                                            const uint16_t* __restrict__ w_bf16,
                                                            bool is_a8, float* __restrict__ out,
                                                            uint32_t N, uint32_t K) {
  const size_t wi =
      static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;  // one u32 word = 4 elements
  const size_t n_words = static_cast<size_t>(N) * (K >> 2u);
  if (wi >= n_words) return;
  const size_t e0 = wi << 2u;
  if (!is_a8) {
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) out[e0 + j] = bf16_to_f32(w_bf16[e0 + j]);
    return;
  }
  const size_t g = e0 >> 6u;  // row-major [N, K / 64] groups (K % 64 == 0)
  const float sc = bf16_to_f32(scales[g]);
  const float bi = bf16_to_f32(biases[g]);
  const uint32_t p = w_u32[wi];
  out[e0 + 0u] = fmaf(static_cast<float>(p & 0xFFu), sc, bi);
  out[e0 + 1u] = fmaf(static_cast<float>((p >> 8u) & 0xFFu), sc, bi);
  out[e0 + 2u] = fmaf(static_cast<float>((p >> 16u) & 0xFFu), sc, bi);
  out[e0 + 3u] = fmaf(static_cast<float>(p >> 24u), sc, bi);
}
}  // namespace

cudaError_t launch_affine_dequant_f32(const uint32_t* w_u32, const uint16_t* scales,
                                      const uint16_t* biases, const uint16_t* w_bf16, bool is_a8,
                                      float* out_f32, uint32_t N, uint32_t K, cudaStream_t stream) {
  if (N == 0u || K == 0u || (K % 64u) != 0u || out_f32 == nullptr) return cudaErrorInvalidValue;
  if (is_a8 ? (w_u32 == nullptr || scales == nullptr || biases == nullptr) : (w_bf16 == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const size_t n_words = static_cast<size_t>(N) * (K >> 2u);
  k_affine_dequant_f32<<<static_cast<unsigned>((n_words + 255u) / 256u), 256u, 0, stream>>>(
      w_u32, scales, biases, w_bf16, is_a8, out_f32, N, K);
  return cudaGetLastError();
}

namespace {
__global__ void k_set_i32_seq(int32_t* __restrict__ dst, int32_t base, uint32_t n) {
  if (threadIdx.x < n) dst[threadIdx.x] = base + static_cast<int32_t>(threadIdx.x);
}
}  // namespace

cudaError_t launch_set_i32_seq(int32_t* dst, int32_t base, uint32_t n, cudaStream_t stream) {
  if (dst == nullptr || n == 0u || n > 32u) return cudaErrorInvalidValue;
  k_set_i32_seq<<<1u, 32u, 0, stream>>>(dst, base, n);
  return cudaGetLastError();
}

}  // namespace q4spec
