// Multi-Row (M=1..6) HC4 Kernels (sm_89, 0 spills, 0-ULP serial HC parity). Router / BF16 GEMV rows use the M = 1
// decode kernels with a token grid dimension (decode_router_hc_kernels.cu).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace q4spec {
using namespace q4math;

static constexpr uint32_t MAX_M = 6u;

// =============================================================================
// 1. Multi-Row Embed [M, D] BF16 -> h_m [M, hc*D] FP32 (+ optional per-stream RMSNorm -> normed_m)
//    Grid: (M), Block: 256 (all hc streams start identical so per-stream sq/D is shared)
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_embed_repeat_hc_and_rms_norm_m(
    const uint16_t* __restrict__ emb_bf16_m, const float* __restrict__ w_norm,
    float* __restrict__ h_m, uint16_t* __restrict__ normed_m, uint32_t M, uint32_t D, uint32_t hc,
    float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;
  const uint32_t H = hc * D;
  const uint16_t* es = emb_bf16_m + static_cast<size_t>(t) * D;
  float* hd = h_m + static_cast<size_t>(t) * H;

  __shared__ float s_wsum[8];
  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float v = bf16_to_f32(es[i]);
    sq = fmaf(v, v, sq);
    for (uint32_t s = 0u; s < hc; ++s) {
      hd[static_cast<size_t>(s) * D + i] = v;
    }
  }
  if (w_norm == nullptr || normed_m == nullptr) return;

  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();
  const float tot =
      s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  uint16_t* nd = normed_m + static_cast<size_t>(t) * H;
  for (uint32_t i = tid; i < H; i += 256u) {
    nd[i] = f32_to_bf16_rn(hd[i] * r * w_norm[i]);
  }
}

// =============================================================================
// 2. Per-Stream Group-D HC4 RMSNorm (Grid: (hc, M), Block: 256)
//    Exact 0-ULP parity with serial `q4dec::k_hc_rms_norm` (reduces over D per stream!).
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_hc_rms_norm_m(const float* __restrict__ h_m,
                                                          const float* __restrict__ w_norm,
                                                          uint16_t* __restrict__ normed_m,
                                                          uint32_t M, uint32_t D, uint32_t hc,
                                                          float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (s >= hc || t >= M) return;

  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const uint32_t w_base = s * D;
  const float* h = h_m + row_base;
  uint16_t* nd = normed_m + row_base;

  __shared__ float s_wsum[8];
  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float v = h[i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();
  const float tot =
      s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    nd[i] = f32_to_bf16_rn(h[i] * r * w_norm[w_base + i]);
  }
}

__device__ __forceinline__ float dot4_u8_bf16_pair_m(uint32_t packed_u8, uint32_t x01_bf16,
                                                     uint32_t x23_bf16, float sc, float bi,
                                                     float acc) {
  acc = fmaf(fmaf(static_cast<float>(packed_u8 & 0xFFu), sc, bi),
             bf16_to_f32(static_cast<uint16_t>(x01_bf16 & 0xFFFFu)), acc);
  acc = fmaf(fmaf(static_cast<float>((packed_u8 >> 8u) & 0xFFu), sc, bi),
             bf16_to_f32(static_cast<uint16_t>(x01_bf16 >> 16u)), acc);
  acc = fmaf(fmaf(static_cast<float>((packed_u8 >> 16u) & 0xFFu), sc, bi),
             bf16_to_f32(static_cast<uint16_t>(x23_bf16 & 0xFFFFu)), acc);
  acc = fmaf(fmaf(static_cast<float>(packed_u8 >> 24u), sc, bi),
             bf16_to_f32(static_cast<uint16_t>(x23_bf16 >> 16u)), acc);
  return acc;
}

// Weight-amortized affine-8b g64 HC Down (scaled/hc + SiLU) + Inj (scaled/hc + 2*sigmoid)
// Exact 0-ULP lane grouping & reduction parity with `q4dec::k_hc_down_inj_a8`!
// Grid: (hc_lr + (has_inj ? hc : 0)), Block: 256.
__global__ __launch_bounds__(256, 4) void k_hc_down_inj_a8_m(
    const uint16_t* __restrict__ normed_m, const uint32_t* __restrict__ dn_w,
    const uint16_t* __restrict__ dn_sc, const uint16_t* __restrict__ dn_bi,
    const uint16_t* __restrict__ w_inj, uint16_t* __restrict__ mix_m, uint16_t* __restrict__ inj_m,
    uint32_t M, uint32_t H, uint32_t hc_lr, uint32_t hc) {
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ float s_w[MAX_M][8];
  float acc[MAX_M];
#pragma unroll
  for (uint32_t t = 0u; t < MAX_M; ++t) acc[t] = 0.0f;

  if (bid < hc_lr) {
    const uint32_t k_vec16 = H >> 4u;
    const uint32_t H_g = H >> 6u;
    const uint4* wv = reinterpret_cast<const uint4*>(dn_w + static_cast<size_t>(bid) * (H >> 2u));
    const uint16_t* sr = dn_sc + static_cast<size_t>(bid) * H_g;
    const uint16_t* br = dn_bi + static_cast<size_t>(bid) * H_g;
    for (uint32_t vi = tid; vi < k_vec16; vi += 256u) {
      const uint32_t g = vi >> 2u;
      const uint4 w4 = __ldg(wv + vi);
      const float sc = bf16_to_f32(__ldg(sr + g));
      const float bi = bf16_to_f32(__ldg(br + g));
#pragma unroll
      for (uint32_t t = 0u; t < MAX_M; ++t) {
        if (t < M) {
          const uint4* xv = reinterpret_cast<const uint4*>(normed_m + static_cast<size_t>(t) * H);
          const uint4 xa = __ldg(xv + vi * 2u);
          const uint4 xb = __ldg(xv + vi * 2u + 1u);
          acc[t] = dot4_u8_bf16_pair_m(w4.x, xa.x, xa.y, sc, bi, acc[t]);
          acc[t] = dot4_u8_bf16_pair_m(w4.y, xa.z, xa.w, sc, bi, acc[t]);
          acc[t] = dot4_u8_bf16_pair_m(w4.z, xb.x, xb.y, sc, bi, acc[t]);
          acc[t] = dot4_u8_bf16_pair_m(w4.w, xb.z, xb.w, sc, bi, acc[t]);
        }
      }
    }
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
      if (t < M) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0u) s_w[t][warp_id] = ws;
      }
    }
    __syncthreads();
    if (tid < M) {
      const float dot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] + s_w[tid][4] +
                        s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
      const float scaled = bf16_round_f32(bf16_round_f32(dot) / static_cast<float>(hc));
      mix_m[static_cast<size_t>(tid) * hc_lr + bid] = f32_to_bf16_rn(silu_f32(scaled));
    }
  } else if (w_inj != nullptr && inj_m != nullptr) {
    const uint32_t s = bid - hc_lr;
    if (s >= hc) return;
    const uint32_t k_vec8 = H >> 3u;
    const uint4* wv = reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(s) * H);
    for (uint32_t vi = tid; vi < k_vec8; vi += 256u) {
      const uint4 w4 = __ldg(wv + vi);
      const float w0 = bf16_to_f32(w4.x & 0xFFFFu), w1 = bf16_to_f32(w4.x >> 16u);
      const float w2 = bf16_to_f32(w4.y & 0xFFFFu), w3 = bf16_to_f32(w4.y >> 16u);
      const float w4f = bf16_to_f32(w4.z & 0xFFFFu), w5 = bf16_to_f32(w4.z >> 16u);
      const float w6 = bf16_to_f32(w4.w & 0xFFFFu), w7 = bf16_to_f32(w4.w >> 16u);
#pragma unroll
      for (uint32_t t = 0u; t < MAX_M; ++t) {
        if (t < M) {
          const uint4 x4 =
              __ldg(reinterpret_cast<const uint4*>(normed_m + static_cast<size_t>(t) * H) + vi);
          acc[t] = fmaf(w0, bf16_to_f32(x4.x & 0xFFFFu), acc[t]);
          acc[t] = fmaf(w1, bf16_to_f32(x4.x >> 16u), acc[t]);
          acc[t] = fmaf(w2, bf16_to_f32(x4.y & 0xFFFFu), acc[t]);
          acc[t] = fmaf(w3, bf16_to_f32(x4.y >> 16u), acc[t]);
          acc[t] = fmaf(w4f, bf16_to_f32(x4.z & 0xFFFFu), acc[t]);
          acc[t] = fmaf(w5, bf16_to_f32(x4.z >> 16u), acc[t]);
          acc[t] = fmaf(w6, bf16_to_f32(x4.w & 0xFFFFu), acc[t]);
          acc[t] = fmaf(w7, bf16_to_f32(x4.w >> 16u), acc[t]);
        }
      }
    }
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
      if (t < M) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0u) s_w[t][warp_id] = ws;
      }
    }
    __syncthreads();
    if (tid < M) {
      const float dot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] + s_w[tid][4] +
                        s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
      const float scaled = bf16_round_f32(bf16_round_f32(dot) / static_cast<float>(hc));
      inj_m[static_cast<size_t>(tid) * hc + s] = f32_to_bf16_rn(2.0f * sigmoid_f32(scaled));
    }
  }
}

// Weight-amortized affine-8b g64 HC Up + Sigmoid Gate + Normalized Stream Mean across M <= 6 tokens!
// Exact 0-ULP warp-per-channel lane grouping & reduction parity with `q4dec::k_hc_up_mix_a8`!
// Grid: ((D + 3) / 4), Block: 128 (4 warps, 1 warp owns 1 output channel `d` across all `hc` streams).
__global__ __launch_bounds__(128, 4) void k_hc_up_mix_a8_m(
    const uint16_t* __restrict__ normed_m,  // [M, hc * D] BF16
    const uint16_t* __restrict__ mix_m,     // [M, hc_lr] BF16
    const uint32_t* __restrict__ up_w,      // [hc * D, hc_lr / 4]
    const uint16_t* __restrict__ up_sc,     // [hc * D, hc_lr / 64]
    const uint16_t* __restrict__ up_bi,     // [hc * D, hc_lr / 64]
    float* __restrict__ xa_f32_m,           // [M, D]
    uint16_t* __restrict__ xa_bf16_m,       // [M, D] or nullptr
    uint32_t M, uint32_t D, uint32_t hc, uint32_t hc_lr) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t d = blockIdx.x * 4u + warp_id;
  const uint32_t H = hc * D;

  __shared__ float s_mix[MAX_M][1024];
  for (uint32_t t = 0u; t < M; ++t) {
    for (uint32_t i = tid; i < hc_lr; i += 128u) {
      s_mix[t][i] = bf16_to_f32(mix_m[static_cast<size_t>(t) * hc_lr + i]);
    }
  }
  __syncthreads();
  if (d >= D) return;

  const uint32_t k_vec8 = hc_lr >> 3u;
  const uint32_t n_groups = hc_lr >> 6u;
  float sum_t[MAX_M];
#pragma unroll
  for (uint32_t t = 0u; t < MAX_M; ++t) sum_t[t] = 0.0f;

  for (uint32_t s = 0u; s < hc; ++s) {
    const uint32_t row = s * D + d;
    const uint2* wv =
        reinterpret_cast<const uint2*>(up_w + static_cast<size_t>(row) * (hc_lr >> 2u));
    const uint16_t* sr = up_sc + static_cast<size_t>(row) * n_groups;
    const uint16_t* br = up_bi + static_cast<size_t>(row) * n_groups;

    float dot[MAX_M];
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) dot[t] = 0.0f;

    for (uint32_t vi = lane; vi < k_vec8; vi += 32u) {
      const uint32_t g = vi >> 3u;
      const uint2 w2 = __ldg(wv + vi);
      const float sc = bf16_to_f32(__ldg(sr + g));
      const float bi = bf16_to_f32(__ldg(br + g));
      const float w0 = fmaf(static_cast<float>(w2.x & 0xFFu), sc, bi);
      const float w1 = fmaf(static_cast<float>((w2.x >> 8u) & 0xFFu), sc, bi);
      const float w2f = fmaf(static_cast<float>((w2.x >> 16u) & 0xFFu), sc, bi);
      const float w3 = fmaf(static_cast<float>(w2.x >> 24u), sc, bi);
      const float w4 = fmaf(static_cast<float>(w2.y & 0xFFu), sc, bi);
      const float w5 = fmaf(static_cast<float>((w2.y >> 8u) & 0xFFu), sc, bi);
      const float w6 = fmaf(static_cast<float>((w2.y >> 16u) & 0xFFu), sc, bi);
      const float w7 = fmaf(static_cast<float>(w2.y >> 24u), sc, bi);
      const uint32_t kb = vi * 8u;
#pragma unroll
      for (uint32_t t = 0u; t < MAX_M; ++t) {
        if (t < M) {
          dot[t] = fmaf(w0, s_mix[t][kb], dot[t]);
          dot[t] = fmaf(w1, s_mix[t][kb + 1u], dot[t]);
          dot[t] = fmaf(w2f, s_mix[t][kb + 2u], dot[t]);
          dot[t] = fmaf(w3, s_mix[t][kb + 3u], dot[t]);
          dot[t] = fmaf(w4, s_mix[t][kb + 4u], dot[t]);
          dot[t] = fmaf(w5, s_mix[t][kb + 5u], dot[t]);
          dot[t] = fmaf(w6, s_mix[t][kb + 6u], dot[t]);
          dot[t] = fmaf(w7, s_mix[t][kb + 7u], dot[t]);
        }
      }
    }
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
      if (t < M) {
        const float d_tot = warp_sum(dot[t]);
        if (lane == 0u) {
          const float mg = bf16_round_f32(sigmoid_f32(bf16_round_f32(d_tot)));
          const float nrm = bf16_to_f32(normed_m[static_cast<size_t>(t) * H + row]);
          sum_t[t] += bf16_round_f32(mg * nrm);
        }
      }
    }
  }

  if (lane == 0u) {
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
      if (t < M) {
        const uint16_t ob = f32_to_bf16_rn(sum_t[t] / static_cast<float>(hc));
        xa_f32_m[static_cast<size_t>(t) * D + d] = bf16_to_f32(ob);
        if (xa_bf16_m != nullptr) {
          xa_bf16_m[static_cast<size_t>(t) * D + d] = ob;
        }
      }
    }
  }
}

// Multi-Row Per-Stream HC4 Write + Optional Fused Per-Stream Group-D Next RMSNorm!
// Grid: (hc, M), Block: 256. Exact 0-ULP parity with serial `q4dec::k_hc_write_and_rms_norm`.
__global__ __launch_bounds__(256, 4) void k_hc_write_and_rms_norm_m(
    float* __restrict__ h_m, const float* __restrict__ branch_out_m,
    const uint16_t* __restrict__ inj_m, const float* __restrict__ next_w_norm,
    uint16_t* __restrict__ next_normed_m, uint32_t M, uint32_t D, uint32_t hc, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (s >= hc || t >= M) return;

  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const uint32_t w_base = s * D;
  float* h = h_m + row_base;
  const float* bo = branch_out_m + static_cast<size_t>(t) * D;
  const float inj = bf16_to_f32(inj_m[static_cast<size_t>(t) * hc + s]);

  __shared__ float s_wsum[8];
  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float b = bf16_round_f32(bo[i]);
    const float term = bf16_round_f32(b * inj);
    const float nv = bf16_round_f32(bf16_round_f32(h[i]) + term);
    h[i] = nv;
    sq = fmaf(nv, nv, sq);
  }
  if (next_w_norm == nullptr || next_normed_m == nullptr) return;

  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();
  const float tot =
      s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  uint16_t* nd = next_normed_m + row_base;
  for (uint32_t i = tid; i < D; i += 256u) {
    nd[i] = f32_to_bf16_rn(h[i] * r * next_w_norm[w_base + i]);
  }
}

// Launch Wrappers
cudaError_t launch_embed_repeat_hc_and_rms_norm_m(const uint16_t* emb_bf16_m, const float* w_norm,
                                                  float* h_m, uint16_t* normed_m, uint32_t M,
                                                  uint32_t D, uint32_t hc, float eps,
                                                  cudaStream_t stream) {
  if (M == 0u || M > MAX_M || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_embed_repeat_hc_and_rms_norm_m<<<dim3(M), dim3(256u), 0, stream>>>(emb_bf16_m, w_norm, h_m,
                                                                       normed_m, M, D, hc, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_rms_norm_m(const float* h_m, const float* w_norm, uint16_t* normed_m,
                                 uint32_t M, uint32_t D, uint32_t hc, float eps,
                                 cudaStream_t stream) {
  if (M == 0u || M > MAX_M || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_hc_rms_norm_m<<<dim3(hc, M, 1u), dim3(256u), 0, stream>>>(h_m, w_norm, normed_m, M, D, hc, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_down_inj_a8_m(const uint16_t* normed_m, const uint32_t* dn_w,
                                    const uint16_t* dn_sc, const uint16_t* dn_bi,
                                    const uint16_t* w_inj, uint16_t* mix_m, uint16_t* inj_m,
                                    uint32_t M, uint32_t H, uint32_t hc_lr, uint32_t hc,
                                    cudaStream_t stream) {
  if (M == 0u || M > MAX_M || H == 0u || (H & 127u) != 0u || hc_lr == 0u || hc == 0u)
    return cudaErrorInvalidValue;
  if ((reinterpret_cast<uintptr_t>(normed_m) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(dn_w) & 15u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (w_inj != nullptr && inj_m != nullptr && (reinterpret_cast<uintptr_t>(w_inj) & 15u) != 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t blks = hc_lr + ((w_inj != nullptr && inj_m != nullptr) ? hc : 0u);
  k_hc_down_inj_a8_m<<<dim3(blks), dim3(256u), 0, stream>>>(normed_m, dn_w, dn_sc, dn_bi, w_inj,
                                                            mix_m, inj_m, M, H, hc_lr, hc);
  return cudaGetLastError();
}

cudaError_t launch_hc_up_mix_a8_m(const uint16_t* normed_m, const uint16_t* mix_m,
                                  const uint32_t* up_w, const uint16_t* up_sc,
                                  const uint16_t* up_bi, float* xa_f32_m, uint16_t* xa_bf16_m,
                                  uint32_t M, uint32_t D, uint32_t hc, uint32_t hc_lr,
                                  cudaStream_t stream) {
  if (M == 0u || M > MAX_M || D == 0u || hc == 0u || hc_lr == 0u || hc_lr > 1024u ||
      (hc_lr & 63u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(up_w) & 7u) != 0u) return cudaErrorInvalidValue;
  k_hc_up_mix_a8_m<<<dim3((D + 3u) / 4u), dim3(128u), 0, stream>>>(
      normed_m, mix_m, up_w, up_sc, up_bi, xa_f32_m, xa_bf16_m, M, D, hc, hc_lr);
  return cudaGetLastError();
}

cudaError_t launch_hc_write_and_rms_norm_m(float* h_m, const float* branch_out_m,
                                           const uint16_t* inj_m, const float* next_w_norm,
                                           uint16_t* next_normed_m, uint32_t M, uint32_t D,
                                           uint32_t hc, float eps, cudaStream_t stream) {
  if (M == 0u || M > MAX_M || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_hc_write_and_rms_norm_m<<<dim3(hc, M, 1u), dim3(256u), 0, stream>>>(
      h_m, branch_out_m, inj_m, next_w_norm, next_normed_m, M, D, hc, eps);
  return cudaGetLastError();
}

}  // namespace q4spec
