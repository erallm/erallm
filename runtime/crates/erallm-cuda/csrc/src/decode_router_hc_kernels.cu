// Native Affine-8b/g64 HC4, BF16 GEMV Pair, & Parallel Router Top-K Decode Kernels (sm_89, 0 spills).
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

// ===== 0. Native Affine-8b/g64 Fused HC4 Kernels + Prefill Dequant + BF16 GEMV Pair =====

// 0a. Group-D RMSNorm -> BF16 (`h [hc, D]` f32 -> `normed_bf16 [hc * D]` bf16)
//     Grid: (hc), Block: 256 (8 warps).
__global__ __launch_bounds__(256,
                             4) void k_hc_rms_norm(const float* __restrict__ h,         // [hc * D]
                                                   const float* __restrict__ w_norm,    // [hc * D]
                                                   uint16_t* __restrict__ normed_bf16,  // [hc * D]
                                                   uint32_t D, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t base = s * D;
  __shared__ float s_w[8];

  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float v = h[base + i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_bf16[base + i] = f32_to_bf16_rn(h[base + i] * r * w_norm[base + i]);
  }
}

__device__ __forceinline__ float dot4_u8_bf16_pair(uint32_t packed_u8, uint32_t x01_bf16,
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

// 0b. Fused HC down_proj (affine-8b g64, `[R_dn, K]`, vectorized 128-bit `uint4` loads: 16 weights/lane!)
//     + optional block_inject_weight (BF16, `[hc, K]`).
//     Grid: (R_dn + (has_inj ? hc : 0)), Block: 256 (8 warps).
//     Requirements: K % 128 == 0, 16B aligned buffers.
__global__ __launch_bounds__(256, 4) void k_hc_down_inj_a8(
    const uint16_t* __restrict__ normed_bf16,  // [K]
    const uint32_t* __restrict__ w_dn_u32,     // [R_dn, K / 4]
    const uint16_t* __restrict__ sc_dn_bf16,   // [R_dn, K / 64]
    const uint16_t* __restrict__ bi_dn_bf16,   // [R_dn, K / 64]
    const uint16_t* __restrict__ w_inj_bf16,   // [hc, K] or nullptr
    uint16_t* __restrict__ mix_bf16,           // [R_dn]
    uint16_t* __restrict__ inj_bf16,           // [hc] or nullptr
    uint32_t R_dn, uint32_t K, uint32_t hc) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t n_groups = K >> 6u;  // K / 64
  const uint32_t k_vec16 = K >> 4u;   // K / 16 (512 for K=8192 -> 2 iters/thread!)

  __shared__ float s_w[8];
  float acc = 0.0f;

  if (row < R_dn) {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w_dn_u32 + static_cast<size_t>(row) * (K >> 2u));
    const uint16_t* sr = sc_dn_bf16 + static_cast<size_t>(row) * n_groups;
    const uint16_t* br = bi_dn_bf16 + static_cast<size_t>(row) * n_groups;
    const uint4* xv = reinterpret_cast<const uint4*>(normed_bf16);

    for (uint32_t vi = tid; vi < k_vec16; vi += 256u) {
      const uint32_t g = vi >> 2u;  // 4 uint4s = 64 uint8 weights = 1 affine group
      const uint4 w4 = __ldg(wv + vi);
      const float sc = bf16_to_f32(__ldg(sr + g));
      const float bi = bf16_to_f32(__ldg(br + g));
      const uint4 xa = __ldg(xv + vi * 2u);
      const uint4 xb = __ldg(xv + vi * 2u + 1u);
      acc = dot4_u8_bf16_pair(w4.x, xa.x, xa.y, sc, bi, acc);
      acc = dot4_u8_bf16_pair(w4.y, xa.z, xa.w, sc, bi, acc);
      acc = dot4_u8_bf16_pair(w4.z, xb.x, xb.y, sc, bi, acc);
      acc = dot4_u8_bf16_pair(w4.w, xb.z, xb.w, sc, bi, acc);
    }
  } else if (w_inj_bf16 != nullptr && row < R_dn + hc) {
    const uint32_t ir = row - R_dn;
    const uint16_t* wi_row = w_inj_bf16 + static_cast<size_t>(ir) * K;
    const uint32_t k_vec8 = K >> 3u;
    const uint4* wv = reinterpret_cast<const uint4*>(wi_row);
    const uint4* xv = reinterpret_cast<const uint4*>(normed_bf16);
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
  } else {
    return;
  }

  acc = warp_sum(acc);
  if (lane == 0u) s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0u) {
    const float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    const float scaled = bf16_round_f32(bf16_round_f32(dot) / static_cast<float>(hc));
    if (row < R_dn) {
      mix_bf16[row] = f32_to_bf16_rn(silu_f32(scaled));
    } else if (inj_bf16 != nullptr) {
      inj_bf16[row - R_dn] = f32_to_bf16_rn(2.0f * sigmoid_f32(scaled));
    }
  }
}

// 0c. Fused HC up_proj (affine-8b g64, `[hc*D, R_dn]`, vectorized 64-bit `uint2` loads: 1 load/row for R_dn=256!)
//     + sigmoid gate + stream mean -> `xa_f32 [D]` (& optional `xa_bf16 [D]`)
//     Grid: ((D + 3) / 4), Block: 128 (4 warps, 1 warp owns 1 output channel `d` across all `hc` streams).
__global__ __launch_bounds__(128, 4) void k_hc_up_mix_a8(
    const uint16_t* __restrict__ mix_bf16,     // [R_dn]
    const uint16_t* __restrict__ normed_bf16,  // [hc * D]
    const uint32_t* __restrict__ w_up_u32,     // [hc * D, R_dn / 4]
    const uint16_t* __restrict__ sc_up_bf16,   // [hc * D, R_dn / 64]
    const uint16_t* __restrict__ bi_up_bf16,   // [hc * D, R_dn / 64]
    float* __restrict__ xa_f32,                // [D]
    uint16_t* __restrict__ xa_bf16,            // [D] (optional, nullptr if unused)
    uint32_t D, uint32_t R_dn, uint32_t hc) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t d = blockIdx.x * 4u + warp_id;

  __shared__ float s_mix[1024];
  for (uint32_t i = tid; i < R_dn; i += 128u) {
    s_mix[i] = bf16_to_f32(mix_bf16[i]);
  }
  __syncthreads();
  if (d >= D) return;

  const uint32_t k_vec8 = R_dn >> 3u;    // R_dn / 8 (32 for R_dn=256 -> 1 iter/row!)
  const uint32_t n_groups = R_dn >> 6u;  // R_dn / 64
  float stream_sum = 0.0f;

  if (hc == 4u && k_vec8 == 32u) {
    // Specialized fast path for Qwen4 (hc=4, R_dn=256 -> 1 uint2/lane/stream):
    // Issue ALL 4 stream weight/scale/bias loads upfront before dot/reduction to maximize MLP!
    const uint32_t g = lane >> 3u;
    const uint32_t kb = lane * 8u;
    const size_t w_stride = static_cast<size_t>(D) * (R_dn >> 2u);
    const size_t sb_stride = static_cast<size_t>(D) * n_groups;
    const uint32_t* w_base = w_up_u32 + static_cast<size_t>(d) * (R_dn >> 2u);
    const uint16_t* s_base = sc_up_bf16 + static_cast<size_t>(d) * n_groups + g;
    const uint16_t* b_base = bi_up_bf16 + static_cast<size_t>(d) * n_groups + g;

    const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(w_base) + lane);
    const uint2 w1 = __ldg(reinterpret_cast<const uint2*>(w_base + w_stride) + lane);
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(w_base + 2u * w_stride) + lane);
    const uint2 w3 = __ldg(reinterpret_cast<const uint2*>(w_base + 3u * w_stride) + lane);
    const float sc0 = bf16_to_f32(__ldg(s_base)), bi0 = bf16_to_f32(__ldg(b_base));
    const float sc1 = bf16_to_f32(__ldg(s_base + sb_stride)),
                bi1 = bf16_to_f32(__ldg(b_base + sb_stride));
    const float sc2 = bf16_to_f32(__ldg(s_base + 2u * sb_stride)),
                bi2 = bf16_to_f32(__ldg(b_base + 2u * sb_stride));
    const float sc3 = bf16_to_f32(__ldg(s_base + 3u * sb_stride)),
                bi3 = bf16_to_f32(__ldg(b_base + 3u * sb_stride));

    const float m0 = s_mix[kb], m1 = s_mix[kb + 1u], m2 = s_mix[kb + 2u], m3 = s_mix[kb + 3u];
    const float m4 = s_mix[kb + 4u], m5 = s_mix[kb + 5u], m6 = s_mix[kb + 6u], m7 = s_mix[kb + 7u];
    auto dot8 = [&](uint2 w2v, float sc, float bi) -> float {
      float dt = 0.0f;
      dt = fmaf(fmaf(static_cast<float>(w2v.x & 0xFFu), sc, bi), m0, dt);
      dt = fmaf(fmaf(static_cast<float>((w2v.x >> 8u) & 0xFFu), sc, bi), m1, dt);
      dt = fmaf(fmaf(static_cast<float>((w2v.x >> 16u) & 0xFFu), sc, bi), m2, dt);
      dt = fmaf(fmaf(static_cast<float>(w2v.x >> 24u), sc, bi), m3, dt);
      dt = fmaf(fmaf(static_cast<float>(w2v.y & 0xFFu), sc, bi), m4, dt);
      dt = fmaf(fmaf(static_cast<float>((w2v.y >> 8u) & 0xFFu), sc, bi), m5, dt);
      dt = fmaf(fmaf(static_cast<float>((w2v.y >> 16u) & 0xFFu), sc, bi), m6, dt);
      dt = fmaf(fmaf(static_cast<float>(w2v.y >> 24u), sc, bi), m7, dt);
      return warp_sum(dt);
    };
    const float d0 = dot8(w0, sc0, bi0);
    const float d1 = dot8(w1, sc1, bi1);
    const float d2 = dot8(w2, sc2, bi2);
    const float d3 = dot8(w3, sc3, bi3);
    if (lane == 0u) {
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d0))) *
                                   bf16_to_f32(normed_bf16[d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d1))) *
                                   bf16_to_f32(normed_bf16[D + d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d2))) *
                                   bf16_to_f32(normed_bf16[2u * D + d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d3))) *
                                   bf16_to_f32(normed_bf16[3u * D + d]));
    }
  } else {
    for (uint32_t s = 0u; s < hc; ++s) {
      const uint32_t row = s * D + d;
      const uint2* wv =
          reinterpret_cast<const uint2*>(w_up_u32 + static_cast<size_t>(row) * (R_dn >> 2u));
      const uint16_t* sr = sc_up_bf16 + static_cast<size_t>(row) * n_groups;
      const uint16_t* br = bi_up_bf16 + static_cast<size_t>(row) * n_groups;
      float dot = 0.0f;
      for (uint32_t vi = lane; vi < k_vec8; vi += 32u) {
        const uint32_t g = vi >> 3u;  // 8 uint2s = 64 weights = 1 group
        const uint2 w2 = __ldg(wv + vi);
        const float sc = bf16_to_f32(__ldg(sr + g));
        const float bi = bf16_to_f32(__ldg(br + g));
        const uint32_t kb = vi * 8u;
        dot = fmaf(fmaf(static_cast<float>(w2.x & 0xFFu), sc, bi), s_mix[kb], dot);
        dot = fmaf(fmaf(static_cast<float>((w2.x >> 8u) & 0xFFu), sc, bi), s_mix[kb + 1u], dot);
        dot = fmaf(fmaf(static_cast<float>((w2.x >> 16u) & 0xFFu), sc, bi), s_mix[kb + 2u], dot);
        dot = fmaf(fmaf(static_cast<float>(w2.x >> 24u), sc, bi), s_mix[kb + 3u], dot);
        dot = fmaf(fmaf(static_cast<float>(w2.y & 0xFFu), sc, bi), s_mix[kb + 4u], dot);
        dot = fmaf(fmaf(static_cast<float>((w2.y >> 8u) & 0xFFu), sc, bi), s_mix[kb + 5u], dot);
        dot = fmaf(fmaf(static_cast<float>((w2.y >> 16u) & 0xFFu), sc, bi), s_mix[kb + 6u], dot);
        dot = fmaf(fmaf(static_cast<float>(w2.y >> 24u), sc, bi), s_mix[kb + 7u], dot);
      }
      dot = warp_sum(dot);
      if (lane == 0u) {
        const float mg = bf16_round_f32(sigmoid_f32(bf16_round_f32(dot)));
        const float nrm = bf16_to_f32(normed_bf16[row]);
        stream_sum += bf16_round_f32(mg * nrm);
      }
    }
  }

  if (lane == 0u) {
    const uint16_t out_b = f32_to_bf16_rn(stream_sum / static_cast<float>(hc));
    xa_f32[d] = bf16_to_f32(out_b);
    if (xa_bf16 != nullptr) xa_bf16[d] = out_b;
  }
}

// 0g. Fused BF16 Prefill HC4 helpers (`[T, hc*D]` BF16 -> halves H DRAM traffic 64MB -> 32MB!)
__global__ __launch_bounds__(256, 4) void k_hc_rms_norm_bf16_2d(
    const uint16_t* __restrict__ h_bf16,  // [T, hc * D]
    const float* __restrict__ w_norm,     // [hc * D]
    uint16_t* __restrict__ normed_bf16,   // [T, hc * D]
    uint32_t T, uint32_t D, uint32_t hc, float eps) {
  const uint32_t g = blockIdx.x;
  if (g >= T * hc) return;
  const uint32_t t = g / hc;
  const uint32_t s = g - t * hc;
  const uint32_t tid = threadIdx.x;
  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const uint32_t w_base = s * D;
  __shared__ float s_w[8];

  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float v = bf16_to_f32(h_bf16[row_base + i]);
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_bf16[row_base + i] =
        f32_to_bf16_rn(bf16_to_f32(h_bf16[row_base + i]) * r * w_norm[w_base + i]);
  }
}

__global__ __launch_bounds__(256, 4) void k_hc_mix_mean_bf16_2d(
    const uint16_t* __restrict__ up_bf16,      // [T, hc * D]
    const uint16_t* __restrict__ normed_bf16,  // [T, hc * D]
    uint16_t* __restrict__ mixed_bf16,         // [T, D]
    float* __restrict__ mixed_f32,             // [T, D]
    uint32_t T, uint32_t D, uint32_t hc) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= T * D) return;
  const uint32_t t = idx / D;
  const uint32_t d = idx - t * D;
  const size_t t_base = static_cast<size_t>(t) * hc * D + d;
  float acc = 0.0f;
  for (uint32_t s = 0u; s < hc; ++s) {
    const size_t p = t_base + static_cast<size_t>(s) * D;
    const float mg = bf16_round_f32(sigmoid_f32(bf16_to_f32(up_bf16[p])));
    acc += bf16_round_f32(mg * bf16_to_f32(normed_bf16[p]));
  }
  const uint16_t ob = f32_to_bf16_rn(acc / static_cast<float>(hc));
  mixed_bf16[idx] = ob;
  mixed_f32[idx] = bf16_to_f32(ob);
}

__global__ __launch_bounds__(256, 4) void k_hc_write_bf16_2d(
    uint16_t* __restrict__ h_bf16,          // [T, hc * D] updated in-place
    const float* __restrict__ branch_f32,   // [T, D]
    const uint16_t* __restrict__ inj_bf16,  // [T, hc]
    uint32_t T, uint32_t D, uint32_t hc) {
  const uint32_t H = hc * D;
  const size_t total = static_cast<size_t>(T) * H;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / H);
  const uint32_t rem = static_cast<uint32_t>(idx - static_cast<size_t>(t) * H);
  const uint32_t s = rem / D;
  const uint32_t d = rem - s * D;
  const float b = bf16_round_f32(branch_f32[static_cast<size_t>(t) * D + d]);
  const float inj = bf16_to_f32(inj_bf16[static_cast<size_t>(t) * hc + s]);
  const float term = bf16_round_f32(b * inj);
  h_bf16[idx] = f32_to_bf16_rn(bf16_to_f32(h_bf16[idx]) + term);
}

// 0d-2. Fused HC write + NEXT HC RMSNorm (`h_out` + `normed_next_bf16` in ONE pass, -79 launches/token!).
//       Grid: (hc), Block: 256 (8 warps). Bit-identical to `k_hc_write` + `k_hc_rms_norm`.
__global__ __launch_bounds__(256, 4) void k_hc_write_and_rms_norm(
    const float* __restrict__ h_in, const float* __restrict__ branch,
    const uint16_t* __restrict__ inj_bf16, const float* __restrict__ w_norm_next,
    float* __restrict__ h_out, uint16_t* __restrict__ normed_next_bf16, uint32_t D, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t base = s * D;
  const float inj = bf16_to_f32(inj_bf16[s]);
  __shared__ float s_w[8];

  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float b = bf16_round_f32(branch[i]);
    const float term = bf16_round_f32(b * inj);
    const float v = bf16_round_f32(bf16_round_f32(h_in[base + i]) + term);
    h_out[base + i] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_next_bf16[base + i] = f32_to_bf16_rn(h_out[base + i] * r * w_norm_next[base + i]);
  }
}

// 0d-3. GPU Embed BF16 -> HC4 FP32 Repeat + Optional Layer-0 HC RMSNorm (cuts H2D 32 KiB -> 4 KiB!).
//       Grid: (hc), Block: 256.
__global__ __launch_bounds__(256, 4) void k_embed_repeat_hc_and_rms_norm(
    const uint16_t* __restrict__ emb_bf16,
    const float* __restrict__ w_norm_l0,  // nullable: skip RMSNorm if null
    float* __restrict__ h_out,
    uint16_t* __restrict__ normed_l0_bf16,  // nullable if w_norm_l0 is null
    uint32_t D, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t base = s * D;
  __shared__ float s_w[8];

  float sq = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float v = bf16_to_f32(emb_bf16[i]);
    h_out[base + i] = v;
    sq = fmaf(v, v, sq);
  }
  if (w_norm_l0 == nullptr || normed_l0_bf16 == nullptr) return;
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_l0_bf16[base + i] = f32_to_bf16_rn(bf16_to_f32(emb_bf16[i]) * r * w_norm_l0[base + i]);
  }
}

// 0d. Fused HC write: `h_out[s*D + d] = bf16(bf16(h_in[s*D + d]) + bf16(bf16(branch[d]) * inj[s]))`
//     Grid: ((hc * D + 255) / 256), Block: 256.
__global__ __launch_bounds__(256, 4) void k_hc_write(const float* __restrict__ h_in,
                                                     const float* __restrict__ branch,
                                                     const uint16_t* __restrict__ inj_bf16,
                                                     float* __restrict__ h_out, uint32_t D,
                                                     uint32_t hc) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  const uint32_t H = hc * D;
  if (idx >= H) return;
  const uint32_t s = idx / D;
  const uint32_t d = idx - s * D;
  const float b = bf16_round_f32(branch[d]);
  const float inj = bf16_to_f32(inj_bf16[s]);
  const float term = bf16_round_f32(b * inj);
  h_out[idx] = bf16_round_f32(bf16_round_f32(h_in[idx]) + term);
}

// 0e. Fast affine-8b/g64 -> BF16 dequantizer for prefill HC4 Tensor Core GEMM (reusable 4 MB scratch)
//     Grid: ((R * (K / 4) + 255) / 256), Block: 256 (1 thread unpacks 1 uint32 = 4 BF16s via uint2 store).
__global__ __launch_bounds__(256, 4) void k_dequant_affine8_bf16(
    const uint32_t* __restrict__ w_u32,    // [R, K / 4]
    const uint16_t* __restrict__ sc_bf16,  // [R, K / 64]
    const uint16_t* __restrict__ bi_bf16,  // [R, K / 64]
    uint16_t* __restrict__ out_bf16,       // [R, K]
    uint32_t R, uint32_t K) {
  const uint32_t k_words = K >> 2u;
  const uint32_t total_w = R * k_words;
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= total_w) return;
  const uint32_t n_groups = K >> 6u;
  const uint32_t r = idx / k_words;
  const uint32_t wi = idx - r * k_words;
  const uint32_t g = wi >> 4u;
  const uint32_t packed = __ldg(w_u32 + idx);
  const float sc = bf16_to_f32(__ldg(sc_bf16 + static_cast<size_t>(r) * n_groups + g));
  const float bi = bf16_to_f32(__ldg(bi_bf16 + static_cast<size_t>(r) * n_groups + g));
  const uint16_t b0 = f32_to_bf16_rn(fmaf(static_cast<float>(packed & 0xFFu), sc, bi));
  const uint16_t b1 = f32_to_bf16_rn(fmaf(static_cast<float>((packed >> 8u) & 0xFFu), sc, bi));
  const uint16_t b2 = f32_to_bf16_rn(fmaf(static_cast<float>((packed >> 16u) & 0xFFu), sc, bi));
  const uint16_t b3 = f32_to_bf16_rn(fmaf(static_cast<float>(packed >> 24u), sc, bi));
  uint2 out2;
  out2.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
  out2.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u);
  reinterpret_cast<uint2*>(out_bf16)[idx] = out2;
}

// 0f. Fused vectorized BF16 GEMV pair (1 CTA of 128 threads per row across W1[N1, K] & W2[N2, K]).
//     Used for: (a) MoE router [256, 2048] + shared_gate [1, 2048], (b) GDN in_proj_a [32, 2048] + in_proj_b [32, 2048].
//     Requirements: K % 8 == 0.
__global__ __launch_bounds__(128, 4) void k_bf16_gemv_pair(
    const uint16_t* __restrict__ x_bf16,   // [K]
    const uint16_t* __restrict__ w1_bf16,  // [N1, K]
    const uint16_t* __restrict__ w2_bf16,  // [N2, K] (may be nullptr if N2 == 0)
    float* __restrict__ y1_f32,            // [N1]
    float* __restrict__ y2_f32,            // [N2] (may be nullptr if N2 == 0)
    uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16, bool round_y2_bf16) {
  const uint32_t r = blockIdx.x;
  if (r >= N1 + N2) return;
  // Multi-row verify: grid row y = token (stride K / N1 / N2); M = 1 decode launches y = 0 only.
  x_bf16 += static_cast<size_t>(blockIdx.y) * K;
  y1_f32 += static_cast<size_t>(blockIdx.y) * N1;
  if (y2_f32 != nullptr) y2_f32 += static_cast<size_t>(blockIdx.y) * N2;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const bool is_first = (r < N1);
  const uint16_t* w_row = is_first ? (w1_bf16 + static_cast<size_t>(r) * K)
                                   : (w2_bf16 + static_cast<size_t>(r - N1) * K);

  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
  const uint32_t k_vec8 = K >> 3u;

  __shared__ float s_w[4];
  float acc = 0.0f;
  for (uint32_t vi = tid; vi < k_vec8; vi += 128u) {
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
    const float res = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    if (is_first) {
      y1_f32[r] = round_y1_bf16 ? bf16_round_f32(res) : res;
    } else if (y2_f32 != nullptr) {
      y2_f32[r - N1] = round_y2_bf16 ? bf16_round_f32(res) : res;
    }
  }
}

// ===== 7. Parallel Fused MoE Router Softmax + Top-K + Shared-Expert Slot Appender =====
//    Grid: (M rows), Block: 256 (NE <= 256, topk <= 16). All 256 threads run a warp-reduce argmax per top-K pick.
__global__ __launch_bounds__(256, 1) void k_router_topk_plus_shared(
    const float* __restrict__ router_logits, const float* __restrict__ sh_gate_logit,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, uint32_t ne, uint32_t topk,
    bool norm_topk_prob) {
  router_logits +=
      static_cast<size_t>(blockIdx.x) * ne;  // multi-row verify: block x = token (M = 1: 0)
  sh_gate_logit += blockIdx.x;
  topk_ids += static_cast<size_t>(blockIdx.x) * (topk + 1u);
  topk_weights += static_cast<size_t>(blockIdx.x) * (topk + 1u);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  __shared__ float s_w[8];
  __shared__ uint32_t s_wi[8];
  __shared__ float s_gmx;
  __shared__ float s_inv_tot;
  __shared__ uint32_t s_win_idx;
  __shared__ float s_wsum;

  const float logit = (tid < ne) ? router_logits[tid] : -1e38f;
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
      topk_ids[k] = static_cast<int32_t>(gi);
      topk_weights[k] = gv;
      s_wsum += gv;
    }
    __syncthreads();
    if (tid == s_win_idx) {
      p_val = -1.0f;
    }
  }

  if (tid == 0u) {
    const float w_sum = s_wsum;
    const float inv_w = (norm_topk_prob && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
      topk_weights[k] = bf16_round_f32(topk_weights[k] * inv_w);
    }
    topk_ids[topk] = static_cast<int32_t>(ne);
    topk_weights[topk] = sigmoid_f32(sh_gate_logit[0]);
  }
}

// ===== Pure-CUDA C++17 Launch Wrappers =====
cudaError_t launch_hc_rms_norm(const float* h, const float* w_norm, uint16_t* normed_bf16,
                               uint32_t D, uint32_t hc, float eps, cudaStream_t stream) {
  if (D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_hc_rms_norm<<<dim3(hc), dim3(256u), 0, stream>>>(h, w_norm, normed_bf16, D, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_forward_a8(const float* h, const float* w_norm, const uint32_t* w_dn_u32,
                                 const uint16_t* sc_dn_bf16, const uint16_t* bi_dn_bf16,
                                 const uint32_t* w_up_u32, const uint16_t* sc_up_bf16,
                                 const uint16_t* bi_up_bf16, const uint16_t* w_inj_bf16,
                                 uint16_t* normed_bf16, uint16_t* mix_bf16, uint16_t* inj_bf16,
                                 float* xa_f32, uint16_t* xa_bf16, uint32_t D, uint32_t R_dn,
                                 uint32_t hc, float eps, cudaStream_t stream) {
  const uint32_t K = hc * D;
  const bool has_inj = (w_inj_bf16 != nullptr && inj_bf16 != nullptr);
  if (K == 0u || (K % 128u) != 0u || R_dn == 0u || (R_dn % 64u) != 0u || R_dn > 1024u) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(normed_bf16) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(w_dn_u32) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(w_up_u32) & 7u) != 0u ||
      (has_inj && (reinterpret_cast<uintptr_t>(w_inj_bf16) & 15u) != 0u)) {
    return cudaErrorInvalidValue;
  }

  k_hc_rms_norm<<<dim3(hc), dim3(256u), 0, stream>>>(h, w_norm, normed_bf16, D, eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const uint32_t grd_dn = R_dn + (has_inj ? hc : 0u);
  k_hc_down_inj_a8<<<dim3(grd_dn), dim3(256u), 0, stream>>>(
      normed_bf16, w_dn_u32, sc_dn_bf16, bi_dn_bf16, has_inj ? w_inj_bf16 : nullptr, mix_bf16,
      has_inj ? inj_bf16 : nullptr, R_dn, K, hc);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_hc_up_mix_a8<<<dim3((D + 3u) / 4u), dim3(128u), 0, stream>>>(
      mix_bf16, normed_bf16, w_up_u32, sc_up_bf16, bi_up_bf16, xa_f32, xa_bf16, D, R_dn, hc);
  return cudaGetLastError();
}

cudaError_t launch_hc_down_up_a8(const uint32_t* w_dn_u32, const uint16_t* sc_dn_bf16,
                                 const uint16_t* bi_dn_bf16, const uint32_t* w_up_u32,
                                 const uint16_t* sc_up_bf16, const uint16_t* bi_up_bf16,
                                 const uint16_t* w_inj_bf16, const uint16_t* normed_bf16,
                                 uint16_t* mix_bf16, uint16_t* inj_bf16, float* xa_f32,
                                 uint16_t* xa_bf16, uint32_t D, uint32_t R_dn, uint32_t hc,
                                 cudaStream_t stream) {
  const uint32_t K = hc * D;
  const bool has_inj = (w_inj_bf16 != nullptr && inj_bf16 != nullptr);
  if (K == 0u || (K % 128u) != 0u || R_dn == 0u || (R_dn % 64u) != 0u || R_dn > 1024u) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(normed_bf16) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(w_dn_u32) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(w_up_u32) & 7u) != 0u ||
      (has_inj && (reinterpret_cast<uintptr_t>(w_inj_bf16) & 15u) != 0u)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t grd_dn = R_dn + (has_inj ? hc : 0u);
  k_hc_down_inj_a8<<<dim3(grd_dn), dim3(256u), 0, stream>>>(
      normed_bf16, w_dn_u32, sc_dn_bf16, bi_dn_bf16, has_inj ? w_inj_bf16 : nullptr, mix_bf16,
      has_inj ? inj_bf16 : nullptr, R_dn, K, hc);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_hc_up_mix_a8<<<dim3((D + 3u) / 4u), dim3(128u), 0, stream>>>(
      mix_bf16, normed_bf16, w_up_u32, sc_up_bf16, bi_up_bf16, xa_f32, xa_bf16, D, R_dn, hc);
  return cudaGetLastError();
}

cudaError_t launch_hc_write_and_rms_norm(const float* h_in, const float* branch,
                                         const uint16_t* inj_bf16, const float* w_norm_next,
                                         float* h_out, uint16_t* normed_next_bf16, uint32_t D,
                                         uint32_t hc, float eps, cudaStream_t stream) {
  if (D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_hc_write_and_rms_norm<<<dim3(hc), dim3(256u), 0, stream>>>(h_in, branch, inj_bf16, w_norm_next,
                                                               h_out, normed_next_bf16, D, eps);
  return cudaGetLastError();
}

cudaError_t launch_embed_repeat_hc_and_rms_norm(const uint16_t* emb_bf16, const float* w_norm_l0,
                                                float* h_out, uint16_t* normed_l0_bf16, uint32_t D,
                                                uint32_t hc, float eps, cudaStream_t stream) {
  if (D == 0u || hc == 0u) return cudaErrorInvalidValue;
  k_embed_repeat_hc_and_rms_norm<<<dim3(hc), dim3(256u), 0, stream>>>(emb_bf16, w_norm_l0, h_out,
                                                                      normed_l0_bf16, D, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_write(const float* h_in, const float* branch, const uint16_t* inj_bf16,
                            float* h_out, uint32_t D, uint32_t hc, cudaStream_t stream) {
  const uint32_t H = hc * D;
  if (H == 0u) return cudaErrorInvalidValue;
  k_hc_write<<<dim3((H + 255u) / 256u), dim3(256u), 0, stream>>>(h_in, branch, inj_bf16, h_out, D,
                                                                 hc);
  return cudaGetLastError();
}

cudaError_t launch_dequant_affine8_bf16(const uint32_t* w_u32, const uint16_t* sc_bf16,
                                        const uint16_t* bi_bf16, uint16_t* out_bf16, uint32_t R,
                                        uint32_t K, cudaStream_t stream) {
  if (R == 0u || K == 0u || (K % 64u) != 0u) return cudaErrorInvalidValue;
  const uint64_t total_w64 = static_cast<uint64_t>(R) * (K >> 2u);
  if (total_w64 == 0u || total_w64 > (0xFFFFFFFFull - 255ull)) return cudaErrorInvalidValue;
  const uint32_t total_w = static_cast<uint32_t>(total_w64);
  k_dequant_affine8_bf16<<<dim3((total_w + 255u) / 256u), dim3(256u), 0, stream>>>(
      w_u32, sc_bf16, bi_bf16, out_bf16, R, K);
  return cudaGetLastError();
}

cudaError_t launch_bf16_gemv_pair(const uint16_t* x_bf16, const uint16_t* w1_bf16,
                                  const uint16_t* w2_bf16, float* y1_f32, float* y2_f32,
                                  uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                  bool round_y2_bf16, cudaStream_t stream) {
  return launch_bf16_gemv_pair_m(x_bf16, w1_bf16, w2_bf16, y1_f32, y2_f32, 1u, N1, N2, K,
                                 round_y1_bf16, round_y2_bf16, stream);
}

// M rows (x [M, K], y1 [M, N1], y2 [M, N2]): bit-identical per row to the M = 1 launch.
cudaError_t launch_bf16_gemv_pair_m(const uint16_t* x_bf16_m, const uint16_t* w1_bf16,
                                    const uint16_t* w2_bf16, float* y1_m, float* y2_m, uint32_t M,
                                    uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                    bool round_y2_bf16, cudaStream_t stream) {
  if (N1 == 0u || K == 0u || (K & 7u) != 0u || M == 0u || M > 65535u) return cudaErrorInvalidValue;
  k_bf16_gemv_pair<<<dim3(N1 + N2, M), dim3(128u), 0, stream>>>(
      x_bf16_m, w1_bf16, (N2 > 0u) ? w2_bf16 : nullptr, y1_m, (N2 > 0u) ? y2_m : nullptr, N1, N2, K,
      round_y1_bf16, round_y2_bf16);
  return cudaGetLastError();
}

cudaError_t launch_router_gemv_topk_shared(const uint16_t* x, const uint16_t* w_rtr,
                                           const uint16_t* w_sg, float* rtr_logits, float* sh_logit,
                                           int32_t* ids, float* wts, uint32_t K, uint32_t ne,
                                           uint32_t topk, bool norm, cudaStream_t stream) {
  return launch_router_gemv_topk_shared_m(x, w_rtr, w_sg, rtr_logits, sh_logit, ids, wts, 1u, K, ne,
                                          topk, norm, stream);
}

// M rows (x [M, K], logits [M, ne], sh [M], ids / wts [M, topk + 1]): bit-identical per row to the M = 1 launch.
cudaError_t launch_router_gemv_topk_shared_m(const uint16_t* x_bf16_m, const uint16_t* w_rtr_bf16,
                                             const uint16_t* w_sg_bf16, float* rtr_logits_m,
                                             float* sh_logit_m, int32_t* topk_ids_m,
                                             float* topk_wts_m, uint32_t M, uint32_t K, uint32_t ne,
                                             uint32_t topk, bool norm_topk_prob,
                                             cudaStream_t stream) {
  if ((K & 7u) != 0u || ne == 0u || ne > 256u || topk == 0u || topk > ne || M == 0u || M > 65535u) {
    return cudaErrorInvalidValue;
  }
  k_bf16_gemv_pair<<<dim3(ne + 1u, M), dim3(128u), 0, stream>>>(
      x_bf16_m, w_rtr_bf16, w_sg_bf16, rtr_logits_m, sh_logit_m, ne, 1u, K, true, true);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_router_topk_plus_shared<<<dim3(M), dim3(256u), 0, stream>>>(
      rtr_logits_m, sh_logit_m, topk_ids_m, topk_wts_m, ne, topk, norm_topk_prob);
  return cudaGetLastError();
}

// Router softmax + top-K + shared slot only (logits already computed); the same kernel launch as above.
cudaError_t launch_router_topk_plus_shared_m(const float* rtr_logits_m, const float* sh_logit_m,
                                             int32_t* topk_ids_m, float* topk_wts_m, uint32_t M,
                                             uint32_t ne, uint32_t topk, bool norm_topk_prob,
                                             cudaStream_t stream) {
  if (ne == 0u || ne > 256u || topk == 0u || topk > ne || M == 0u || M > 65535u) {
    return cudaErrorInvalidValue;
  }
  k_router_topk_plus_shared<<<dim3(M), dim3(256u), 0, stream>>>(
      rtr_logits_m, sh_logit_m, topk_ids_m, topk_wts_m, ne, topk, norm_topk_prob);
  return cudaGetLastError();
}

cudaError_t launch_hc_rms_norm_bf16_2d(const uint16_t* h_bf16, const float* w_norm,
                                       uint16_t* normed_bf16, uint32_t T, uint32_t D, uint32_t hc,
                                       float eps, cudaStream_t stream) {
  if (T == 0u || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  const uint64_t thc64 = static_cast<uint64_t>(T) * hc;
  if (thc64 > 0xFFFFFFFFull) return cudaErrorInvalidValue;
  k_hc_rms_norm_bf16_2d<<<dim3(static_cast<uint32_t>(thc64)), dim3(256u), 0, stream>>>(
      h_bf16, w_norm, normed_bf16, T, D, hc, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_mix_mean_bf16_2d(const uint16_t* up_bf16, const uint16_t* normed_bf16,
                                       uint16_t* mixed_bf16, float* mixed_f32, uint32_t T,
                                       uint32_t D, uint32_t hc, cudaStream_t stream) {
  if (T == 0u || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  const uint64_t total64 = static_cast<uint64_t>(T) * D;
  if (total64 > (0xFFFFFFFFull - 255ull)) return cudaErrorInvalidValue;
  const uint32_t total = static_cast<uint32_t>(total64);
  k_hc_mix_mean_bf16_2d<<<dim3((total + 255u) / 256u), dim3(256u), 0, stream>>>(
      up_bf16, normed_bf16, mixed_bf16, mixed_f32, T, D, hc);
  return cudaGetLastError();
}

cudaError_t launch_hc_write_bf16_2d(uint16_t* h_bf16, const float* branch_f32,
                                    const uint16_t* inj_bf16, uint32_t T, uint32_t D, uint32_t hc,
                                    cudaStream_t stream) {
  if (T == 0u || D == 0u || hc == 0u) return cudaErrorInvalidValue;
  const size_t total = static_cast<size_t>(T) * static_cast<size_t>(hc * D);
  k_hc_write_bf16_2d<<<dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256u), 0, stream>>>(
      h_bf16, branch_f32, inj_bf16, T, D, hc);
  return cudaGetLastError();
}

}  // namespace q4dec
