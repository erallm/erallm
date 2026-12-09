// CUDA Wave 5B Part B: zero-extra-launch Split-K HC4 decode / verify (`ERALLM_CUDA_WAVE5_HC_SPLITK=1`).
//   k_hc_down_inj_a8_sk : grid (hc_lr + inj_rows, S_k = 4, M), 64 threads; one CTA owns one (row, split,
//                         token) and stores its 2-warp partial to `hc_dn_partials` (no atomics / fences /
//                         counters). Inject rows (BF16, 2x the bytes) take blockIdx.x < hc.
//   k_hc_up_mix_a8_sk   : grid (D / 4, M), 128 threads; folds the 4 partials per row in the s_mix
//                         prologue ((p0 + p1) + (p2 + p3)), CTA 0 also finalizes the inject gates, then
//                         the exact `k_hc_up_mix_a8` warp-per-channel up / sigmoid / stream mean.
//   k_hc_write_and_rms_norm_w5 : grid (hc, M), 256 threads; register-cached write + Group-D RMSNorm.
// Every token runs the same code with the same split / lane mapping, so M = 1 and M = 2..6 are 0-ULP
// identical per row. Weights stream with `ld.global.cs` so HC4 weights do not thrash L2.
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "wave5_decode.cuh"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
// clang-format on

namespace w5 {
using namespace q4math;

namespace {

__device__ __forceinline__ float dot4_u8_bf16_pair_sk(uint32_t packed_u8, uint32_t x01_bf16,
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

// Baseline scaled value `bf16_round(bf16_round(dot) / hc)` from the fixed-order fold of 4 partials.
__device__ __forceinline__ float hc_sk_scaled(const float* __restrict__ p4, uint32_t hc) {
  const float4 p = *reinterpret_cast<const float4*>(p4);
  return bf16_round_f32(bf16_round_f32(hc_sk_fold4(p.x, p.y, p.z, p.w)) / static_cast<float>(hc));
}

__global__ __launch_bounds__(64, 16) void k_hc_down_inj_a8_sk(
    const uint16_t* __restrict__ normed_m,    // [M, K] BF16
    const uint32_t* __restrict__ w_dn_u32,    // [hc_lr, K / 4]
    const uint16_t* __restrict__ sc_dn_bf16,  // [hc_lr, K / 64]
    const uint16_t* __restrict__ bi_dn_bf16,  // [hc_lr, K / 64]
    const uint16_t* __restrict__ w_inj_bf16,  // [hc, K] or nullptr
    float* __restrict__ partials,             // [M, hc_lr + hc, 4]
    uint32_t K, uint32_t hc_lr, uint32_t hc) {
  const uint32_t split = blockIdx.y;
  const uint32_t t = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const HcSkRow r = hc_sk_map_block(blockIdx.x, w_inj_bf16 != nullptr, hc_lr, hc);
  const uint32_t kc = K >> 2u;  // columns per split (multiple of 64)
  const uint32_t k0 = split * kc;
  const uint16_t* xrow = normed_m + static_cast<size_t>(t) * K + k0;

  __shared__ float s_w[2];
  float acc = 0.0f;
  if (!r.inj) {
    const uint32_t n_groups = K >> 6u;
    const uint4* wv = reinterpret_cast<const uint4*>(
        w_dn_u32 + static_cast<size_t>(r.row) * (K >> 2u) + (k0 >> 2u));
    const uint16_t* sr = sc_dn_bf16 + static_cast<size_t>(r.row) * n_groups + (k0 >> 6u);
    const uint16_t* br = bi_dn_bf16 + static_cast<size_t>(r.row) * n_groups + (k0 >> 6u);
    const uint4* xv = reinterpret_cast<const uint4*>(xrow);
    for (uint32_t vi = tid; vi < (kc >> 4u); vi += kHcSkBlock) {
      const uint32_t g = vi >> 2u;
      const uint4 w4 = __ldcs(wv + vi);
      const float sc = bf16_to_f32(__ldcs(sr + g));
      const float bi = bf16_to_f32(__ldcs(br + g));
      const uint4 xa = __ldg(xv + vi * 2u);
      const uint4 xb = __ldg(xv + vi * 2u + 1u);
      acc = dot4_u8_bf16_pair_sk(w4.x, xa.x, xa.y, sc, bi, acc);
      acc = dot4_u8_bf16_pair_sk(w4.y, xa.z, xa.w, sc, bi, acc);
      acc = dot4_u8_bf16_pair_sk(w4.z, xb.x, xb.y, sc, bi, acc);
      acc = dot4_u8_bf16_pair_sk(w4.w, xb.z, xb.w, sc, bi, acc);
    }
  } else {
    const uint4* wv =
        reinterpret_cast<const uint4*>(w_inj_bf16 + static_cast<size_t>(r.row - hc_lr) * K + k0);
    const uint4* xv = reinterpret_cast<const uint4*>(xrow);
    for (uint32_t vi = tid; vi < (kc >> 3u); vi += kHcSkBlock) {
      const uint4 w4 = __ldcs(wv + vi);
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
  }
  acc = warp_sum(acc);
  if (lane == 0u) s_w[tid >> 5u] = acc;
  __syncthreads();
  if (tid == 0u)
    partials[hc_partial_index(t, hc_sk_n_rows(hc_lr, hc), r.row, split)] = s_w[0] + s_w[1];
}

__global__ __launch_bounds__(128, 8) void k_hc_up_mix_a8_sk(
    const float* __restrict__ partials,       // [M, hc_lr + hc, 4]
    const uint16_t* __restrict__ normed_m,    // [M, hc * D] BF16
    const uint32_t* __restrict__ w_up_u32,    // [hc * D, hc_lr / 4]
    const uint16_t* __restrict__ sc_up_bf16,  // [hc * D, hc_lr / 64]
    const uint16_t* __restrict__ bi_up_bf16,  // [hc * D, hc_lr / 64]
    float* __restrict__ xa_f32_m,             // [M, D]
    uint16_t* __restrict__ xa_bf16_m,         // [M, D] or nullptr
    uint16_t* __restrict__ inj_m,             // [M, hc] or nullptr
    uint32_t D, uint32_t hc_lr, uint32_t hc) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t t = blockIdx.y;
  const uint32_t d = blockIdx.x * 4u + warp_id;
  const size_t H = static_cast<size_t>(hc) * D;
  const float* pt = partials + hc_partial_index(t, hc_sk_n_rows(hc_lr, hc), 0u, 0u);
  const uint16_t* normed = normed_m + static_cast<size_t>(t) * H;

  __shared__ float s_mix[1024];
  for (uint32_t i = tid; i < hc_lr; i += 128u) {
    s_mix[i] = bf16_to_f32(f32_to_bf16_rn(silu_f32(hc_sk_scaled(pt + i * kHcSplitK, hc))));
  }
  if (blockIdx.x == 0u && inj_m != nullptr && tid < hc) {
    const float scaled = hc_sk_scaled(pt + (hc_lr + tid) * kHcSplitK, hc);
    inj_m[static_cast<size_t>(t) * hc + tid] = f32_to_bf16_rn(2.0f * sigmoid_f32(scaled));
  }
  __syncthreads();
  if (d >= D) return;

  const uint32_t k_vec8 = hc_lr >> 3u;
  const uint32_t n_groups = hc_lr >> 6u;
  float stream_sum = 0.0f;
  if (hc == 4u && k_vec8 == 32u) {
    // hc = 4, hc_lr = 256: all 4 stream loads issued up front (exact `k_hc_up_mix_a8` fast path).
    const uint32_t g = lane >> 3u;
    const uint32_t kb = lane * 8u;
    const size_t w_stride = static_cast<size_t>(D) * (hc_lr >> 2u);
    const size_t sb_stride = static_cast<size_t>(D) * n_groups;
    const uint32_t* w_base = w_up_u32 + static_cast<size_t>(d) * (hc_lr >> 2u);
    const uint16_t* s_base = sc_up_bf16 + static_cast<size_t>(d) * n_groups + g;
    const uint16_t* b_base = bi_up_bf16 + static_cast<size_t>(d) * n_groups + g;
    const uint2 w0 = __ldcs(reinterpret_cast<const uint2*>(w_base) + lane);
    const uint2 w1 = __ldcs(reinterpret_cast<const uint2*>(w_base + w_stride) + lane);
    const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(w_base + 2u * w_stride) + lane);
    const uint2 w3 = __ldcs(reinterpret_cast<const uint2*>(w_base + 3u * w_stride) + lane);
    const float sc0 = bf16_to_f32(__ldcs(s_base)), bi0 = bf16_to_f32(__ldcs(b_base));
    const float sc1 = bf16_to_f32(__ldcs(s_base + sb_stride)),
                bi1 = bf16_to_f32(__ldcs(b_base + sb_stride));
    const float sc2 = bf16_to_f32(__ldcs(s_base + 2u * sb_stride)),
                bi2 = bf16_to_f32(__ldcs(b_base + 2u * sb_stride));
    const float sc3 = bf16_to_f32(__ldcs(s_base + 3u * sb_stride)),
                bi3 = bf16_to_f32(__ldcs(b_base + 3u * sb_stride));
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
      stream_sum +=
          bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d0))) * bf16_to_f32(normed[d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d1))) *
                                   bf16_to_f32(normed[D + d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d2))) *
                                   bf16_to_f32(normed[2u * D + d]));
      stream_sum += bf16_round_f32(bf16_round_f32(sigmoid_f32(bf16_round_f32(d3))) *
                                   bf16_to_f32(normed[3u * D + d]));
    }
  } else {
    for (uint32_t s = 0u; s < hc; ++s) {
      const size_t row = static_cast<size_t>(s) * D + d;
      const uint2* wv = reinterpret_cast<const uint2*>(w_up_u32 + row * (hc_lr >> 2u));
      const uint16_t* sr = sc_up_bf16 + row * n_groups;
      const uint16_t* br = bi_up_bf16 + row * n_groups;
      float dot = 0.0f;
      for (uint32_t vi = lane; vi < k_vec8; vi += 32u) {
        const uint32_t g = vi >> 3u;
        const uint2 w2 = __ldcs(wv + vi);
        const float sc = bf16_to_f32(__ldcs(sr + g));
        const float bi = bf16_to_f32(__ldcs(br + g));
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
        stream_sum += bf16_round_f32(mg * bf16_to_f32(normed[row]));
      }
    }
  }
  if (lane == 0u) {
    const uint16_t out_b = f32_to_bf16_rn(stream_sum / static_cast<float>(hc));
    xa_f32_m[static_cast<size_t>(t) * D + d] = bf16_to_f32(out_b);
    if (xa_bf16_m != nullptr) xa_bf16_m[static_cast<size_t>(t) * D + d] = out_b;
  }
}

// Same write / BF16 rounding order and Group-D warp-sum order as `k_hc_write_and_rms_norm(_m)`; the
// written values stay in registers for the norm pass instead of re-reading `h_out`.
__global__ __launch_bounds__(256, 4) void k_hc_write_and_rms_norm_w5(
    const float* h_in,                      // [M, hc, D] (may alias h_out)
    const float* __restrict__ branch_m,     // [M, D]
    const uint16_t* __restrict__ inj_m,     // [M, hc]
    const float* __restrict__ w_norm_next,  // [hc * D] or nullptr
    float* h_out,                           // [M, hc, D]
    uint16_t* __restrict__ normed_next_m,   // [M, hc * D] or nullptr
    uint32_t D, uint32_t hc, float eps) {
  const uint32_t s = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const size_t w_base = static_cast<size_t>(s) * D;
  const float* bo = branch_m + static_cast<size_t>(t) * D;
  const float inj = bf16_to_f32(inj_m[static_cast<size_t>(t) * hc + s]);
  __shared__ float s_w[8];

  float v[8];
  float sq = 0.0f;
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t i = tid + k * 256u;
    v[k] = 0.0f;
    if (i < D) {
      const float b = bf16_round_f32(bo[i]);
      const float term = bf16_round_f32(b * inj);
      const float nv = bf16_round_f32(bf16_round_f32(h_in[row_base + i]) + term);
      h_out[row_base + i] = nv;
      v[k] = nv;
      sq = fmaf(nv, nv, sq);
    }
  }
  if (w_norm_next == nullptr || normed_next_m == nullptr) return;
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t i = tid + k * 256u;
    if (i < D) normed_next_m[row_base + i] = f32_to_bf16_rn(v[k] * r * w_norm_next[w_base + i]);
  }
}

std::atomic<int> g_hc_cap_cache[64];

int query_err(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return static_cast<int>(err);
}

}  // namespace

cudaError_t probe_hc_splitk(bool* out_supported, const char** out_reason) {
  *out_supported = false;
  *out_reason = kCapQueryFailed;
  int dev = 0;
  const int e_dev = query_err(cudaGetDevice(&dev));
  if (e_dev != 0) return static_cast<cudaError_t>(e_dev);
  const void* fns[3] = {reinterpret_cast<const void*>(k_hc_down_inj_a8_sk),
                        reinterpret_cast<const void*>(k_hc_up_mix_a8_sk),
                        reinterpret_cast<const void*>(k_hc_write_and_rms_norm_w5)};
  return static_cast<cudaError_t>(probe_sm80_impl(
      dev, g_hc_cap_cache, 3,
      [](int dv, int* major) {
        return query_err(cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, dv));
      },
      [&fns](int k, int* ptx, int* bin) {
        cudaFuncAttributes attr{};
        const int e = query_err(cudaFuncGetAttributes(&attr, fns[k]));
        *ptx = attr.ptxVersion;
        *bin = attr.binaryVersion;
        return e;
      },
      out_supported, out_reason));
}

cudaError_t require_hc_splitk(const char* caller) {
  bool supported = false;
  const char* reason = nullptr;
  const char* log_reason = nullptr;
  const cudaError_t perr = probe_hc_splitk(&supported, &reason);
  const int err = require_verdict(static_cast<int>(perr), supported, reason, &log_reason);
  if (log_reason != nullptr) {
    std::fprintf(stderr, "erallm-cuda: %s: %s=1 requires SM80+: %s\n",
                 (caller != nullptr) ? caller : "HC split-K", kEnvHcSplitK, log_reason);
  }
  return static_cast<cudaError_t>(err);
}

cudaError_t launch_hc_down_up_a8_sk(const uint16_t* normed_m, const uint32_t* w_dn_u32,
                                    const uint16_t* sc_dn_bf16, const uint16_t* bi_dn_bf16,
                                    const uint32_t* w_up_u32, const uint16_t* sc_up_bf16,
                                    const uint16_t* bi_up_bf16, const uint16_t* w_inj_bf16,
                                    uint16_t* inj_m, float* partials, float* xa_f32_m,
                                    uint16_t* xa_bf16_m, uint32_t M, uint32_t D, uint32_t hc_lr,
                                    uint32_t hc, cudaStream_t stream) {
  if (!hc_splitk_args_ok(normed_m, w_dn_u32, sc_dn_bf16, bi_dn_bf16, w_up_u32, sc_up_bf16,
                         bi_up_bf16, w_inj_bf16, inj_m, partials, xa_f32_m, xa_bf16_m, M, D, hc_lr,
                         hc)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cap = require_hc_splitk("HC4 split-K");
  if (cap != cudaSuccess) return cap;
  const uint32_t K = hc * D;
  const uint32_t rows = hc_lr + ((w_inj_bf16 != nullptr) ? hc : 0u);
  k_hc_down_inj_a8_sk<<<dim3(rows, kHcSplitK, M), dim3(kHcSkBlock), 0, stream>>>(
      normed_m, w_dn_u32, sc_dn_bf16, bi_dn_bf16, w_inj_bf16, partials, K, hc_lr, hc);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_hc_up_mix_a8_sk<<<dim3((D + 3u) / 4u, M), dim3(128u), 0, stream>>>(
      partials, normed_m, w_up_u32, sc_up_bf16, bi_up_bf16, xa_f32_m, xa_bf16_m, inj_m, D, hc_lr,
      hc);
  return cudaGetLastError();
}

cudaError_t launch_hc_write_and_rms_norm_w5(const float* h_in, const float* branch_m,
                                            const uint16_t* inj_m, const float* w_norm_next,
                                            float* h_out, uint16_t* normed_next_m, uint32_t M,
                                            uint32_t D, uint32_t hc, float eps,
                                            cudaStream_t stream) {
  if (!hc_write_w5_args_ok(h_in, branch_m, inj_m, w_norm_next, h_out, normed_next_m, M, D, hc)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cap = require_hc_splitk("HC4 write + RMSNorm");
  if (cap != cudaSuccess) return cap;
  k_hc_write_and_rms_norm_w5<<<dim3(hc, M), dim3(256u), 0, stream>>>(
      h_in, branch_m, inj_m, w_norm_next, h_out, normed_next_m, D, hc, eps);
  return cudaGetLastError();
}

cudaError_t hc_write_rms_decode_sel(bool on, const float* h_in, const float* branch,
                                    const uint16_t* inj_bf16, const float* w_norm_next,
                                    float* h_out, uint16_t* normed_next_bf16, uint32_t D,
                                    uint32_t hc, float eps, cudaStream_t stream) {
  if (on) {
    return launch_hc_write_and_rms_norm_w5(h_in, branch, inj_bf16, w_norm_next, h_out,
                                           normed_next_bf16, 1u, D, hc, eps, stream);
  }
  return q4dec::launch_hc_write_and_rms_norm(h_in, branch, inj_bf16, w_norm_next, h_out,
                                             normed_next_bf16, D, hc, eps, stream);
}

cudaError_t hc_write_rms_verify_sel(bool on, float* h_m, const float* branch_out_m,
                                    const uint16_t* inj_m, const float* next_w_norm,
                                    uint16_t* next_normed_m, uint32_t M, uint32_t D, uint32_t hc,
                                    float eps, cudaStream_t stream) {
  if (on) {
    return launch_hc_write_and_rms_norm_w5(h_m, branch_out_m, inj_m, next_w_norm, h_m,
                                           next_normed_m, M, D, hc, eps, stream);
  }
  return q4spec::launch_hc_write_and_rms_norm_m(h_m, branch_out_m, inj_m, next_w_norm,
                                                next_normed_m, M, D, hc, eps, stream);
}

}  // namespace w5
