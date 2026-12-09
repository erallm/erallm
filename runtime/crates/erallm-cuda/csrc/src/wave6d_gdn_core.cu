// Wave 6D warp-only GDN stateful FP32 prefill recurrence (sm_89: 0 spills, 0 stack; sm_75: synchronous loads).
// Bit-identical drop-in for the former 4-warp `s_red` CTA-barrier kernel `k_gdn_prefill_stateful_async`:
//  * same grid (HV, ceil(DV / 16)), 128 threads, same 8 k-groups x K_PER_GRP = DK / 8 state floats per lane and the
//    same per-lane `fmaf` sequences (`r *= g`, `kv = fmaf(r, k, kv)`, `r = fmaf(k, delta, r)`, `y = fmaf(r, q, y)`);
//  * lane map: warp w owns CTA v columns 4w..4w+3 (`lane & 3`), k-group = `lane >> 2`, so every v column lives in one
//    warp and the k-group reduction needs no shared memory and no CTA barrier inside the chunk;
//  * kv reduction: `pair = kv + shfl_xor(kv, 4)` is k-group (2j) + (2j+1) (FP32 add is commutative), then
//    ((pair_0 + pair_1) + pair_2) + pair_3 == the reference ((s_red[0] + s_red[1]) + s_red[2]) + s_red[3];
//  * Y: raw per-k-group partials go to `s_y` and the chunk writeout sums
//    (((p0 + p1) + (p2 + p3)) + (p4 + p5)) + (p6 + p7) == the reference ((s_y[0] + s_y[1]) + s_y[2]) + s_y[3].
// FP32 contract: inputs are finite engine activations (Q / K L2-normalised, G in (0, 1], beta in (0, 1)); the op
// order above is the whole numeric contract, there is no extreme-value or subnormal special casing and no fallback.
// clang-format off
#include "wave6d_kernels.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace w6d {

__device__ __forceinline__ void cp_async16(float4* smem, const float* gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
#else
  *smem = __ldg(reinterpret_cast<const float4*>(gmem));
#endif
}

// 4-byte copy; `valid == false` zero-fills the destination without reading `gmem` (src-size 0).
__device__ __forceinline__ void cp_async4_zfill(float* smem, const float* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int src_size = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(gmem), "r"(src_size)
               : "memory");
#else
  *smem = valid ? __ldg(gmem) : 0.0f;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING) : "memory");
#endif
}

// Grid (HV, ceil(DV / 16)), block 128. Q / K: 16-byte aligned, strides % 4 == 0 (checked by the launcher).
template <uint32_t DK, uint32_t CH>
__global__ __launch_bounds__(128, 2) void k_gdn_prefill_stateful_warp(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G, const float* __restrict__ B,
    float* __restrict__ state,  // [HV, DK, DV] FP32 in-place
    float* __restrict__ Y,      // [T, HV, DV] FP32
    uint32_t T, uint32_t HK, uint32_t HV, uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
    uint32_t v_stride_t) {
  constexpr uint32_t KPG = DK >> 3u;      // state floats per lane: 16 (DK=128) / 8 (DK=64)
  constexpr uint32_t K4 = KPG >> 2u;      // float4 per k-group: 4 / 2
  constexpr uint32_t F4T = DK >> 2u;      // float4 per Q / K token row: 32 / 16
  constexpr uint32_t GPL = 8u / K4;       // k-groups per 128-byte smem line: 2 / 4
  constexpr uint32_t YS = 20u;            // s_y k-group stride: conflict-free 32-lane STS
  constexpr uint32_t YT = 8u * YS + 16u;  // s_y token stride: conflict-free chunk writeout
  static_assert(DK == 64u || DK == 128u, "DK must be 64 or 128");
  static_assert(CH == 8u || CH == 12u || CH == 16u, "CH must be 8, 12 or 16");
  const uint32_t hv = blockIdx.x;
  if (hv >= HV) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t kg = lane >> 2u;
  const uint32_t vl = ((tid >> 5u) << 2u) | (lane & 3u);
  const uint32_t v_base = blockIdx.y * 16u;
  const uint32_t v_col = v_base + vl;
  const uint32_t hk = hv / (HV / HK);
  const uint32_t sw =
      (kg / GPL) & (K4 - 1u);  // XOR swizzle: the 8 k-groups hit 8 distinct 16-byte bank groups

  __shared__ float4 s_q[2][CH][F4T];
  __shared__ float4 s_k[2][CH][F4T];
  __shared__ float s_v[2][CH][16];
  __shared__ float s_g[2][CH];
  __shared__ float s_b[2][CH];
  __shared__ float s_y[CH * YT];

  float* st_hv = state + static_cast<size_t>(hv) * DK * DV;
  const uint32_t k0 = kg * KPG;
  float r[KPG];
#pragma unroll
  for (uint32_t i = 0u; i < KPG; ++i) {
    r[i] = (v_col < DV) ? st_hv[static_cast<size_t>(k0 + i) * DV + v_col] : 0.0f;
  }

  auto issue_chunk = [&](uint32_t stage, uint32_t t_base) {
    const uint32_t cnt = (T - t_base < CH) ? (T - t_base) : CH;
    for (uint32_t idx = tid; idx < cnt * F4T; idx += 128u) {
      const uint32_t lt = idx / F4T;
      const uint32_t f = idx % F4T;
      const uint32_t g = f / K4;
      const uint32_t phys = g * K4 + ((f % K4) ^ ((g / GPL) & (K4 - 1u)));
      const size_t t = static_cast<size_t>(t_base) + lt;
      cp_async16(&s_q[stage][lt][phys], Q + t * q_stride_t + static_cast<size_t>(hk) * DK + f * 4u);
      cp_async16(&s_k[stage][lt][phys], K + t * k_stride_t + static_cast<size_t>(hk) * DK + f * 4u);
    }
    for (uint32_t idx = tid; idx < cnt * 16u; idx += 128u) {
      const uint32_t lt = idx >> 4u;
      const uint32_t col = v_base + (idx & 15u);
      const bool ok = col < DV;
      const size_t off =
          (static_cast<size_t>(t_base) + lt) * v_stride_t + static_cast<size_t>(hv) * DV + col;
      cp_async4_zfill(&s_v[stage][lt][idx & 15u], ok ? (V + off) : V, ok);
    }
    if (tid < cnt) {
      const size_t off = (static_cast<size_t>(t_base) + tid) * HV + hv;
      cp_async4_zfill(&s_g[stage][tid], G + off, true);
      cp_async4_zfill(&s_b[stage][tid], B + off, true);
    }
    cp_async_commit();
  };

  auto step = [&](uint32_t cur, uint32_t lt) {
    const float gt = s_g[cur][lt];
    const float bt = s_b[cur][lt];
    const float vt = s_v[cur][lt][vl];
    float kr[KPG];
#pragma unroll
    for (uint32_t m = 0u; m < K4; ++m) {
      const float4 x = s_k[cur][lt][kg * K4 + (m ^ sw)];
      kr[4u * m] = x.x;
      kr[4u * m + 1u] = x.y;
      kr[4u * m + 2u] = x.z;
      kr[4u * m + 3u] = x.w;
    }
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < KPG; ++i) {
      r[i] *= gt;
      kv_part = fmaf(r[i], kr[i], kv_part);
    }
    const float pair = kv_part + __shfl_xor_sync(0xFFFFFFFFu, kv_part, 4);
    const uint32_t vc = lane & 3u;
    const float w0 = __shfl_sync(0xFFFFFFFFu, pair, static_cast<int>(vc));
    const float w1 = __shfl_sync(0xFFFFFFFFu, pair, static_cast<int>(8u + vc));
    const float w2 = __shfl_sync(0xFFFFFFFFu, pair, static_cast<int>(16u + vc));
    const float w3 = __shfl_sync(0xFFFFFFFFu, pair, static_cast<int>(24u + vc));
    const float kv_mem = ((w0 + w1) + w2) + w3;
    const float delta = (vt - kv_mem) * bt;
    float y_part = 0.0f;
#pragma unroll
    for (uint32_t m = 0u; m < K4; ++m) {
      const float4 x = s_q[cur][lt][kg * K4 + (m ^ sw)];
      const float qr[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = 4u * m + j;
        r[i] = fmaf(kr[i], delta, r[i]);
        y_part = fmaf(r[i], qr[j], y_part);
      }
    }
    s_y[lt * YT + kg * YS + vl] = y_part;
  };

  const uint32_t n_chunks = T / CH + ((T % CH) != 0u ? 1u : 0u);
  issue_chunk(0u, 0u);
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    const uint32_t cur = ch & 1u;
    const uint32_t t_base = ch * CH;
    const uint32_t cnt = (T - t_base < CH) ? (T - t_base) : CH;
    if (ch + 1u < n_chunks) {
      issue_chunk(cur ^ 1u, t_base + CH);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (cnt == CH) {
#pragma unroll
      for (uint32_t lt = 0u; lt < CH; ++lt) step(cur, lt);
    } else {
#pragma unroll 1
      for (uint32_t lt = 0u; lt < cnt; ++lt) step(cur, lt);
    }
    __syncthreads();
    for (uint32_t o = tid; o < cnt * 16u; o += 128u) {
      const uint32_t lt = o >> 4u;
      const uint32_t c = o & 15u;
      if (v_base + c < DV) {
        const float* p = s_y + lt * YT + c;
        Y[(static_cast<size_t>(t_base + lt) * HV + hv) * DV + v_base + c] =
            (((p[0] + p[YS]) + (p[2u * YS] + p[3u * YS])) + (p[4u * YS] + p[5u * YS])) +
            (p[6u * YS] + p[7u * YS]);
      }
    }
  }

  if (v_col < DV) {
#pragma unroll
    for (uint32_t i = 0u; i < KPG; ++i) st_hv[static_cast<size_t>(k0 + i) * DV + v_col] = r[i];
  }
}

// CH = kGdnChunk (12) tokens per cp.async chunk (2 CTA barriers per chunk).
// Argument contract: `gdn_prefill_plan` == launch.
cudaError_t launch_gdn_prefill_stateful_warp(const float* Q, const float* K, const float* V,
                                             const float* G, const float* B, float* state, float* Y,
                                             uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                             uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                             uint32_t v_stride_t, cudaStream_t stream) {
  const GdnPlan p = gdn_prefill_plan(Q, K, V, G, B, state, Y, T, HK, HV, DK, DV, q_stride_t,
                                     k_stride_t, v_stride_t);
  if (p.verdict != GdnVerdict::launch) return cudaErrorInvalidValue;
  const dim3 grd(p.gx, p.gy, 1u);
  if (DK == 64u) {
    k_gdn_prefill_stateful_warp<64u, kGdnChunk><<<grd, dim3(128u), 0, stream>>>(
        Q, K, V, G, B, state, Y, T, HK, HV, DV, q_stride_t, k_stride_t, v_stride_t);
  } else {
    k_gdn_prefill_stateful_warp<128u, kGdnChunk><<<grd, dim3(128u), 0, stream>>>(
        Q, K, V, G, B, state, Y, T, HK, HV, DV, q_stride_t, k_stride_t, v_stride_t);
  }
  return cudaGetLastError();
}

}  // namespace w6d
