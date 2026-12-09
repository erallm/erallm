// Wave 6D fused GDN prefill conv1d + SiLU + in-place Q / K L2 norm (sm_89: 0 spills, 0 stack).
// Bit-identical drop-in for `k_gdn_conv1d_silu_prefill` followed by `k_gdn_norm_qk_inplace`:
//  * conv: thread = channel c, `acc = fmaf(x[t + j - 3], w[c, j], acc)` for j = 0..3 from acc = 0 (x < 0 reads the
//    pre-chunk conv state), then `silu_f32(acc)`: the same per-element op sequence as the reference;
//  * Q / K heads (dk <= 128, one CTA per head and token tile, thread tid owns element tid like the 128-thread
//    reference): `sq = fmaf(v, v, 0)`, `warp_sum`, ((s0 + s1) + s2) + s3, `rsqrtf(tot + 1e-6f)` (times
//    `rsqrtf(dk)` for Q), `v * inv`; threads tid >= dk contribute +0 exactly as the reference's idle threads;
//  * one global read per input element (register sliding window over TT tokens + 3 halo rows) and one write per
//    output, instead of the conv write + norm read-modify-write round trip.
// FP32 contract: finite engine activations (mixed_qkv, conv state, conv weights); the op order above is the whole
// numeric contract, with no extreme-value or subnormal special casing and no fallback path.
// clang-format off
#include "q4_device_math.cuh"
#include "wave6d_kernels.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace w6d {
using q4math::silu_f32;
using q4math::warp_sum;

// Grid (2 * nk + ceil(nv * dv / 128), ceil(T / TT)), block 128. Tile x < 2 * nk is Q / K head x (norm), the rest
// are 128-channel slices of the V region (conv + SiLU only).
__global__ __launch_bounds__(128, 4) void k_gdn_conv_norm_prefill(
    const float* __restrict__ mixed_qkv,   // [T, conv_dim]
    const float* __restrict__ conv_state,  // [conv_dim, 3] pre-chunk history (read only here)
    const float* __restrict__ conv_w,      // [conv_dim, 4]
    float* __restrict__ conv_out,          // [T, conv_dim]
    uint32_t T, uint32_t conv_dim, uint32_t nk, uint32_t dk) {
  constexpr uint32_t TT = kConvTT;
  const uint32_t tid = threadIdx.x;
  const uint32_t tile = blockIdx.x;
  const uint32_t t0 = blockIdx.y * TT;
  const uint32_t n_qk = 2u * nk;
  const bool is_qk = tile < n_qk;
  // Channel index in 64 bits, compared before the narrowing: an active c is < conv_dim <= INT32_MAX.
  const uint64_t c64 =
      is_qk ? (static_cast<uint64_t>(tile) * dk + tid)
            : (static_cast<uint64_t>(n_qk) * dk + static_cast<uint64_t>(tile - n_qk) * 128u + tid);
  const bool active = is_qk ? (tid < dk) : (c64 < conv_dim);
  const uint32_t c = static_cast<uint32_t>(c64);
  const uint32_t cnt = (T - t0 < TT) ? (T - t0) : TT;

  float v[TT];
  if (active) {
    const float w0 = conv_w[static_cast<size_t>(c) * 4u];
    const float w1 = conv_w[static_cast<size_t>(c) * 4u + 1u];
    const float w2 = conv_w[static_cast<size_t>(c) * 4u + 2u];
    const float w3 = conv_w[static_cast<size_t>(c) * 4u + 3u];
    auto ld =
        [&](uint32_t i) {  // x at token t0 + i - 3 (i = 0..TT + 2), state rows for negative tokens
          const int64_t u = static_cast<int64_t>(t0) + static_cast<int64_t>(i) - 3;
          return (u < 0) ? conv_state[static_cast<size_t>(c) * 3u + static_cast<size_t>(u + 3)]
                         : mixed_qkv[static_cast<size_t>(u) * conv_dim + c];
        };
    float x0 = ld(0u), x1 = ld(1u), x2 = ld(2u);
#pragma unroll
    for (uint32_t i = 0u; i < TT; ++i) {
      const float x3 = (i < cnt) ? ld(i + 3u) : 0.0f;
      float acc = 0.0f;
      acc = fmaf(x0, w0, acc);
      acc = fmaf(x1, w1, acc);
      acc = fmaf(x2, w2, acc);
      acc = fmaf(x3, w3, acc);
      v[i] = silu_f32(acc);
      x0 = x1;
      x1 = x2;
      x2 = x3;
    }
  } else {
#pragma unroll
    for (uint32_t i = 0u; i < TT; ++i) v[i] = 0.0f;
  }

  if (is_qk) {
    __shared__ float s_w[TT][4];
#pragma unroll
    for (uint32_t i = 0u; i < TT; ++i) {
      const float sq = warp_sum(fmaf(v[i], v[i], 0.0f));
      if ((tid & 31u) == 0u) s_w[i][tid >> 5u] = sq;
    }
    __syncthreads();
    const bool is_k = tile >= nk;
    const float qs = rsqrtf(static_cast<float>(dk));
#pragma unroll
    for (uint32_t i = 0u; i < TT; ++i) {
      const float tot = s_w[i][0] + s_w[i][1] + s_w[i][2] + s_w[i][3];
      const float inv = is_k ? rsqrtf(tot + 1e-6f) : (rsqrtf(tot + 1e-6f) * qs);
      v[i] *= inv;
    }
  }
  if (!active) return;
#pragma unroll
  for (uint32_t i = 0u; i < TT; ++i) {
    if (i < cnt) conv_out[(static_cast<size_t>(t0) + i) * conv_dim + c] = v[i];
  }
}

cudaError_t launch_gdn_conv_norm_prefill(const float* mixed_qkv, const float* conv_state,
                                         const float* conv_w, float* conv_out, uint32_t T,
                                         uint32_t conv_dim, uint32_t nk, uint32_t dk,
                                         cudaStream_t stream) {
  const ConvPlan p =
      gdn_conv_norm_plan(mixed_qkv, conv_state, conv_w, conv_out, T, conv_dim, nk, dk);
  if (p.verdict != ConvVerdict::fused) return cudaErrorInvalidValue;
  k_gdn_conv_norm_prefill<<<dim3(p.gx, p.gy), dim3(128u), 0, stream>>>(
      mixed_qkv, conv_state, conv_w, conv_out, T, conv_dim, nk, dk);
  return cudaGetLastError();
}

}  // namespace w6d
