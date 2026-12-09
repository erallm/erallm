// GDN gated RMSNorm fused into the out-projection STQ input prep (sm_89: 0 spills, 0 stack).
// Bit-identical drop-in for `k_rms_gated_sigmoid_2d` (grid T * nv, block 128) followed by
// `k_trellis_h128_in_f16_rowscale` (grid T, block 256) on its FP32 output: one CTA of 256 threads per token row,
// the gated-norm output kept in a 16 KB shared row instead of an FP32 `[T, nv * 128]` global round trip.
//  (1) gated norm, warp per head h (h = warp, warp + 8, ...): lane l / slot q hold element h * 128 + l + 32 q, the
//      former CTA's thread 32 q + l; S_q = warp_sum(fmaf(v_q, v_q, 0)) is its warp-q partial (same lanes, same
//      butterfly), r = rsqrtf((S_0 + S_1 + S_2 + S_3) / dv + eps), out = bf16_round(y * r * w * sigmoid(z));
//  (2) row scale: thread tid accumulates elements tid + 256 j in order (former pass 1), warp_sum_trellis, 8-warp sum
//      by thread 0, the same sc / 1 / sc expressions;
//  (3) H128: block h by warp h % 8 with lane l at h * 128 + l + 32 q (former pass 2), same products and FP16 RN.
// `dv` and `K` stay runtime divisors / sqrt operands as in the former kernels (no constant folding of `/ dv`).
// FP32 contract: finite y / z / norm_w / suh; no extreme-value or subnormal special casing and no fallback path.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "prefill_fusion_kernels.h"
#include "q4_device_math.cuh"
#include "trellis_gemv_core.cuh"

namespace pfuse {
namespace {

using q4math::bf16_round_f32;
using q4math::sigmoid_f32;
using q4math::warp_sum;
using trellis::F32x4;
using trellis::ld_f16_ro;
using trellis::stq_h128_warp;
using trellis::warp_sum_trellis;

__global__ __launch_bounds__(256, 4) void k_gdn_norm_prep(
    const float* __restrict__ y_raw,   // [T, nv, dv]
    const float* __restrict__ z_in,    // [T, nv * dv]
    const float* __restrict__ norm_w,  // [dv]
    const uint16_t* __restrict__ suh,  // [K] FP16
    uint16_t* __restrict__ out_f16,    // [T, K] FP16
    float* __restrict__ row_scales,    // [T]
    uint32_t nv, uint32_t dv, uint32_t K, float eps) {
  __shared__ float s_x[kGnpMaxK];
  __shared__ float s_w[8];
  __shared__ float s_inv_sc;
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const size_t rbase = gnp_row_base(t, K);

  for (uint32_t h = warp; h < nv; h += 8u) {
    float v[4];
    float s[4];
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
      v[q] = y_raw[rbase + gnp_head_elem(h, lane, q)];
      s[q] = warp_sum(fmaf(v[q], v[q], 0.0f));
    }
    const float r = rsqrtf((s[0] + s[1] + s[2] + s[3]) / static_cast<float>(dv) + eps);
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
      const uint32_t e = gnp_head_elem(h, lane, q);
      s_x[e] = bf16_round_f32(v[q] * r * norm_w[lane + 32u * q] * sigmoid_f32(z_in[rbase + e]));
    }
  }
  __syncthreads();

  float n2 = 0.0f;
  for (uint32_t j = 0u; gnp_n2_elem(tid, j) < K; ++j) {
    const uint32_t i = gnp_n2_elem(tid, j);
    const float v = s_x[i] * ld_f16_ro(suh + i);
    n2 = fmaf(v, v, n2);
  }
  n2 = warp_sum_trellis(n2);
  if (lane == 0u) s_w[warp] = n2;
  __syncthreads();
  if (tid == 0u) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    const float sc = fmaxf(1e-6f, (sqrtf(tot) * 4.0f * sqrtf(static_cast<float>(K))) / 32768.0f);
    row_scales[t] = sc;
    s_inv_sc = 1.0f / sc;
  }
  __syncthreads();

  const float inv_sc = s_inv_sc;
  for (uint32_t h = warp; h < nv; h += 8u) {
    const uint32_t col = h * kGnpDv;
    F32x4 xv;
    xv.x = s_x[gnp_head_elem(h, lane, 0u)] * ld_f16_ro(suh + col + lane);
    xv.y = s_x[gnp_head_elem(h, lane, 1u)] * ld_f16_ro(suh + col + lane + 32u);
    xv.z = s_x[gnp_head_elem(h, lane, 2u)] * ld_f16_ro(suh + col + lane + 64u);
    xv.w = s_x[gnp_head_elem(h, lane, 3u)] * ld_f16_ro(suh + col + lane + 96u);
    const F32x4 o = stq_h128_warp(xv, lane);
    uint16_t* dst = out_f16 + rbase + col;
    dst[lane] = __half_as_ushort(__float2half_rn(o.x * inv_sc));
    dst[lane + 32u] = __half_as_ushort(__float2half_rn(o.y * inv_sc));
    dst[lane + 64u] = __half_as_ushort(__float2half_rn(o.z * inv_sc));
    dst[lane + 96u] = __half_as_ushort(__float2half_rn(o.w * inv_sc));
  }
}

}  // namespace

cudaError_t launch_gdn_norm_prep(const float* y_raw, const float* z_in, const float* norm_w,
                                 const uint16_t* suh_f16, uint16_t* out_f16, float* row_scales,
                                 uint32_t T, uint32_t nv, uint32_t dv, uint32_t k_out, float eps,
                                 cudaStream_t stream) {
  if (gdn_norm_prep_plan(y_raw, z_in, norm_w, suh_f16, out_f16, row_scales, T, nv, dv, k_out) !=
      GnpVerdict::launch) {
    return cudaErrorInvalidValue;
  }
  k_gdn_norm_prep<<<dim3(T), dim3(kGnpThreads), 0, stream>>>(y_raw, z_in, norm_w, suh_f16, out_f16,
                                                             row_scales, nv, dv, k_out, eps);
  return cudaGetLastError();
}

}  // namespace pfuse
