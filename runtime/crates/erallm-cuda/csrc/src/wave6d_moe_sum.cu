// Wave 6D MoE prefill combine, float4 + evict-first slot loads (sm_89: 0 spills, 0 stack).
// Bit-identical drop-in for `k_moe_prefill_sum_shared`: per output element the same op sequence, `s = 0`,
// `s += slots[t, k, d]` for k = 0 .. topk - 1 in order, `out = fmaf(sh_g[t], sd[t, d], s)`; each thread handles four
// consecutive d. The routed-expert slots are dead after this kernel, so they are read with `__ldcs` (evict-first)
// and do not displace the live residual / shared-expert lines in L2.
// FP32 contract: finite slot / shared-expert / gate values; the op order above is the whole numeric contract, with no
// extreme-value or subnormal special casing and no fallback path.
// clang-format off
#include "wave6d_kernels.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace w6d {

// Grid (ceil(D / 4 / 256), T), block 256; D % 4 == 0 and 16-byte aligned slots / sd / out (`moe_sum_plan` vec4).
__global__ __launch_bounds__(256, 4) void k_moe_sum_shared_v4(
    const float* __restrict__ slots,  // [T, topk, D]
    const float* __restrict__ sh_g,   // [T]
    const float* __restrict__ sd,     // [T, D]
    float* __restrict__ out,          // [T, D]
    uint32_t topk, uint32_t D) {
  const uint32_t d4 = D >> 2u;
  const uint32_t q = blockIdx.x * 256u + threadIdx.x;
  if (q >= d4) return;
  const uint32_t t = blockIdx.y;
  const float4* yr = reinterpret_cast<const float4*>(slots + static_cast<size_t>(t) * topk * D) + q;
  float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t k = 0u; k < topk; ++k) {
    const float4 v = __ldcs(yr + static_cast<size_t>(k) * d4);
    s.x += v.x;
    s.y += v.y;
    s.z += v.z;
    s.w += v.w;
  }
  const float g = sh_g[t];
  const size_t o = static_cast<size_t>(t) * d4 + q;
  const float4 b = __ldg(reinterpret_cast<const float4*>(sd) + o);
  reinterpret_cast<float4*>(out)[o] =
      make_float4(fmaf(g, b.x, s.x), fmaf(g, b.y, s.y), fmaf(g, b.z, s.z), fmaf(g, b.w, s.w));
}

cudaError_t launch_moe_sum_shared_v4(const float* slots, const float* sh_g, const float* sd,
                                     float* out, uint32_t T, uint32_t topk, uint32_t D,
                                     cudaStream_t stream) {
  const MoeSumPlan p = moe_sum_plan(slots, sh_g, sd, out, T, topk, D);
  if (p.verdict != MoeSumVerdict::vec4) return cudaErrorInvalidValue;
  k_moe_sum_shared_v4<<<dim3(p.gx, p.gy), dim3(256u), 0, stream>>>(slots, sh_g, sd, out, topk, D);
  return cudaGetLastError();
}

}  // namespace w6d
