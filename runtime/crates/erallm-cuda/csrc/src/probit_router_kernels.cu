// Opt-in calibrated probit soft-boundary MoE routing kernels (decode / verify / MTP router, prefill router, and the
// dead-slot-masked prefill combine). Launched only when the engine was created with probit routing; the hard
// routers (`k_router_topk_plus_shared`, `k_moe_prefill_router_topk`) and the unmasked combine stay untouched, so
// probit OFF runs byte-identical kernels with identical arguments.
// clang-format off
#include "erallm_internal.h"
#include "probit_router.cuh"
#include "q4_device_math.cuh"
#include "wave6d_plan.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace {
using namespace q4math;

constexpr uint32_t kMaxSlots = 17u;  // runtime topk <= 16 (C ABI bound), selection buffer topk + 1

// Canonical ZCA-whitened antithetic 32-pt Halton normal half-table in `__constant__` cache (shared
// verbatim with Rust `PROBIT_K10_U_QMC4_HALF` and Metal `PROBIT_K10_U_QMC4_HALF`).
// clang-format off
__constant__ float4 kProbitK10UHalf[16] = {
    {-0.232906401f, -0.712804854f, -1.100437403f, -1.278355479f},
    {-0.748881221f,  0.386901706f, -0.388793945f, -0.622937977f},
    { 0.581886351f, -1.477847576f,  0.291923821f, -0.287849098f},
    {-1.182724714f, -0.261540025f,  0.883507788f,  0.165167317f},
    { 0.300042003f,  0.986863375f, -1.965705276f,  0.598059714f},
    {-0.476831436f, -0.936134219f, -0.841788888f,  0.982689679f},
    { 1.138751626f,  0.091369152f, -0.193347573f, -2.134204388f},
    {-1.538500905f,  1.271099687f,  0.262566328f, -0.981409311f},
    {-0.009501562f, -2.263042450f,  1.063658714f, -0.692525804f},
    {-0.761382222f, -0.573919296f, -1.750908256f, -0.323454112f},
    { 1.007992029f,  0.791809142f, -0.552478254f,  0.335286796f},
    {-1.099966884f, -1.380220890f, -0.168532684f,  0.481663793f},
    { 0.665305197f,  0.157291681f,  0.687599778f,  1.323871851f},
    {-0.020299850f,  0.992438495f,  1.308547139f, -1.691880226f},
    { 1.403579593f, -0.789222300f, -1.334086299f, -1.048858166f},
    {-2.108914614f, -0.015090885f, -0.773033559f, -0.618417919f},
};
// clang-format on

bool probit_params_ok(uint32_t ne, uint32_t topk, float sigma_l, float tau, uint32_t flags,
                      float taper_lo) {
  constexpr uint32_t kValid = probit::FLAG_CHEAP | probit::FLAG_TAPER | probit::FLAG_K10;
  if ((flags & ~kValid) != 0u) return false;
  const bool k10 = (flags & probit::FLAG_K10) != 0u;
  if (k10 && (flags & probit::FLAG_CHEAP) != 0u) return false;
  if ((flags & probit::FLAG_TAPER) != 0u) {
    if (!std::isfinite(taper_lo) || taper_lo < 0.0f || !(taper_lo < tau)) return false;
  } else if (taper_lo != 0.0f) {
    return false;
  }
  const bool topk_ok = k10 ? (topk == probit::BASE_TOPK + 2u) : (topk >= 2u && topk <= 16u);
  return ne > 0u && ne <= 256u && topk_ok && topk <= ne && std::isfinite(sigma_l) &&
         sigma_l >= 0.0f && std::isfinite(tau) && tau > 0.0f;
}

// Block-wide (256 threads) softmax + `topk` warp-argmax picks + probit write, with the same softmax, selection and
// tie order as the hard routers. `logit` is this thread's router logit (`-1e38f` for `tid >= ne`).
__device__ __forceinline__ void probit_route_block(float logit, uint32_t ne, uint32_t topk,
                                                   float sigma_l, float tau, uint32_t flags,
                                                   float taper_lo, int32_t* ids, float* wts,
                                                   unsigned long long* stats) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  __shared__ float s_w[8];
  __shared__ uint32_t s_wi[8];
  __shared__ float s_gmx;
  __shared__ float s_inv_tot;
  __shared__ uint32_t s_win_idx;
  __shared__ float s_wsum;
  __shared__ uint32_t s_sk[kMaxSlots];
  __shared__ float s_pk[kMaxSlots];
  __shared__ float s_lg[kMaxSlots];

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
  const bool is_k10 = (flags & probit::FLAG_K10) != 0u;
  const uint32_t K = is_k10 ? (topk - 2u) : (topk - 1u);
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
      s_sk[k] = gi;
      s_pk[k] = gv;
      if (k < K) s_wsum += gv;  // hard top-K sum: the first K picks in selection order
    }
    __syncthreads();
    if (tid == s_win_idx) {
      s_lg[k] = logit;
      p_val = -1.0f;
    }
  }
  __syncthreads();
  if (is_k10) {
    if (warp_id == 0u) {
      const float lg_b[4] = {s_lg[K - 2u], s_lg[K - 1u], s_lg[K], s_lg[K + 1u]};
      probit::probit_write_k10_warp(s_sk, s_pk, s_wsum, lg_b, kProbitK10UHalf, sigma_l, tau, flags,
                                    taper_lo, lane, ids, wts, stats);
    }
  } else if (tid == 0u) {
    const float delta = fmaxf(0.0f, s_lg[K - 1u] - s_lg[K]);
    probit::probit_write(s_sk, s_pk, topk, s_wsum, delta, sigma_l, tau, flags, taper_lo, ids, wts,
                         stats);
  }
}

// Decode / verify / MTP router: grid (M rows), block 256. Output row `[topk + 1]`: routed slots `0..topk-1`
// (slot `topk - 1` may be the `-1` sentinel) and the shared expert `ne` in slot `topk`.
__global__ __launch_bounds__(256, 1) void k_router_topk_plus_shared_probit(
    const float* __restrict__ router_logits, const float* __restrict__ sh_gate_logit,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, uint32_t ne, uint32_t topk,
    float sigma_l, float tau, uint32_t flags, float taper_lo, unsigned long long* stats) {
  router_logits += static_cast<size_t>(blockIdx.x) * ne;
  sh_gate_logit += blockIdx.x;
  topk_ids += static_cast<size_t>(blockIdx.x) * (topk + 1u);
  topk_weights += static_cast<size_t>(blockIdx.x) * (topk + 1u);
  const float logit = (threadIdx.x < ne) ? router_logits[threadIdx.x] : -1e38f;
  probit_route_block(logit, ne, topk, sigma_l, tau, flags, taper_lo, topk_ids, topk_weights, stats);
  if (threadIdx.x == 0u) {
    topk_ids[topk] = static_cast<int32_t>(ne);
    topk_weights[topk] = sigmoid_f32(sh_gate_logit[0]);
  }
}

// Prefill router: grid (T), block 256. Output rows `[topk]` (no shared slot; the shared expert is combined
// separately by the masked sum).
__global__ __launch_bounds__(256, 2) void k_moe_prefill_router_topk_probit(
    const uint16_t* __restrict__ r_logits_bf16, const uint16_t* __restrict__ sh_logits_bf16,
    int32_t* __restrict__ r_idx_out, float* __restrict__ r_sc_out, float* __restrict__ sh_g_out,
    uint32_t T, uint32_t ne, uint32_t topk, float sigma_l, float tau, uint32_t flags,
    float taper_lo, unsigned long long* stats) {
  const uint32_t t = blockIdx.x;
  if (t >= T) return;
  const uint32_t tid = threadIdx.x;
  const float logit =
      (tid < ne) ? bf16_to_f32(r_logits_bf16[static_cast<size_t>(t) * ne + tid]) : -1e38f;
  probit_route_block(logit, ne, topk, sigma_l, tau, flags, taper_lo,
                     r_idx_out + static_cast<size_t>(t) * topk,
                     r_sc_out + static_cast<size_t>(t) * topk, stats);
  if (tid == 0u) sh_g_out[t] = sigmoid_f32(bf16_to_f32(sh_logits_bf16[t]));
}

__device__ __forceinline__ bool live_slot(const int32_t* r_idx, size_t i, uint32_t ne) {
  const int32_t e = r_idx[i];
  return e >= 0 && static_cast<uint32_t>(e) < ne;
}

// Same op order as `k_moe_prefill_sum_shared`, but a dead slot (`r_idx < 0 || r_idx >= ne`) is skipped instead of
// read: its `y_moe_slots` row is never written by the routed MoE, so it may hold stale data (even NaN).
__global__ __launch_bounds__(256, 4) void k_moe_prefill_sum_shared_masked(
    const float* __restrict__ y_moe_slots, const int32_t* __restrict__ r_idx,
    const float* __restrict__ sh_g, const float* __restrict__ sd, float* __restrict__ bm_out,
    uint32_t T, uint32_t topk, uint32_t D, uint32_t ne) {
  const size_t total = static_cast<size_t>(T) * D;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / D);
  const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(t) * D);
  float s = 0.0f;
  for (uint32_t k = 0u; k < topk; ++k) {
    const size_t slot = static_cast<size_t>(t) * topk + k;
    if (!live_slot(r_idx, slot, ne)) continue;
    s += y_moe_slots[slot * D + d];
  }
  bm_out[idx] = fmaf(sh_g[t], sd[idx], s);
}

// float4 twin of the masked combine (same bits as the scalar one, like `w6d::k_moe_sum_shared_v4`).
__global__ __launch_bounds__(256, 4) void k_moe_sum_shared_v4_masked(
    const float* __restrict__ slots, const int32_t* __restrict__ r_idx,
    const float* __restrict__ sh_g, const float* __restrict__ sd, float* __restrict__ out,
    uint32_t topk, uint32_t D, uint32_t ne) {
  const uint32_t d4 = D >> 2u;
  const uint32_t q = blockIdx.x * 256u + threadIdx.x;
  if (q >= d4) return;
  const uint32_t t = blockIdx.y;
  const float4* yr = reinterpret_cast<const float4*>(slots + static_cast<size_t>(t) * topk * D) + q;
  float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t k = 0u; k < topk; ++k) {
    if (!live_slot(r_idx, static_cast<size_t>(t) * topk + k, ne)) continue;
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

}  // namespace

namespace q4dec {

cudaError_t launch_router_topk_plus_shared_probit_m(
    const float* rtr_logits_m, const float* sh_logit_m, int32_t* topk_ids_m, float* topk_wts_m,
    uint32_t M, uint32_t ne, uint32_t topk, float sigma_l, float tau, uint32_t flags,
    float taper_lo, unsigned long long* stats, cudaStream_t stream) {
  if (!probit_params_ok(ne, topk, sigma_l, tau, flags, taper_lo) || M == 0u || M > 65535u ||
      rtr_logits_m == nullptr || sh_logit_m == nullptr || topk_ids_m == nullptr ||
      topk_wts_m == nullptr) {
    return cudaErrorInvalidValue;
  }
  k_router_topk_plus_shared_probit<<<dim3(M), dim3(256u), 0, stream>>>(
      rtr_logits_m, sh_logit_m, topk_ids_m, topk_wts_m, ne, topk, sigma_l, tau, flags, taper_lo,
      stats);
  return cudaGetLastError();
}

// M rows (x [M, K], logits [M, ne], sh [M], ids / wts [M, topk + 1]); same BF16 GEMV pair as the hard router.
cudaError_t launch_router_gemv_topk_shared_probit_m(
    const uint16_t* x_bf16_m, const uint16_t* w_rtr_bf16, const uint16_t* w_sg_bf16,
    float* rtr_logits_m, float* sh_logit_m, int32_t* topk_ids_m, float* topk_wts_m, uint32_t M,
    uint32_t K, uint32_t ne, uint32_t topk, float sigma_l, float tau, uint32_t flags,
    float taper_lo, unsigned long long* stats, cudaStream_t stream) {
  if ((K & 7u) != 0u || !probit_params_ok(ne, topk, sigma_l, tau, flags, taper_lo) || M == 0u ||
      M > 65535u) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = launch_bf16_gemv_pair_m(x_bf16_m, w_rtr_bf16, w_sg_bf16, rtr_logits_m,
                                            sh_logit_m, M, ne, 1u, K, true, true, stream);
  if (err != cudaSuccess) return err;
  return launch_router_topk_plus_shared_probit_m(rtr_logits_m, sh_logit_m, topk_ids_m, topk_wts_m,
                                                 M, ne, topk, sigma_l, tau, flags, taper_lo, stats,
                                                 stream);
}

}  // namespace q4dec

namespace q4pre {

cudaError_t launch_moe_prefill_router_topk_probit(
    const uint16_t* r_logits_bf16, const uint16_t* sh_logits_bf16, int32_t* r_idx_out,
    float* r_sc_out, float* sh_g_out, uint32_t T, uint32_t ne, uint32_t topk, float sigma_l,
    float tau, uint32_t flags, float taper_lo, unsigned long long* stats, cudaStream_t stream) {
  if (T == 0u || !probit_params_ok(ne, topk, sigma_l, tau, flags, taper_lo)) {
    return cudaErrorInvalidValue;
  }
  k_moe_prefill_router_topk_probit<<<dim3(T), dim3(256u), 0, stream>>>(
      r_logits_bf16, sh_logits_bf16, r_idx_out, r_sc_out, sh_g_out, T, ne, topk, sigma_l, tau,
      flags, taper_lo, stats);
  return cudaGetLastError();
}

cudaError_t launch_moe_prefill_sum_shared_masked(const float* y_moe_slots, const int32_t* r_idx,
                                                 const float* sh_g, const float* sd, float* bm_out,
                                                 uint32_t T, uint32_t topk, uint32_t D, uint32_t ne,
                                                 cudaStream_t stream) {
  if (r_idx == nullptr || ne == 0u) return cudaErrorInvalidValue;
  const w6d::MoeSumPlan p = w6d::moe_sum_plan(y_moe_slots, sh_g, sd, bm_out, T, topk, D);
  if (p.verdict == w6d::MoeSumVerdict::vec4) {
    k_moe_sum_shared_v4_masked<<<dim3(p.gx, p.gy), dim3(256u), 0, stream>>>(
        y_moe_slots, r_idx, sh_g, sd, bm_out, topk, D, ne);
    return cudaGetLastError();
  }
  if (p.verdict != w6d::MoeSumVerdict::scalar) return cudaErrorInvalidValue;
  k_moe_prefill_sum_shared_masked<<<dim3(p.gx), dim3(256u), 0, stream>>>(
      y_moe_slots, r_idx, sh_g, sd, bm_out, T, topk, D, ne);
  return cudaGetLastError();
}

}  // namespace q4pre
