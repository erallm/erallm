// M=1-exact multi-row dense / batched-dense / fused GDN-out GEMV for speculative verify (sm_89, 0 spills).
// Row m of every output equals the serial M = 1 decode kernel (`k_trellis_batched_dense_gemv`,
// `k_trellis_dense_gemv`, `k_trellis_gdn_out_fused_gemv`) applied to row m, bit for bit, provided `split_k` matches
// the M = 1 split. One CTA owns (128 columns, 1 split) for ALL rows, so each weight tile is decoded once.
// clang-format off
#include "verify_exact_core.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace vx {
namespace {

template <uint32_t RATE_N, uint32_t MR, bool GDN>
__global__ __launch_bounds__(256, vx_min_blocks(MR)) void k_vx_gemv(
    const float* __restrict__ x_m,     // [M, K]; GDN: y_raw_m [M, K]
    const float* __restrict__ z_m,     // GDN only: [M, K]
    const float* __restrict__ norm_w,  // GDN only: [128]
    trellis::BatchedDenseDesc desc,
    float* __restrict__ ws,       // [split_k, VX_MAX_M, total_cols]
    uint32_t* __restrict__ ctrs,  // [total_blks], zero-initialized, self-resetting
    uint32_t K, uint32_t split_k, uint32_t M, float eps) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t g_blk = blockIdx.x;
  const uint32_t sk = blockIdx.y;
  const uint32_t total_blks = desc.blk_offsets[desc.n_projs];
  if (g_blk >= total_blks || sk >= split_k) return;

  uint32_t pid = 0u;
#pragma unroll
  for (uint32_t p = 0u; p < trellis::MAX_BATCH_PROJS; ++p) {
    if (p + 1u < desc.n_projs && g_blk >= desc.blk_offsets[p + 1u]) pid = p + 1u;
  }
  const uint32_t n_blk = g_blk - desc.blk_offsets[pid];
  const uint32_t N = desc.n_cols[pid];
  const uint32_t col0 = n_blk * 128u;
  const uint32_t* trellis_u32 = desc.trellis_p[pid];
  const uint16_t* suh_f16 = desc.suh_p[pid];
  const uint16_t* svh_f16 = desc.svh_p[pid];
  float* y_out = desc.y_out_p[pid];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint32_t hblk_total = K >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / split_k;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k;

  __shared__ float s_x[MR * VX_CH_K];
  __shared__ float s_out[MR][128];
  __shared__ uint32_t s_done;

  const uint32_t ot_total = N >> 4u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<RATE_N> addr = trellis::make_stq_lane_addr<RATE_N>(lane);

  float nw0 = 0.0f, nw1 = 0.0f, nw2 = 0.0f, nw3 = 0.0f;
  if constexpr (GDN) {
    nw0 = __ldg(norm_w + lane);
    nw1 = __ldg(norm_w + lane + 32u);
    nw2 = __ldg(norm_w + lane + 64u);
    nw3 = __ldg(norm_w + lane + 96u);
  }

  float acc[MR][4];
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    acc[m][0] = 0.0f;
    acc[m][1] = 0.0f;
    acc[m][2] = 0.0f;
    acc[m][3] = 0.0f;
  }

  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += VX_CH_HBLK) {
    const uint32_t hb_cnt = (hb0 + VX_CH_HBLK <= hblk_end) ? VX_CH_HBLK : (hblk_end - hb0);
    for (uint32_t job = warp_id; job < M * hb_cnt; job += 8u) {
      const uint32_t m = job / hb_cnt;
      const uint32_t hbi = job - m * hb_cnt;
      const uint32_t kb = (hb0 + hbi) * 128u;
      float* dst = s_x + m * VX_CH_K + hbi * 128u;
      if constexpr (GDN) {
        // Verbatim `k_trellis_gdn_out_fused_gemv` prep (RMS over the 128-wide head, gated sigmoid, BF16).
        const float* y_raw = x_m + static_cast<size_t>(m) * K;
        const float* z_in = z_m + static_cast<size_t>(m) * K;
        const float y0 = y_raw[kb + lane];
        const float y1 = y_raw[kb + lane + 32u];
        const float y2 = y_raw[kb + lane + 64u];
        const float y3 = y_raw[kb + lane + 96u];
        float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
        sq = trellis::warp_sum_trellis(sq);
        const float r_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float z0 = z_in[kb + lane];
        const float z1 = z_in[kb + lane + 32u];
        const float z2 = z_in[kb + lane + 64u];
        const float z3 = z_in[kb + lane + 96u];
        F32x4 xv;
        xv.x = trellis::bf16_round_f32_trellis(y0 * r_rms * nw0 * (1.0f / (1.0f + expf(-z0)))) *
               trellis::ld_f16_ro(suh_f16 + kb + lane);
        xv.y = trellis::bf16_round_f32_trellis(y1 * r_rms * nw1 * (1.0f / (1.0f + expf(-z1)))) *
               trellis::ld_f16_ro(suh_f16 + kb + lane + 32u);
        xv.z = trellis::bf16_round_f32_trellis(y2 * r_rms * nw2 * (1.0f / (1.0f + expf(-z2)))) *
               trellis::ld_f16_ro(suh_f16 + kb + lane + 64u);
        xv.w = trellis::bf16_round_f32_trellis(y3 * r_rms * nw3 * (1.0f / (1.0f + expf(-z3)))) *
               trellis::ld_f16_ro(suh_f16 + kb + lane + 96u);
        const F32x4 r = trellis::stq_h128_warp(xv, lane);
        dst[lane] = r.x;
        dst[lane + 32u] = r.y;
        dst[lane + 64u] = r.z;
        dst[lane + 96u] = r.w;
      } else {
        vx_h128_block(x_m + static_cast<size_t>(m) * K, suh_f16, kb, dst, lane);
      }
    }
    __syncthreads();

    const uint32_t* wp = trellis_u32 + static_cast<size_t>(hb0 * 8u) * row_stride_w +
                         static_cast<size_t>(ot) * static_cast<size_t>(W);
    vx_kloop<RATE_N, MR>(wp, row_stride_w, addr, s_x, hb_cnt * 8u, prow, M, acc);
    __syncthreads();
  }

#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    if (m < M)
      trellis::warp_reduce_1tile_to_smem(acc[m][0], acc[m][1], acc[m][2], acc[m][3], warp_id, lane,
                                         s_out[m]);
  }
  __syncthreads();

  if (split_k == 1u) {
    if (warp_id < M) {
      const F32x4 v = {s_out[warp_id][lane], s_out[warp_id][lane + 32u], s_out[warp_id][lane + 64u],
                       s_out[warp_id][lane + 96u]};
      vx_store_h128_svh(v, svh_f16 + col0, y_out + static_cast<size_t>(warp_id) * N + col0, lane);
    }
    return;
  }

  const size_t total_cols = static_cast<size_t>(total_blks) * 128u;
  const size_t gcol0 = static_cast<size_t>(g_blk) * 128u;
  if (warp_id < M) {
    float* dst = ws + (static_cast<size_t>(sk) * VX_MAX_M + warp_id) * total_cols + gcol0;
    dst[lane] = s_out[warp_id][lane];
    dst[lane + 32u] = s_out[warp_id][lane + 32u];
    dst[lane + 64u] = s_out[warp_id][lane + 64u];
    dst[lane + 96u] = s_out[warp_id][lane + 96u];
    __threadfence();
  }
  __syncthreads();
  if (tid == 0u) s_done = atomicAdd(ctrs + g_blk, 1u) + 1u;
  __syncthreads();
  if (s_done != split_k) return;
  __threadfence();
  if (warp_id < M) {
    const F32x4 v = vx_ordered_sum(ws + static_cast<size_t>(warp_id) * total_cols + gcol0,
                                   static_cast<size_t>(VX_MAX_M) * total_cols, split_k, lane);
    vx_store_h128_svh(v, svh_f16 + col0, y_out + static_cast<size_t>(warp_id) * N + col0, lane);
  }
  __syncthreads();
  if (tid == 0u) atomicExch(ctrs + g_blk, 0u);
}

template <uint32_t RATE_N, bool GDN>
cudaError_t launch_rate(const float* x_m, const float* z_m, const float* norm_w,
                        const trellis::BatchedDenseDesc& d, uint32_t M, uint32_t K,
                        uint32_t split_k, float eps, const VxWs& w, cudaStream_t st) {
  const dim3 grid(d.blk_offsets[d.n_projs], split_k, 1u);
  if (M <= 1u) {
    k_vx_gemv<RATE_N, 1u, GDN>
        <<<grid, 256u, 0, st>>>(x_m, z_m, norm_w, d, w.ws, w.ctrs, K, split_k, M, eps);
  } else if (M <= 2u) {
    k_vx_gemv<RATE_N, 2u, GDN>
        <<<grid, 256u, 0, st>>>(x_m, z_m, norm_w, d, w.ws, w.ctrs, K, split_k, M, eps);
  } else if (M <= 4u) {
    k_vx_gemv<RATE_N, 4u, GDN>
        <<<grid, 256u, 0, st>>>(x_m, z_m, norm_w, d, w.ws, w.ctrs, K, split_k, M, eps);
  } else {
    k_vx_gemv<RATE_N, 6u, GDN>
        <<<grid, 256u, 0, st>>>(x_m, z_m, norm_w, d, w.ws, w.ctrs, K, split_k, M, eps);
  }
  return cudaGetLastError();
}

template <bool GDN>
cudaError_t launch_any(int rate_n, const float* x_m, const float* z_m, const float* norm_w,
                       const trellis::BatchedDenseDesc& d, uint32_t M, uint32_t K, uint32_t split_k,
                       float eps, const VxWs& w, cudaStream_t st) {
  if (M == 0u || M > VX_MAX_M || K == 0u || (K & 127u) != 0u || d.n_projs == 0u ||
      d.n_projs > trellis::MAX_BATCH_PROJS || split_k == 0u || split_k > (K >> 7u) ||
      split_k > 65535u) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t p = 0u; p < d.n_projs; ++p) {
    if (d.n_cols[p] == 0u || (d.n_cols[p] & 127u) != 0u ||
        d.blk_offsets[p + 1u] != d.blk_offsets[p] + (d.n_cols[p] >> 7u)) {
      return cudaErrorInvalidValue;
    }
  }
  const uint32_t total_blks = d.blk_offsets[d.n_projs];
  if (split_k > 1u) {
    const size_t need = static_cast<size_t>(split_k) * VX_MAX_M * total_blks * 128u;
    if (w.ws == nullptr || w.ctrs == nullptr || w.ws_floats < need || w.ctr_slots < total_blks) {
      return cudaErrorInvalidValue;
    }
  }
  switch (rate_n) {
#define VX_RATE_CASE(R) \
  case R:               \
    return launch_rate<R##u, GDN>(x_m, z_m, norm_w, d, M, K, split_k, eps, w, st);
    TRELLIS_FOR_EACH_STQ_RATE(VX_RATE_CASE)
#undef VX_RATE_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

trellis::BatchedDenseDesc single_desc(const uint32_t* trellis_u32, const uint16_t* suh_f16,
                                      const uint16_t* svh_f16, float* y_m, uint32_t N) {
  trellis::BatchedDenseDesc d{};
  d.n_projs = 1u;
  d.blk_offsets[0] = 0u;
  d.blk_offsets[1] = N >> 7u;
  d.n_cols[0] = N;
  d.trellis_p[0] = trellis_u32;
  d.suh_p[0] = suh_f16;
  d.svh_p[0] = svh_f16;
  d.y_out_p[0] = y_m;
  return d;
}

}  // namespace

cudaError_t launch_vx_batched_gemv(int rate_n, const float* x_m,
                                   const trellis::BatchedDenseDesc& desc, uint32_t M, uint32_t K,
                                   uint32_t split_k, const VxWs& w, cudaStream_t stream) {
  return launch_any<false>(rate_n, x_m, nullptr, nullptr, desc, M, K, split_k, 0.0f, w, stream);
}

cudaError_t launch_vx_dense_gemv(int rate_n, const float* x_m, const uint32_t* trellis_u32,
                                 const uint16_t* suh_f16, const uint16_t* svh_f16, float* y_m,
                                 uint32_t M, uint32_t K, uint32_t N, uint32_t split_k,
                                 const VxWs& w, cudaStream_t stream) {
  if (N == 0u || (N & 127u) != 0u) return cudaErrorInvalidValue;
  return launch_any<false>(rate_n, x_m, nullptr, nullptr,
                           single_desc(trellis_u32, suh_f16, svh_f16, y_m, N), M, K, split_k, 0.0f,
                           w, stream);
}

cudaError_t launch_vx_gdn_out_fused(int rate_n, const float* y_raw_m, const float* z_m,
                                    const float* norm_w, const uint32_t* trellis_u32,
                                    const uint16_t* suh_f16, const uint16_t* svh_f16, float* y_m,
                                    uint32_t M, uint32_t K, uint32_t N, uint32_t split_k, float eps,
                                    const VxWs& w, cudaStream_t stream) {
  if (N == 0u || (N & 127u) != 0u || z_m == nullptr || norm_w == nullptr)
    return cudaErrorInvalidValue;
  return launch_any<true>(rate_n, y_raw_m, z_m, norm_w,
                          single_desc(trellis_u32, suh_f16, svh_f16, y_m, N), M, K, split_k, eps, w,
                          stream);
}

}  // namespace vx
