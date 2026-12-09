// Wave 6C pool-parallel QSA prefill pool scorer (idx_hd == 128, sm_75+, 0 spills): bit-identical replacement for
// `k_qsa_prefill_score_tile_q16`. The reference scores one pool per warp: lane L folds dims {L, L+32, L+64, L+96}
// with a 4-term fmaf chain from 0.0f, `warp_sum` (xor 16, 8, 4, 2, 1) reduces the 32 lane partials, and positive
// head dots accumulate as `total += dot * inv_sqrt` in head order. Here one thread owns one (row, pool) pair per
// row slot and evaluates the SAME lane partials and the SAME butterfly pairing tree (`w6c::xor_tree`, the value
// lane 0 of the reference holds), so each score keeps its exact bits while the 32-wide shuffle chains and the per-row
// q re-reads disappear.
// Tile: 16 rows x 64 pools per 256-thread CTA; K tile resident in smem (float4 per lane index, stride 33 float4 =>
// conflict-free LDS.128), Q staged one head at a time (warp-broadcast loads). Both tiles are staged warp-per-pool /
// warp-per-row with `make_float4` (conflict-free STS.128). 41.8 KiB static smem.
// FP32 contract (see `wave6c_kernels.h`): finite inputs whose lane FMAs, butterfly sums and head accumulation stay
// finite; no extreme-value / subnormal fallback path exists.
// clang-format off
#include "wave6c_kernels.h"
#include "wave6c_tree.cuh"

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace w6c {
namespace {

constexpr uint32_t kHd = kQsaScoreHd;
constexpr uint32_t kRows = kQsaScoreRows;
constexpr uint32_t kPools = kQsaScorePools;
constexpr uint32_t kRowsPerThread = 4u;
constexpr uint32_t kKStride = 33u;
static_assert(kPools * (kRows / kRowsPerThread) == 256u, "256 threads = 64 pools x 4 row groups");

struct Row4 {
  float r0, r1, r2, r3;
};
__device__ __forceinline__ Row4 operator+(const Row4& a, const Row4& b) {
  return Row4{a.r0 + b.r0, a.r1 + b.r1, a.r2 + b.r2, a.r3 + b.r3};
}

// Reference lane L partial (`lane_fma4`): dims L, L+32, L+64, L+96 = float4 components x, y, z, w.
__device__ __forceinline__ float lane_part(const float4& q, const float4& k) {
  return lane_fma4(q.x, q.y, q.z, q.w, k.x, k.y, k.z, k.w);
}

// Warp-reduced dots of 4 rows against one pool: `xor_tree` node(5, 0) over the 32 lane partials.
// qrow: 4 consecutive smem rows of 32 float4 each; kp: this thread's pool (32 float4).
__device__ __forceinline__ Row4 row4_dots(const float4* __restrict__ qrow,
                                          const float4* __restrict__ kp) {
  return xor_tree<5u, 0u>([&](auto lane) {
    constexpr uint32_t I = decltype(lane)::value;
    const float4 k = kp[I];
    return Row4{lane_part(qrow[I], k), lane_part(qrow[32u + I], k), lane_part(qrow[64u + I], k),
                lane_part(qrow[96u + I], k)};
  });
}

__global__ __launch_bounds__(256, 2) void k_qsa_prefill_score_pool_par(
    const float* __restrict__ idx_q_rot,   // rows [t0, t0 + bt): [bt, idx_nh, 128]
    const float* __restrict__ idx_k_pool,  // [max_pools, 128]
    float* __restrict__ scores,            // [bt, stride]
    uint32_t bt, uint32_t row_pos0, uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
    uint32_t kpool) {
  __shared__ float4 s_k[kPools * kKStride];
  __shared__ float4 s_q[kRows * 32u];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u, lane = tid & 31u;  // 8 warps
  const uint32_t p0 = blockIdx.x * kPools;
  const uint32_t r0 = blockIdx.y * kRows;
  if (r0 >= bt) return;
  const uint32_t r_end = (r0 + kRows < bt) ? (r0 + kRows) : bt;
  // 64-bit position sums: never wrap u32 even if a caller bypasses the launcher's pos0 + bt <= INT32_MAX check.
  const uint32_t n_valid_hi =
      static_cast<uint32_t>((static_cast<uint64_t>(row_pos0) + r_end) / kpool);
  if (p0 >= n_valid_hi) return;

  // K tile: 64 pools x 128 dims, pools >= n_valid_hi zero-filled (never written back). One warp per pool: lane L
  // reads dims L, L+32, L+64, L+96 (4 coalesced 128 B lines) and stores ONE float4 (x..w = those dims) at index L,
  // so the warp writes 32 consecutive float4s (conflict-free STS.128; no type punning).
  for (uint32_t pl = warp; pl < kPools; pl += 8u) {
    const uint32_t p = p0 + pl;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p < n_valid_hi) {
      const float* kp = idx_k_pool + static_cast<size_t>(p) * kHd + lane;
      v = make_float4(__ldg(kp), __ldg(kp + 32u), __ldg(kp + 64u), __ldg(kp + 96u));
    }
    s_k[pl * kKStride + lane] = v;
  }

  const uint32_t pl = tid & (kPools - 1u);
  const uint32_t rg = tid / kPools;  // rows r0 + 4 rg .. + 3
  const float inv_sqrt = rsqrtf(static_cast<float>(idx_hd));
  Row4 total{0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
    __syncthreads();  // previous head's Q consumed (and K tile visible on the first pass)
    for (uint32_t rl = warp; rl < kRows;
         rl += 8u) {  // same lane pack as the K tile, one warp per row
      const uint32_t r = r0 + rl;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < r_end) {
        const float* qp = idx_q_rot + (static_cast<size_t>(r) * idx_nh + ih) * kHd + lane;
        v = make_float4(__ldg(qp), __ldg(qp + 32u), __ldg(qp + 64u), __ldg(qp + 96u));
      }
      s_q[rl * 32u + lane] = v;
    }
    __syncthreads();
    const Row4 dot = row4_dots(s_q + rg * kRowsPerThread * 32u, s_k + pl * kKStride);
    if (dot.r0 > 0.0f) total.r0 += dot.r0 * inv_sqrt;
    if (dot.r1 > 0.0f) total.r1 += dot.r1 * inv_sqrt;
    if (dot.r2 > 0.0f) total.r2 += dot.r2 * inv_sqrt;
    if (dot.r3 > 0.0f) total.r3 += dot.r3 * inv_sqrt;
  }

  const uint32_t p = p0 + pl;
  const float out[4] = {total.r0, total.r1, total.r2, total.r3};
#pragma unroll
  for (uint32_t j = 0u; j < kRowsPerThread; ++j) {
    const uint32_t r = r0 + rg * kRowsPerThread + j;
    const bool live =
        r < r_end && p < (static_cast<uint64_t>(row_pos0) + r + 1u) / kpool;  // row r's pools
    if (live) scores[static_cast<size_t>(r) * stride + p] = out[j];
  }
}

}  // namespace

cudaError_t launch_qsa_prefill_score_pool_par(const float* idx_q_rot, const float* idx_k_pool,
                                              float* scores, uint32_t bt, uint32_t row_pos0,
                                              uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
                                              uint32_t kpool, cudaStream_t stream) {
  const QsaScorePlan plan = qsa_score_pool_par_plan(idx_q_rot, idx_k_pool, scores, bt, row_pos0,
                                                    stride, idx_nh, idx_hd, kpool);
  if (plan.verdict == QsaScoreVerdict::no_pools) return cudaSuccess;
  if (plan.verdict != QsaScoreVerdict::launch) return cudaErrorInvalidValue;
  k_qsa_prefill_score_pool_par<<<dim3(plan.gx, plan.gy), dim3(256u), 0, stream>>>(
      idx_q_rot, idx_k_pool, scores, bt, row_pos0, stride, idx_nh, idx_hd, kpool);
  return cudaGetLastError();
}

}  // namespace w6c
