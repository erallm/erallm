// Wave 6 prefill MoE routing plan: deterministic multi-CTA counting sort + 64-token tile planner.
// Replaces the single-CTA planner, whose 256 expert threads each scanned all T * topk assignments twice
// (ERALLM_CUDA_PROFILE: 600 us / layer at T = 2048 on one SM). Output is element-identical to it:
// per expert, rows sorted by ascending flat index `t * topk + slot`; expert blocks in ascending expert order;
// tiles of <= 64 rows per expert in the same order; invalid ids (< 0 or >= ne) are skipped.
//   k_moe_plan_count   : grid (n_chunks), 256 thr: per-256-assignment-chunk expert histogram -> cnt[c][e]
//                        (shared atomics only count, so the result is order-independent).
//   k_moe_plan_scan    : grid (1), 256 thr (thread = expert): cnt[c][e] -> global start of expert e's rows of
//                        chunk c (exclusive over chunks, plus the exclusive expert scan); tile table + count.
//   k_moe_plan_scatter : grid (n_chunks), 256 thr: rank inside the chunk among equal ids (ascending), store.
// clang-format off
#include "erallm_internal.h"

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace trellis {
namespace {

constexpr uint32_t kChunk = 256u;

__global__ __launch_bounds__(256) void k_moe_plan_count(const int32_t* __restrict__ r_idx,
                                                        uint32_t* __restrict__ cnt, uint32_t total,
                                                        uint32_t ne) {
  __shared__ uint32_t s_cnt[kChunk];
  const uint32_t tid = threadIdx.x;
  s_cnt[tid] = 0u;
  __syncthreads();
  const uint32_t i = blockIdx.x * kChunk + tid;
  if (i < total) {
    const int32_t e = r_idx[i];
    if (e >= 0 && static_cast<uint32_t>(e) < ne) atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();
  cnt[static_cast<size_t>(blockIdx.x) * kChunk + tid] = s_cnt[tid];
}

__global__ __launch_bounds__(256, 1) void k_moe_plan_scan(uint32_t* __restrict__ cnt,
                                                          uint32_t n_chunks, uint32_t ne,
                                                          uint32_t* __restrict__ d_num_tiles,
                                                          int32_t* __restrict__ tile_e,
                                                          uint32_t* __restrict__ tile_start,
                                                          uint32_t* __restrict__ tile_len) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5u;
  __shared__ uint32_t s_warp_cnt[8];
  __shared__ uint32_t s_warp_tile[8];

  // Exclusive prefix over chunks, in place (batches of 8 independent loads hide L2 latency).
  uint32_t my_cnt = 0u;
  for (uint32_t c0 = 0u; c0 < n_chunks; c0 += 8u) {
    uint32_t v[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      v[j] = (c0 + j < n_chunks) ? cnt[static_cast<size_t>(c0 + j) * kChunk + tid] : 0u;
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      if (c0 + j < n_chunks) cnt[static_cast<size_t>(c0 + j) * kChunk + tid] = my_cnt;
      my_cnt += v[j];
    }
  }
  if (tid >= ne) my_cnt = 0u;
  const uint32_t my_tiles = (my_cnt + 63u) >> 6u;

  // Exclusive scan of counts and tiles across experts (same warp-shuffle scheme as the old planner).
  uint32_t inc_c = my_cnt;
  uint32_t inc_t = my_tiles;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
    const uint32_t pt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
    if (lane >= static_cast<uint32_t>(off)) {
      inc_c += pc;
      inc_t += pt;
    }
  }
  if (lane == 31u) {
    s_warp_cnt[warp_id] = inc_c;
    s_warp_tile[warp_id] = inc_t;
  }
  __syncthreads();
  if (tid == 0u) {
    uint32_t rc = 0u, rt = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t tc = s_warp_cnt[w];
      const uint32_t tt = s_warp_tile[w];
      s_warp_cnt[w] = rc;
      s_warp_tile[w] = rt;
      rc += tc;
      rt += tt;
    }
    d_num_tiles[0] = rt;
  }
  __syncthreads();
  const uint32_t my_off = (inc_c - my_cnt) + s_warp_cnt[warp_id];
  const uint32_t my_toff = (inc_t - my_tiles) + s_warp_tile[warp_id];
  for (uint32_t k = 0u; k < my_tiles; ++k) {
    const uint32_t rem = my_cnt - k * 64u;
    tile_e[my_toff + k] = static_cast<int32_t>(tid);
    tile_start[my_toff + k] = my_off + k * 64u;
    tile_len[my_toff + k] = (rem < 64u) ? rem : 64u;
  }
  if (tid < ne) {
    for (uint32_t c = 0u; c < n_chunks; ++c) cnt[static_cast<size_t>(c) * kChunk + tid] += my_off;
  }
}

__global__ __launch_bounds__(256) void k_moe_plan_scatter(
    const int32_t* __restrict__ r_idx, const float* __restrict__ r_sc,
    const uint32_t* __restrict__ base, uint32_t total, uint32_t ne, uint32_t topk,
    int32_t* __restrict__ perm_tok, int32_t* __restrict__ perm_slot, float* __restrict__ perm_wt) {
  __shared__ int32_t s_idx[kChunk];
  const uint32_t tid = threadIdx.x;
  const uint32_t i = blockIdx.x * kChunk + tid;
  s_idx[tid] = (i < total) ? r_idx[i] : -1;
  __syncthreads();
  const int32_t e = s_idx[tid];
  if (i >= total || e < 0 || static_cast<uint32_t>(e) >= ne) return;
  uint32_t rank = 0u;
  for (uint32_t j = 0u; j < tid; ++j) rank += (s_idx[j] == e) ? 1u : 0u;
  const uint32_t dst =
      base[static_cast<size_t>(blockIdx.x) * kChunk + static_cast<uint32_t>(e)] + rank;
  perm_tok[dst] = static_cast<int32_t>(i / topk);
  perm_slot[dst] = static_cast<int32_t>(i % topk);
  perm_wt[dst] = r_sc[i];
}

}  // namespace

cudaError_t launch_moe_prefill_route_tile_plan(const int32_t* r_idx, const float* r_sc,
                                               uint32_t* d_num_tiles, int32_t* tile_e,
                                               uint32_t* tile_start, uint32_t* tile_len,
                                               int32_t* perm_tok, int32_t* perm_slot,
                                               float* perm_wt, uint32_t* plan_cnt, uint32_t T,
                                               uint32_t ne, uint32_t topk, cudaStream_t stream) {
  if (T == 0u || ne == 0u || ne > 256u || topk == 0u || topk > ne || plan_cnt == nullptr)
    return cudaErrorInvalidValue;
  if (static_cast<uint64_t>(T) * topk > 0x7FFFFFFFull) return cudaErrorInvalidValue;
  const uint32_t total = T * topk;
  const uint32_t n_chunks = (total + kChunk - 1u) / kChunk;
  k_moe_plan_count<<<n_chunks, kChunk, 0, stream>>>(r_idx, plan_cnt, total, ne);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_moe_plan_scan<<<1u, kChunk, 0, stream>>>(plan_cnt, n_chunks, ne, d_num_tiles, tile_e,
                                             tile_start, tile_len);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_moe_plan_scatter<<<n_chunks, kChunk, 0, stream>>>(r_idx, r_sc, plan_cnt, total, ne, topk,
                                                      perm_tok, perm_slot, perm_wt);
  return cudaGetLastError();
}

}  // namespace trellis
