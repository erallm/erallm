// Wave 4 QSA v2 kernels (sm_89, 0 spills): unbounded streaming radix top-M pool selection for decode,
// multi-row verify, and tiled 16-query prefill scoring; the opt-in sparse prefill SDPA route (union MMA kernel
// in prefill_qsa_mma.cu); opt-in GQA-8 shared-KV LDG.E.128 decode (split-S) and multi-row verify SDPA.
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_prefill_gqa.h"
#include "qsa_v2_kernels.cuh"
#include "wave6c_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
// clang-format on

namespace q4qsa2 {
using namespace q4math;

namespace {
inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
}  // namespace

// =============================================================================
// Part A: unbounded selectors (decode, verify, prefill). Grid: rows, Block: 256.
// =============================================================================
__global__ __launch_bounds__(256, 1) void k_qsa_select_cells_unbounded(
    const float* __restrict__ pool_scores, const int32_t* __restrict__ pos_buf,
    int32_t* __restrict__ sel_cells, int32_t* __restrict__ sel_len_buf, uint32_t kpool,
    uint32_t budget) {
  __shared__ RadixSelSmem sm;
  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  if (seq_len <= budget) {
    if (threadIdx.x == 0u) sel_len_buf[0] = static_cast<int32_t>(seq_len);
    return;
  }
  emit_cells_and_tail(pool_scores, sel_cells, sel_len_buf, seq_len, kpool, budget, sm);
}

__global__ __launch_bounds__(256, 1) void k_qsa_verify_select_cells_m_unbounded(
    const float* __restrict__ pool_scores_m, const int32_t* __restrict__ ctl, uint32_t kv_base_arg,
    int32_t* __restrict__ sel_cells_m, int32_t* __restrict__ sel_len_m, uint32_t M,
    uint32_t max_pools, uint32_t kpool, uint32_t budget) {
  __shared__ RadixSelSmem sm;
  const uint32_t t = blockIdx.x;
  if (t >= M) return;
  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t seq_len = kv_base + t + 1u;
  if (seq_len <= budget) {
    if (threadIdx.x == 0u) sel_len_m[t] = static_cast<int32_t>(seq_len);
    return;
  }
  emit_cells_and_tail(pool_scores_m + static_cast<size_t>(t) * max_pools,
                      sel_cells_m + static_cast<size_t>(t) * (budget + kpool), sel_len_m + t,
                      seq_len, kpool, budget, sm);
}

// Pass 1: exact pool scores for 16 query rows sharing one `idx_k_pool[p]` register copy per warp.
// Same per-lane fmaf order + warp_sum + positive-head accumulation as `k_qsa_prefill_select_pools`.
// Grid: (ceil(n_pool_hi / 8), ceil(bt / 16)), Block: 256 (8 warps = 8 pools, zero syncs).
__global__ __launch_bounds__(256, 4) void k_qsa_prefill_score_tile_q16(
    const float* __restrict__ idx_q_rot,   // rows [t0, t0 + bt): [bt, idx_nh, idx_hd]
    const float* __restrict__ idx_k_pool,  // [max_pools, idx_hd]
    float* __restrict__ scores,            // [bt, stride]
    uint32_t bt, uint32_t row_pos0, uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
    uint32_t kpool) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t p = blockIdx.x * 8u + warp_id;
  const uint32_t r0 = blockIdx.y * 16u;
  if (r0 >= bt) return;
  const uint32_t r_end = (r0 + 16u < bt) ? (r0 + 16u) : bt;
  if (p >= (row_pos0 + r_end) / kpool) return;

  const float* kp = idx_k_pool + static_cast<size_t>(p) * idx_hd;
  float kr[8];
#pragma unroll
  for (uint32_t j = 0u; j < 8u; ++j) {
    const uint32_t i = lane + j * 32u;
    kr[j] = (i < idx_hd) ? __ldg(kp + i) : 0.0f;
  }
  const float inv_sqrt = rsqrtf(static_cast<float>(idx_hd));
  for (uint32_t r = r0; r < r_end; ++r) {
    if (p >= (row_pos0 + r + 1u) / kpool) continue;
    const float* q_t = idx_q_rot + static_cast<size_t>(r) * idx_nh * idx_hd;
    float total = 0.0f;
    for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
      const float* qp = q_t + static_cast<size_t>(ih) * idx_hd;
      float dot = 0.0f;
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t i = lane + j * 32u;
        if (i < idx_hd) dot = fmaf(__ldg(qp + i), kr[j], dot);
      }
      dot = warp_sum(dot);
      if (dot > 0.0f) total += dot * inv_sqrt;
    }
    if (lane == 0u) scores[static_cast<size_t>(r) * stride + p] = total;
  }
}

// Pass 2: per-row unbounded radix select -> strictly ascending `sel_pools[t0 + r, 0..top_m)`.
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_radix_select_unbounded(
    const float* __restrict__ scores, int32_t* __restrict__ sel_pools,  // both offset to row t0
    uint32_t row_pos0, uint32_t stride, uint32_t kpool, uint32_t budget) {
  __shared__ RadixSelSmem sm;
  const uint32_t r = blockIdx.x;
  const uint32_t q_len = row_pos0 + r + 1u;
  if (q_len <= budget) return;
  const uint32_t n_pool = q_len / kpool;
  const uint32_t top_m = budget / kpool;
  const uint32_t pick = (top_m < n_pool) ? top_m : n_pool;
  int32_t* dst = sel_pools + static_cast<size_t>(r) * top_m;
  radix_select_ascending(scores + static_cast<size_t>(r) * stride, n_pool, pick, sm,
                         [&](uint32_t slot, uint32_t p) { dst[slot] = static_cast<int32_t>(p); });
}

// =============================================================================
// Part C: GQA-8 shared-KV LDG.E.128 decode (split-S) and multi-row verify (hd == 256).
// 8 warps = 8 query heads of one KV head share each 16-row K/V tile (16 KiB smem).
// =============================================================================
struct GqaAcc {
  float q[8];
  float a[8];
  float m;
  float l;
};

__device__ __forceinline__ void gqa_load_q(GqaAcc& acc, const float* __restrict__ qp) {
  const float4 q03 = *reinterpret_cast<const float4*>(qp);
  const float4 q47 = *reinterpret_cast<const float4*>(qp + 4u);
  constexpr float scale = 0.0625f;  // 1 / sqrt(256)
  acc.q[0] = q03.x * scale;
  acc.q[1] = q03.y * scale;
  acc.q[2] = q03.z * scale;
  acc.q[3] = q03.w * scale;
  acc.q[4] = q47.x * scale;
  acc.q[5] = q47.y * scale;
  acc.q[6] = q47.z * scale;
  acc.q[7] = q47.w * scale;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) acc.a[i] = 0.0f;
  acc.m = -INFINITY;  // osm_*: no contributing key yet
  acc.l = 0.0f;
}

// Cooperative 256-thread load of `bk <= 16` K/V rows (2 uint4 of K + 2 of V per thread).
__device__ __forceinline__ void gqa_load_kv_tile(uint16_t (*s_k)[256], uint16_t (*s_v)[256],
                                                 const uint16_t* __restrict__ k_cache,
                                                 const uint16_t* __restrict__ v_cache,
                                                 const int32_t* __restrict__ cells, uint32_t k0,
                                                 uint32_t bk, uint32_t nkv, uint32_t kh) {
#pragma unroll
  for (uint32_t step = 0u; step < 2u; ++step) {
    const uint32_t vidx = threadIdx.x + step * 256u;
    const uint32_t j = vidx >> 5u;
    const uint32_t l = vidx & 31u;
    if (j < bk) {
      const uint32_t cell = (cells != nullptr) ? static_cast<uint32_t>(cells[k0 + j]) : (k0 + j);
      const size_t off = (static_cast<size_t>(cell) * nkv + kh) * 256u + l * 8u;
      *reinterpret_cast<uint4*>(&s_k[j][l * 8u]) =
          __ldg(reinterpret_cast<const uint4*>(k_cache + off));
      *reinterpret_cast<uint4*>(&s_v[j][l * 8u]) =
          __ldg(reinterpret_cast<const uint4*>(v_cache + off));
    }
  }
}

// Same per-lane fmaf order as `k_qsa_flash_decode_part_hd256`; osm_* online softmax (-inf scores skipped,
// +inf exact 0/1 weights, NaN propagates). `score` is warp-uniform (xor butterfly), so the skip is too.
__device__ __forceinline__ void gqa_consume_tile(GqaAcc& acc, const uint16_t (*s_k)[256],
                                                 const uint16_t (*s_v)[256], uint32_t bk,
                                                 uint32_t lane) {
  for (uint32_t j = 0u; j < bk; ++j) {
    const uint4 k4 = *reinterpret_cast<const uint4*>(&s_k[j][lane * 8u]);
    float dot = 0.0f;
    dot = fmaf(acc.q[0], bf16_to_f32(k4.x & 0xFFFFu), dot);
    dot = fmaf(acc.q[1], bf16_to_f32(k4.x >> 16u), dot);
    dot = fmaf(acc.q[2], bf16_to_f32(k4.y & 0xFFFFu), dot);
    dot = fmaf(acc.q[3], bf16_to_f32(k4.y >> 16u), dot);
    dot = fmaf(acc.q[4], bf16_to_f32(k4.z & 0xFFFFu), dot);
    dot = fmaf(acc.q[5], bf16_to_f32(k4.z >> 16u), dot);
    dot = fmaf(acc.q[6], bf16_to_f32(k4.w & 0xFFFFu), dot);
    dot = fmaf(acc.q[7], bf16_to_f32(k4.w >> 16u), dot);
    const float score = warp_sum(dot);
    if (qsa_is_neginf(score)) continue;
    const float m_new = osm_max(acc.m, score);
    const float alpha = osm_weight(acc.m, m_new);
    const float p = osm_weight(score, m_new);
    acc.l = acc.l * alpha + p;
    acc.m = m_new;
    const uint4 v4 = *reinterpret_cast<const uint4*>(&s_v[j][lane * 8u]);
    acc.a[0] = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), acc.a[0] * alpha);
    acc.a[1] = fmaf(p, bf16_to_f32(v4.x >> 16u), acc.a[1] * alpha);
    acc.a[2] = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), acc.a[2] * alpha);
    acc.a[3] = fmaf(p, bf16_to_f32(v4.y >> 16u), acc.a[3] * alpha);
    acc.a[4] = fmaf(p, bf16_to_f32(v4.z & 0xFFFFu), acc.a[4] * alpha);
    acc.a[5] = fmaf(p, bf16_to_f32(v4.z >> 16u), acc.a[5] * alpha);
    acc.a[6] = fmaf(p, bf16_to_f32(v4.w & 0xFFFFu), acc.a[6] * alpha);
    acc.a[7] = fmaf(p, bf16_to_f32(v4.w >> 16u), acc.a[7] * alpha);
  }
}

// Grid: (nkv, split_s, (gqa + 7) / 8), Block: 256. Writes the baseline [nq, split_s] partial layout.
__global__ __launch_bounds__(256, 4) void k_qsa_decode_gqa_part_hd256(
    const float* __restrict__ q_rot, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const int32_t* __restrict__ pos_buf,
    const int32_t* __restrict__ sel_cells, const int32_t* __restrict__ sel_len_buf,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t nq, uint32_t nkv, uint32_t budget, uint32_t split_s) {
  const uint32_t kh = blockIdx.x;
  const uint32_t sp = blockIdx.y;
  if (kh >= nkv || sp >= split_s) return;
  const uint32_t gqa = nq / nkv;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t local_g = blockIdx.z * 8u + warp_id;
  const bool active = local_g < gqa;
  const uint32_t h = kh * gqa + local_g;

  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  const bool use_sel = (sel_cells != nullptr && sel_len_buf != nullptr && seq_len > budget);
  const uint32_t total_n = use_sel ? static_cast<uint32_t>(sel_len_buf[0]) : seq_len;
  const uint32_t t0 = qsa_split_bound(total_n, sp, split_s);
  const uint32_t t1 = qsa_split_bound(total_n, sp + 1u, split_s);

  alignas(16) __shared__ uint16_t s_k[16][256];
  alignas(16) __shared__ uint16_t s_v[16][256];
  GqaAcc acc;
  gqa_load_q(acc, q_rot + static_cast<size_t>(active ? h : 0u) * 256u + lane * 8u);
  for (uint32_t k0 = t0; k0 < t1; k0 += 16u) {
    const uint32_t bk = (k0 + 16u <= t1) ? 16u : (t1 - k0);
    gqa_load_kv_tile(s_k, s_v, k_cache, v_cache, use_sel ? sel_cells : nullptr, k0, bk, nkv, kh);
    __syncthreads();
    if (active) gqa_consume_tile(acc, s_k, s_v, bk, lane);
    __syncthreads();
  }
  if (!active) return;
  float* ob = part_out + (static_cast<size_t>(h) * split_s + sp) * 256u + lane * 8u;
  *reinterpret_cast<float4*>(ob) = make_float4(acc.a[0], acc.a[1], acc.a[2], acc.a[3]);
  *reinterpret_cast<float4*>(ob + 4u) = make_float4(acc.a[4], acc.a[5], acc.a[6], acc.a[7]);
  if (lane == 0u) {
    part_m[h * split_s + sp] = acc.m;
    part_l[h * split_s + sp] = acc.l;
  }
}

// Split combine with osm_*: empty / all -inf splits carry m == -inf and are skipped; NaN propagates.
// Exact baseline epilogue `bf16_round((o / l) * sigmoid(gate))`. Grid: (nq), Block: 128.
__global__ __launch_bounds__(128, 4) void k_qsa_decode_reduce_v2(const float* __restrict__ part_out,
                                                                 const float* __restrict__ part_m,
                                                                 const float* __restrict__ part_l,
                                                                 const float* __restrict__ gate,
                                                                 float* __restrict__ o_flat,
                                                                 uint32_t nq, uint32_t split_s) {
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (h >= nq) return;
  float m_max = -INFINITY;
  for (uint32_t sp = 0u; sp < split_s; ++sp) m_max = osm_max(m_max, part_m[h * split_s + sp]);
  float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (uint32_t sp = 0u; sp < split_s; ++sp) {
    const float ms = part_m[h * split_s + sp];
    if (qsa_is_neginf(ms)) continue;
    const float w = osm_weight(ms, m_max);
    l_tot += part_l[h * split_s + sp] * w;
    const size_t ob = (static_cast<size_t>(h) * split_s + sp) * 256u;
    o0 = fmaf(part_out[ob + tid], w, o0);
    o1 = fmaf(part_out[ob + tid + 128u], w, o1);
  }
  const float inv_l = osm_inv_l(l_tot);
  const size_t base = static_cast<size_t>(h) * 256u;
  o_flat[base + tid] = bf16_round_f32((o0 * inv_l) * sigmoid_f32(gate[base + tid]));
  o_flat[base + tid + 128u] = bf16_round_f32((o1 * inv_l) * sigmoid_f32(gate[base + tid + 128u]));
}

// Grid: (nkv, (gqa + 7) / 8, M), Block: 256. Exact `bf16_round(bf16_round(o / l) * sigmoid(gate))`.
__global__ __launch_bounds__(256, 4) void k_qsa_verify_gqa_sdpa_m_hd256(
    const float* __restrict__ q_rot_m, const float* __restrict__ gate_m,
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ ctl, uint32_t kv_base_arg, const int32_t* __restrict__ sel_cells_m,
    const int32_t* __restrict__ sel_len_m, float* __restrict__ o_flat_m, uint32_t M, uint32_t nq,
    uint32_t nkv, uint32_t kpool, uint32_t budget) {
  const uint32_t kh = blockIdx.x;
  const uint32_t t = blockIdx.z;
  if (kh >= nkv || t >= M) return;
  const uint32_t gqa = nq / nkv;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t local_g = blockIdx.y * 8u + warp_id;
  const bool active = local_g < gqa;
  const uint32_t h = kh * gqa + local_g;

  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t seq_len = kv_base + t + 1u;
  const bool sparse = (sel_cells_m != nullptr) && (seq_len > budget);
  const uint32_t n_cells = sparse ? static_cast<uint32_t>(sel_len_m[t]) : seq_len;
  const int32_t* cells =
      sparse ? (sel_cells_m + static_cast<size_t>(t) * (budget + kpool)) : nullptr;

  alignas(16) __shared__ uint16_t s_k[16][256];
  alignas(16) __shared__ uint16_t s_v[16][256];
  const size_t row = static_cast<size_t>(t) * nq + (active ? h : 0u);
  GqaAcc acc;
  gqa_load_q(acc, q_rot_m + row * 256u + lane * 8u);
  for (uint32_t k0 = 0u; k0 < n_cells; k0 += 16u) {
    const uint32_t bk = (k0 + 16u <= n_cells) ? 16u : (n_cells - k0);
    gqa_load_kv_tile(s_k, s_v, k_cache, v_cache, cells, k0, bk, nkv, kh);
    __syncthreads();
    if (active) gqa_consume_tile(acc, s_k, s_v, bk, lane);
    __syncthreads();
  }
  if (!active) return;
  const float inv_l = osm_inv_l(acc.l);
  const float* gp = gate_m + row * 256u + lane * 8u;
  float* op = o_flat_m + row * 256u + lane * 8u;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    op[i] = bf16_round_f32(bf16_round_f32(acc.a[i] * inv_l) * sigmoid_f32(gp[i]));
  }
}

// =============================================================================
// Launch wrappers
// =============================================================================
namespace {
// Per-device completed determinations (see `probe_qsa_bf16_mma_impl`); query failures are never cached.
std::atomic<int> g_bf16_mma_cache[64];

// Raw CUDA query error, after clearing the non-sticky last error it raised.
int qsa_query_err(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return static_cast<int>(err);
}
}  // namespace

cudaError_t probe_qsa_bf16_mma(bool* out_supported, const char** out_reason) {
  *out_supported = false;
  *out_reason = kQsaMmaQueryFailed;
  int dev = 0;
  const int e_dev = qsa_query_err(cudaGetDevice(&dev));
  if (e_dev != 0) return static_cast<cudaError_t>(e_dev);
  const void* fns[2] = {q4pre::qsa_prefill_dense_mma_kernel(), qsa_prefill_union_mma_kernel()};
  return static_cast<cudaError_t>(probe_qsa_bf16_mma_impl(
      dev, g_bf16_mma_cache,
      [](int d, int* major) {
        return qsa_query_err(cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [&fns](int kernel, int* ptx, int* bin) {
        cudaFuncAttributes attr{};
        const int e = qsa_query_err(cudaFuncGetAttributes(&attr, fns[kernel]));
        *ptx = attr.ptxVersion;
        *bin = attr.binaryVersion;
        return e;
      },
      out_supported, out_reason));
}

cudaError_t require_qsa_bf16_mma(const char* caller) {
  bool supported = false;
  const char* reason = nullptr;
  const char* log_reason = nullptr;
  const cudaError_t perr = probe_qsa_bf16_mma(&supported, &reason);
  const int err = qsa_mma_require_verdict(static_cast<int>(perr), supported, reason, &log_reason);
  if (log_reason != nullptr) {
    std::fprintf(stderr, "erallm-cuda: %s: ERALLM_CUDA_QSA_V2=1 requires SM80+ BF16 MMA: %s\n",
                 (caller != nullptr) ? caller : "QSA v2", log_reason);
  }
  return static_cast<cudaError_t>(err);
}

cudaError_t launch_qsa_select_cells_unbounded(const float* pool_scores, const int32_t* pos_buf,
                                              int32_t* sel_cells, int32_t* sel_len_buf,
                                              uint32_t kpool, uint32_t budget,
                                              cudaStream_t stream) {
  if (kpool == 0u) return cudaErrorInvalidValue;
  k_qsa_select_cells_unbounded<<<dim3(1u), dim3(256u), 0, stream>>>(pool_scores, pos_buf, sel_cells,
                                                                    sel_len_buf, kpool, budget);
  return cudaGetLastError();
}

cudaError_t launch_qsa_verify_select_cells_m_unbounded(const float* pool_scores_m,
                                                       const int32_t* ctl, uint32_t kv_base_arg,
                                                       int32_t* sel_cells_m, int32_t* sel_len_m,
                                                       uint32_t M, uint32_t max_pools,
                                                       uint32_t kpool, uint32_t budget,
                                                       cudaStream_t stream) {
  if (M == 0u || kpool == 0u) return cudaErrorInvalidValue;
  k_qsa_verify_select_cells_m_unbounded<<<dim3(M), dim3(256u), 0, stream>>>(
      pool_scores_m, ctl, kv_base_arg, sel_cells_m, sel_len_m, M, max_pools, kpool, budget);
  return cudaGetLastError();
}

cudaError_t launch_qsa_prefill_select_pools_v2(const float* idx_q_rot, const float* idx_k_pool,
                                               int32_t* sel_pools, float* scores, size_t scores_cap,
                                               uint32_t T, uint32_t pos0, uint32_t idx_nh,
                                               uint32_t idx_hd, uint32_t kpool, uint32_t budget,
                                               cudaStream_t stream) {
  // Everything (shape, pos0 + T <= INT32_MAX, all four buffers, Q / K / sel_pools byte extents <= PTRDIFF_MAX) is
  // checked before either early exit below and before any pointer arithmetic on idx_q_rot / sel_pools.
  if (!qsa_v2_select_pools_args_ok(idx_q_rot, idx_k_pool, sel_pools, scores, T, pos0, idx_nh,
                                   idx_hd, kpool, budget)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t t_first = prefill_first_sparse_row(pos0, T, budget);
  if (t_first >= T) return cudaSuccess;
  const uint64_t n_pool_max =
      (static_cast<uint64_t>(pos0) + T) / kpool;  // <= INT32_MAX (checked above)
  if (n_pool_max == 0u) return cudaSuccess;
  const uint32_t bt_max = prefill_tile_rows(scores_cap, n_pool_max, T - t_first);
  if (bt_max == 0u) return cudaErrorInvalidValue;
  const uint32_t stride = static_cast<uint32_t>(n_pool_max);
  for (uint32_t t0 = t_first; t0 < T; t0 += bt_max) {
    const uint32_t bt = (T - t0 < bt_max) ? (T - t0) : bt_max;
    const uint32_t row_pos0 = pos0 + t0;
    const uint32_t np_hi = (row_pos0 + bt) / kpool;
    const uint32_t gy = (bt + 15u) / 16u;
    if (gy > 65535u) return cudaErrorInvalidValue;
    const float* q_t0 = idx_q_rot + static_cast<size_t>(t0) * idx_nh * idx_hd;
    cudaError_t err = cudaSuccess;
    if (w6c::qsa_score_pool_par_ok(idx_nh, idx_hd)) {  // Wave 6C: same bits, pool-parallel threads
      err = w6c::launch_qsa_prefill_score_pool_par(q_t0, idx_k_pool, scores, bt, row_pos0, stride,
                                                   idx_nh, idx_hd, kpool, stream);
    } else {
      k_qsa_prefill_score_tile_q16<<<dim3((np_hi + 7u) / 8u, gy), dim3(256u), 0, stream>>>(
          q_t0, idx_k_pool, scores, bt, row_pos0, stride, idx_nh, idx_hd, kpool);
      err = cudaGetLastError();
    }
    if (err != cudaSuccess) return err;
    k_qsa_prefill_radix_select_unbounded<<<dim3(bt), dim3(256u), 0, stream>>>(
        scores, sel_pools + static_cast<size_t>(t0) * (budget / kpool), row_pos0, stride, kpool,
        budget);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

cudaError_t launch_qsa_prefill_sdpa_bf16_v2(const uint16_t* q_rot_bf16,
                                            const uint16_t* k_cache_bf16,
                                            const uint16_t* v_cache_bf16, const float* qp_gate,
                                            const int32_t* sel_pools, float* o_flat,
                                            uint32_t* union_scratch, size_t union_cap, uint32_t T,
                                            uint32_t pos0, uint32_t nq, uint32_t nkv,
                                            uint32_t kpool, uint32_t budget, cudaStream_t stream) {
  if (!qsa_v2_prefill_args_ok(q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate, sel_pools, o_flat, T,
                              nq, nkv, kpool, budget)) {
    return cudaErrorInvalidValue;  // before any CUDA call; uint4 BF16 loads need 16B-aligned Q / K / V
  }
  // pos0 + T > INT32_MAX, or a sparse suffix with null / < 1 block of union scratch: rejected before the
  // capability probe and before the dense prefix.
  if (!qsa_v2_prefill_pos_ok(T, pos0) ||
      !qsa_v2_union_scratch_ok(union_scratch, union_cap, T, pos0, kpool, budget)) {
    return cudaErrorInvalidValue;
  }
  // No scalar fallback under ERALLM_CUDA_QSA_V2=1.
  const cudaError_t cap = require_qsa_bf16_mma("launch_qsa_prefill_sdpa_bf16_v2");
  if (cap != cudaSuccess) return cap;
  const QsaV2PrefillPlan plan = qsa_v2_prefill_plan(T, pos0, budget);
  const uint32_t t_sp = plan.t_sp;
  if (t_sp > 0u) {
    // Dense causal prefix (q_len <= budget): dense MMA on >= 16 rows (one MMA tile), else scalar causal.
    const cudaError_t err =
        plan.prefix_dense_mma
            ? q4pre::launch_qsa_prefill_sdpa_bf16_mma_hd256(q_rot_bf16, k_cache_bf16, v_cache_bf16,
                                                            qp_gate, o_flat, t_sp, pos0, nq, nkv,
                                                            stream)
            : q4pre::launch_qsa_prefill_sdpa_bf16(
                  q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate, nullptr, o_flat, t_sp, pos0, nq,
                  nkv, 256u, kpool, budget, false, /*qsa_mma_off=*/false, nullptr, 0u, stream);
    if (err != cudaSuccess || !plan.suffix_union_mma) return err;
  }
  const uint32_t T_sp = T - t_sp;
  const size_t row0 = static_cast<size_t>(t_sp) * nq;
  // Sparse suffix: per-block pool union (scratch = the engine's dead prefill score scratch) + GQA union MMA.
  return launch_qsa_prefill_union_gqa(
      q_rot_bf16 + row0 * 256u, k_cache_bf16, v_cache_bf16, qp_gate + row0 * 512u,
      sel_pools + static_cast<size_t>(t_sp) * (budget / kpool), o_flat + row0 * 256u, union_scratch,
      union_cap, T_sp, pos0 + t_sp, nq, nkv, kpool, budget / kpool, stream);
}

cudaError_t launch_qsa_decode_attn_v2(const float* q_rot, const float* gate,
                                      const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                                      const int32_t* pos_buf, const int32_t* sel_cells,
                                      const int32_t* sel_len_buf, float* part_out, float* part_m,
                                      float* part_l, float* o_flat, uint32_t nq, uint32_t nkv,
                                      uint32_t budget, uint32_t split_s, cudaStream_t stream) {
  if (nq == 0u || nkv == 0u || (nq % nkv) != 0u || split_s == 0u || split_s > 65535u ||
      !aligned16(q_rot) || !aligned16(k_cache_bf16) || !aligned16(v_cache_bf16) ||
      !aligned16(part_out)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t gz = (nq / nkv + 7u) / 8u;
  if (gz > 65535u) return cudaErrorInvalidValue;
  k_qsa_decode_gqa_part_hd256<<<dim3(nkv, split_s, gz), dim3(256u), 0, stream>>>(
      q_rot, k_cache_bf16, v_cache_bf16, pos_buf, sel_cells, sel_len_buf, part_out, part_m, part_l,
      nq, nkv, budget, split_s);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_qsa_decode_reduce_v2<<<dim3(nq), dim3(128u), 0, stream>>>(part_out, part_m, part_l, gate,
                                                              o_flat, nq, split_s);
  return cudaGetLastError();
}

cudaError_t launch_qsa_verify_gqa_sdpa_m_hd256(
    const float* q_rot_m, const float* gate_m, const uint16_t* k_cache_bf16,
    const uint16_t* v_cache_bf16, const int32_t* ctl, uint32_t kv_base_arg,
    const int32_t* sel_cells_m, const int32_t* sel_len_m, float* o_flat_m, uint32_t M, uint32_t nq,
    uint32_t nkv, uint32_t kpool, uint32_t budget, cudaStream_t stream) {
  if (M == 0u || M > 65535u || nq == 0u || nkv == 0u || (nq % nkv) != 0u || !aligned16(q_rot_m) ||
      !aligned16(k_cache_bf16) || !aligned16(v_cache_bf16)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t gy = (nq / nkv + 7u) / 8u;
  if (gy > 65535u) return cudaErrorInvalidValue;
  k_qsa_verify_gqa_sdpa_m_hd256<<<dim3(nkv, gy, M), dim3(256u), 0, stream>>>(
      q_rot_m, gate_m, k_cache_bf16, v_cache_bf16, ctl, kv_base_arg, sel_cells_m, sel_len_m,
      o_flat_m, M, nq, nkv, kpool, budget);
  return cudaGetLastError();
}

}  // namespace q4qsa2
