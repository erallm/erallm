// Multi-Row (M=1..6) Causal QSA Verify, Argmax+MaxSoftmax, and Native Qwen4 MTP Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_v2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace q4spec {
using namespace q4math;

static constexpr uint32_t MAX_M = 8u;

// =============================================================================
// 1. Multi-Row QSA RMSNorm + Partial RoPE + Static KV Cache & Indexer Pool Write
//    Supports BOTH main verify (kv_pos = ctl[0] + t, rope_pos = ctl[0] + t)
//    AND MTP (explicit kv_base + t, rope_base + t when ctl == nullptr).
//    Grid: (nq + nkv + idx_nh + 1, M), Block: 128
// =============================================================================
__global__ __launch_bounds__(128, 4) void k_qsa_verify_rope_kv_write_m(
    const float* __restrict__ q_proj_m,  // [M, nq * 2 * hd]
    const float* __restrict__ k_proj_m,  // [M, nkv * hd]
    const float* __restrict__ v_proj_m,  // [M, nkv * hd]
    const float* __restrict__ idx_qk_m,  // [M, (idx_nh + 1) * idx_hd]
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ idx_q_norm_w, const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ ctl,  // nullptr => use explicit kv_base / rope_base
    uint32_t kv_base_arg, uint32_t rope_base_arg,
    float* __restrict__ q_rot_m,  // [M, nq * hd]
    float* __restrict__ gate_m,   // [M, nq * hd]
    uint16_t* __restrict__ k_cache_bf16, uint16_t* __restrict__ v_cache_bf16,
    float* __restrict__ idx_q_rot_m,  // [M, idx_nh * idx_hd]
    float* __restrict__ idx_k_raw_cache, uint32_t M, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t max_seq, float eps) {
  const uint32_t bid = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;

  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t rope_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : rope_base_arg;
  const uint32_t kv_pos = kv_base + t;
  const uint32_t rope_pos = rope_base + t;
  if (kv_pos >= max_seq || rope_pos >= max_seq) return;

  const uint32_t half = rot_dim >> 1u;
  const float* cos_p = cos_table + static_cast<size_t>(rope_pos) * half;
  const float* sin_p = sin_table + static_cast<size_t>(rope_pos) * half;

  if (bid < nq) {
    const float* q_src = q_proj_m + (static_cast<size_t>(t) * nq + bid) * (2u * hd);
    const float* g_src = q_src + hd;
    float* q_dst = q_rot_m + (static_cast<size_t>(t) * nq + bid) * hd;
    float* g_dst = gate_m + (static_cast<size_t>(t) * nq + bid) * hd;
    apply_norm_rope_head(q_src, q_norm_w, cos_p, sin_p, q_dst, nullptr, hd, rot_dim, eps);
    for (uint32_t i = tid; i < hd; i += blockDim.x) g_dst[i] = g_src[i];
  } else if (bid < nq + nkv) {
    const uint32_t kh = bid - nq;
    uint16_t* kc = k_cache_bf16 + (static_cast<size_t>(kv_pos) * nkv + kh) * hd;
    uint16_t* vc = v_cache_bf16 + (static_cast<size_t>(kv_pos) * nkv + kh) * hd;
    const float* ks = k_proj_m + (static_cast<size_t>(t) * nkv + kh) * hd;
    const float* vs = v_proj_m + (static_cast<size_t>(t) * nkv + kh) * hd;
    apply_norm_rope_head(ks, k_norm_w, cos_p, sin_p, nullptr, kc, hd, rot_dim, eps);
    for (uint32_t i = tid; i < hd; i += blockDim.x) vc[i] = f32_to_bf16_rn(vs[i]);
  } else if (idx_qk_m != nullptr && bid < nq + nkv + idx_nh) {
    const uint32_t ih = bid - nq - nkv;
    const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
    const float* src = idx_qk_m + (static_cast<size_t>(t) * (idx_nh + 1u) + ih) * idx_hd;
    float* dst = idx_q_rot_m + (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
    apply_norm_rope_head(src, idx_q_norm_w, cos_p, sin_p, dst, nullptr, idx_hd, idx_rot, eps);
  } else if (idx_qk_m != nullptr && bid == nq + nkv + idx_nh) {
    const float* src = idx_qk_m + (static_cast<size_t>(t) * (idx_nh + 1u) + idx_nh) * idx_hd;
    float* dst = idx_k_raw_cache + static_cast<size_t>(kv_pos) * idx_hd;
    for (uint32_t i = tid; i < idx_hd; i += blockDim.x) dst[i] = src[i];
  }
}

// Recompute any indexer pools completed by `kv_base .. kv_base + M - 1` (handles arbitrary kpool straddles!).
// Grid: (M), Block: 128
__global__ __launch_bounds__(128, 4) void k_qsa_verify_pool_update_m(
    const float* __restrict__ idx_k_raw_cache, const float* __restrict__ idx_k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const int32_t* __restrict__ ctl, uint32_t kv_base_arg, uint32_t rope_base_arg,
    float* __restrict__ idx_k_pool_cache, uint32_t M, uint32_t idx_hd, uint32_t rot_dim,
    uint32_t kpool, uint32_t max_seq, float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;

  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t rope_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : rope_base_arg;
  const uint32_t kv_pos = kv_base + t;
  if (kv_pos >= max_seq || ((kv_pos + 1u) % kpool) != 0u) return;

  const uint32_t p_idx = kv_pos / kpool;
  const uint32_t first_kv = p_idx * kpool;
  const uint32_t first_rope = (rope_base + t >= (kpool - 1u)) ? (rope_base + t - (kpool - 1u)) : 0u;
  if (first_rope >= max_seq) return;

  __shared__ float s_mean[256];
  for (uint32_t i = tid; i < idx_hd; i += blockDim.x) {
    float s = 0.0f;
    for (uint32_t m = 0u; m < kpool; ++m) {
      s += idx_k_raw_cache[static_cast<size_t>(first_kv + m) * idx_hd + i];
    }
    s_mean[i] = s / static_cast<float>(kpool);
  }
  __syncthreads();
  const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
  const uint32_t half = rot_dim >> 1u;
  apply_norm_rope_head(s_mean, idx_k_norm_w, cos_table + static_cast<size_t>(first_rope) * half,
                       sin_table + static_cast<size_t>(first_rope) * half,
                       idx_k_pool_cache + static_cast<size_t>(p_idx) * idx_hd, nullptr, idx_hd,
                       idx_rot, eps);
}

// Sparse pool scoring for M rows when `kv_pos + 1 > budget` (Grid: (ceil(max_pools/8), M), Block: 256)
__global__ __launch_bounds__(256, 4) void k_qsa_verify_idx_score_m(
    const float* __restrict__ idx_q_rot_m, const float* __restrict__ idx_k_pool,
    const int32_t* __restrict__ ctl, uint32_t kv_base_arg,
    float* __restrict__ pool_scores_m,  // [M, max_pools]
    uint32_t M, uint32_t max_pools, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
    uint32_t budget) {
  const uint32_t t = blockIdx.y;
  if (t >= M) return;
  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t seq_len = kv_base + t + 1u;
  if (seq_len <= budget) return;

  const uint32_t n_pool = seq_len / kpool;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t p = blockIdx.x * 8u + warp_id;
  if (p >= n_pool) return;

  const float* kp = idx_k_pool + static_cast<size_t>(p) * idx_hd;
  const float* q_base = idx_q_rot_m + static_cast<size_t>(t) * idx_nh * idx_hd;
  const float inv_sqrt = rsqrtf(static_cast<float>(idx_hd));
  float total = 0.0f;
  for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
    const float* qp = q_base + static_cast<size_t>(ih) * idx_hd;
    float dot = 0.0f;
    for (uint32_t i = lane; i < idx_hd; i += 32u) dot = fmaf(qp[i], kp[i], dot);
    dot = warp_sum(dot);
    if (dot > 0.0f) total += dot * inv_sqrt;
  }
  if (lane == 0u) pool_scores_m[static_cast<size_t>(t) * max_pools + p] = total;
}

// Exact 4-pass 8-bit Radix Top-M Pool Selector for M rows (Grid: (M), Block: 256)
__global__ __launch_bounds__(256, 1) void k_qsa_verify_select_cells_m(
    const float* __restrict__ pool_scores_m, const int32_t* __restrict__ ctl, uint32_t kv_base_arg,
    int32_t* __restrict__ sel_cells_m,  // [M, budget + kpool]
    int32_t* __restrict__ sel_len_m,    // [M]
    uint32_t M, uint32_t max_pools, uint32_t kpool, uint32_t budget) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (t >= M) return;
  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t seq_len = kv_base + t + 1u;
  if (seq_len <= budget) {
    if (tid == 0u) sel_len_m[t] = static_cast<int32_t>(seq_len);
    return;
  }

  const uint32_t n_pool = seq_len / kpool;
  const uint32_t top_m = budget / kpool;
  const uint32_t tail_start = n_pool * kpool;
  const uint32_t tail_cnt = seq_len - tail_start;
  const uint32_t np = (n_pool < 4096u) ? n_pool : 4096u;
  const uint32_t pick = (top_m < np) ? top_m : np;
  const float* scores = pool_scores_m + static_cast<size_t>(t) * max_pools;
  int32_t* sel_cells = sel_cells_m + static_cast<size_t>(t) * (budget + kpool);

  __shared__ uint32_t s_keys[4096];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_tot[8];
  __shared__ uint32_t s_prefix, s_mask, s_rem, s_out_cnt;

  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  for (uint32_t i = tid; i < np; i += 256u) s_keys[i] = float_to_ordered_u32(scores[i]);
  if (tid == 0u) {
    s_prefix = 0u;
    s_mask = 0u;
    s_rem = pick;
    s_out_cnt = 0u;
  }
  __syncthreads();

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_pref = s_prefix, cur_mask = s_mask, cur_rem = s_rem;
    for (uint32_t i = tid; i < np; i += 256u) {
      const uint32_t k = s_keys[i];
      if ((k & cur_mask) == cur_pref) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t c = s_hist[255u - tid];
    uint32_t inclusive = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inclusive, off);
      if (lane >= static_cast<uint32_t>(off)) inclusive += prev;
    }
    if (lane == 31u) s_warp_tot[warp_id] = inclusive;
    __syncthreads();
    if (tid == 0u) {
      uint32_t run = 0u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t v = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += v;
      }
    }
    __syncthreads();
    const uint32_t ge_cnt = inclusive + s_warp_tot[warp_id];
    const uint32_t gt_cnt = ge_cnt - c;
    if (gt_cnt < cur_rem && ge_cnt >= cur_rem) {
      s_prefix = cur_pref | ((255u - tid) << shift);
      s_mask = cur_mask | (0xFFu << shift);
      s_rem = cur_rem - gt_cnt;
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  for (uint32_t i = tid; i < np; i += 256u) {
    if (s_keys[i] > thresh) {
      const uint32_t slot = atomicAdd(&s_out_cnt, 1u);
      if (slot < pick) {
        for (uint32_t m = 0u; m < kpool; ++m)
          sel_cells[slot * kpool + m] = static_cast<int32_t>(i * kpool + m);
      }
    }
  }
  __syncthreads();
  for (uint32_t base = 0u; base < np; base += 256u) {
    const uint32_t cur_cnt = s_out_cnt;
    if (cur_cnt >= pick) break;
    const uint32_t idx = base + tid;
    const bool eq = (idx < np) && (s_keys[idx] == thresh);
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, eq);
    const uint32_t wrank = __popc(wmask & ((1u << lane) - 1u));
    if (lane == 0u) s_warp_tot[warp_id] = __popc(wmask);
    __syncthreads();
    if (tid == 0u) {
      uint32_t run = 0u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t v = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += v;
      }
      const uint32_t nxt = cur_cnt + run;
      s_out_cnt = (nxt < pick) ? nxt : pick;
    }
    __syncthreads();
    if (eq) {
      const uint32_t slot = cur_cnt + s_warp_tot[warp_id] + wrank;
      if (slot < pick) {
        for (uint32_t m = 0u; m < kpool; ++m)
          sel_cells[slot * kpool + m] = static_cast<int32_t>(idx * kpool + m);
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
    for (uint32_t m = 0u; m < tail_cnt; ++m)
      sel_cells[pick * kpool + m] = static_cast<int32_t>(tail_start + m);
    sel_len_m[t] = static_cast<int32_t>(pick * kpool + tail_cnt);
  }
}

// Multi-Row Causal QSA FlashDecoding SDPA (exact MAJOR-1 `bf16_round(bf16_round(o/l)*sigmoid(gate))`)
// Grid: (nq, M), Block: 128 threads (4 warps split selected/causal KV range, zero stack frame!)
__global__ __launch_bounds__(128, 4) void k_qsa_verify_sdpa_m(
    const float* __restrict__ q_rot_m,     // [M, nq, hd]
    const float* __restrict__ gate_m,      // [M, nq, hd]
    const uint16_t* __restrict__ k_cache,  // [max_seq, nkv, hd] BF16
    const uint16_t* __restrict__ v_cache,  // [max_seq, nkv, hd] BF16
    const int32_t* __restrict__ ctl, uint32_t kv_base_arg, const int32_t* __restrict__ sel_cells_m,
    const int32_t* __restrict__ sel_len_m,
    float* __restrict__ o_flat_m,  // [M, nq, hd]
    uint32_t M, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t kpool, uint32_t budget) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (qh >= nq || t >= M) return;

  const uint32_t kv_base = (ctl != nullptr) ? static_cast<uint32_t>(ctl[0]) : kv_base_arg;
  const uint32_t seq_len = kv_base + t + 1u;
  const bool sparse = (sel_cells_m != nullptr) && (seq_len > budget);
  const uint32_t n_cells = sparse ? static_cast<uint32_t>(sel_len_m[t]) : seq_len;
  const int32_t* cells =
      sparse ? (sel_cells_m + static_cast<size_t>(t) * (budget + kpool)) : nullptr;

  const uint32_t kh = qh / (nq / nkv);
  const float scale = rsqrtf(static_cast<float>(hd));
  const float* qp = q_rot_m + (static_cast<size_t>(t) * nq + qh) * hd;

  // 4 warps partition `n_cells`; each lane owns `hd / 32` elements (8 for hd=256)
  float q_reg[8];
  float o_reg[8];
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t di = k * 32u + lane;
    q_reg[k] = (di < hd) ? (qp[di] * scale) : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_w = -1e30f;
  float l_w = 0.0f;
  for (uint32_t ci = warp_id; ci < n_cells; ci += 4u) {
    const uint32_t kpos = sparse ? static_cast<uint32_t>(cells[ci]) : ci;
    const size_t kv_off = (static_cast<size_t>(kpos) * nkv + kh) * hd;
    const uint16_t* kc = k_cache + kv_off;
    const uint16_t* vc = v_cache + kv_off;

    float qk = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t di = k * 32u + lane;
      if (di < hd) qk = fmaf(q_reg[k], bf16_to_f32(__ldg(kc + di)), qk);
    }
    qk = warp_sum(qk);
    const float m_new = fmaxf(m_w, qk);
    const float alpha = expf(m_w - m_new);
    const float p = expf(qk - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t di = k * 32u + lane;
      if (di < hd) o_reg[k] = fmaf(p, bf16_to_f32(__ldg(vc + di)), o_reg[k] * alpha);
    }
  }

  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][256];
  if (lane == 0u) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t di = k * 32u + lane;
    if (di < hd) s_o[warp_id][di] = o_reg[k];
  }
  __syncthreads();

  const float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
  const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;
  const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;
  const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;
  const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;
  const float l_tot = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

  const float* gp = gate_m + (static_cast<size_t>(t) * nq + qh) * hd;
  float* op = o_flat_m + (static_cast<size_t>(t) * nq + qh) * hd;
  for (uint32_t i = tid; i < hd; i += 128u) {
    const float ov = (s_o[0][i] * w0 + s_o[1][i] * w1 + s_o[2][i] * w2 + s_o[3][i] * w3) * inv_l;
    const float ob = bf16_round_f32(ov);
    op[i] = bf16_round_f32(ob * sigmoid_f32(gp[i]));
  }
}

// =============================================================================
// Launch Wrappers
// =============================================================================
// Launch Wrappers
// =============================================================================
cudaError_t launch_qsa_verify_m(const float* q_proj_m, const float* k_proj_m, const float* v_proj_m,
                                const float* idx_qk_m, const float* q_norm_w, const float* k_norm_w,
                                const float* idx_q_norm_w, const float* idx_k_norm_w,
                                const float* cos_table, const float* sin_table, const int32_t* ctl,
                                uint32_t kv_base_arg, uint32_t rope_base_arg, float* q_rot_m,
                                float* gate_m, uint16_t* k_cache_bf16, uint16_t* v_cache_bf16,
                                float* idx_q_rot_m, float* idx_k_raw_cache, float* idx_k_pool_cache,
                                float* pool_scores_m, int32_t* sel_cells_m, int32_t* sel_len_m,
                                float* o_flat_m, uint32_t M, uint32_t nq, uint32_t nkv, uint32_t hd,
                                uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
                                uint32_t budget, uint32_t max_seq, uint32_t max_pools, float eps,
                                bool qsa_v2, cudaStream_t stream) {
  if (M == 0u || M > MAX_M || nq == 0u || nkv == 0u || (nq % nkv) != 0u || hd == 0u || hd > 256u ||
      idx_hd == 0u || idx_hd > 256u || kpool == 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t rope_blks = nq + nkv + ((idx_qk_m != nullptr) ? (idx_nh + 1u) : 0u);
  k_qsa_verify_rope_kv_write_m<<<dim3(rope_blks, M, 1u), dim3(128u), 0, stream>>>(
      q_proj_m, k_proj_m, v_proj_m, idx_qk_m, q_norm_w, k_norm_w, idx_q_norm_w, cos_table,
      sin_table, ctl, kv_base_arg, rope_base_arg, q_rot_m, gate_m, k_cache_bf16, v_cache_bf16,
      idx_q_rot_m, idx_k_raw_cache, M, nq, nkv, hd, rot_dim, idx_nh, idx_hd, max_seq, eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  if (idx_qk_m != nullptr) {
    k_qsa_verify_pool_update_m<<<dim3(M), dim3(128u), 0, stream>>>(
        idx_k_raw_cache, idx_k_norm_w, cos_table, sin_table, ctl, kv_base_arg, rope_base_arg,
        idx_k_pool_cache, M, idx_hd, rot_dim, kpool, max_seq, eps);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    k_qsa_verify_idx_score_m<<<dim3((max_pools + 7u) / 8u, M, 1u), dim3(256u), 0, stream>>>(
        idx_q_rot_m, idx_k_pool_cache, ctl, kv_base_arg, pool_scores_m, M, max_pools, idx_nh,
        idx_hd, kpool, budget);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (qsa_v2 || q4qsa2::needs_unbounded_select(max_pools)) {
      err = q4qsa2::launch_qsa_verify_select_cells_m_unbounded(pool_scores_m, ctl, kv_base_arg,
                                                               sel_cells_m, sel_len_m, M, max_pools,
                                                               kpool, budget, stream);
    } else {
      k_qsa_verify_select_cells_m<<<dim3(M), dim3(256u), 0, stream>>>(
          pool_scores_m, ctl, kv_base_arg, sel_cells_m, sel_len_m, M, max_pools, kpool, budget);
      err = cudaGetLastError();
    }
    if (err != cudaSuccess) return err;
  }

  if (qsa_v2 && hd == 256u && (reinterpret_cast<uintptr_t>(q_rot_m) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(k_cache_bf16) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(v_cache_bf16) & 15u) == 0u) {
    return q4qsa2::launch_qsa_verify_gqa_sdpa_m_hd256(q_rot_m, gate_m, k_cache_bf16, v_cache_bf16,
                                                      ctl, kv_base_arg, sel_cells_m, sel_len_m,
                                                      o_flat_m, M, nq, nkv, kpool, budget, stream);
  }
  k_qsa_verify_sdpa_m<<<dim3(nq, M, 1u), dim3(128u), 0, stream>>>(
      q_rot_m, gate_m, k_cache_bf16, v_cache_bf16, ctl, kv_base_arg, sel_cells_m, sel_len_m,
      o_flat_m, M, nq, nkv, hd, kpool, budget);
  return cudaGetLastError();
}

}  // namespace q4spec
