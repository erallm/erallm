// Stateful Single-Token QSA RoPE/KV Write, Radix Pool Select & FlashDecoding Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_v2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
// clang-format on

namespace q4dec {
using namespace q4math;

// =============================================================================
// QSA Single-Token RMSNorm + Partial RoPE + Static KV Cache & Indexer Pool Write
// =============================================================================
__global__ __launch_bounds__(128, 4) void k_qsa_rope_kv_write(
    const float* __restrict__ q_proj_out, const float* __restrict__ k_proj_out,
    const float* __restrict__ v_proj_out, const float* __restrict__ idx_qk_out,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ idx_q_norm_w, const float* __restrict__ idx_k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const int32_t* __restrict__ pos_buf, float* __restrict__ q_rot_out,
    float* __restrict__ gate_out, uint16_t* __restrict__ k_cache_bf16,
    uint16_t* __restrict__ v_cache_bf16, float* __restrict__ idx_q_rot_out,
    float* __restrict__ idx_k_raw_cache, float* __restrict__ idx_k_pool_cache, uint32_t nq,
    uint32_t nkv, uint32_t hd, uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
    uint32_t max_seq, float eps) {
  const uint32_t pos = static_cast<uint32_t>(pos_buf[0]);
  if (pos >= max_seq) return;
  const uint32_t half = rot_dim >> 1u;
  const float* cos_p = cos_table + static_cast<size_t>(pos) * half;
  const float* sin_p = sin_table + static_cast<size_t>(pos) * half;
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  if (bid < nq) {
    const float* q_src = q_proj_out + static_cast<size_t>(bid) * (2u * hd);
    const float* g_src = q_src + hd;
    apply_norm_rope_head(q_src, q_norm_w, cos_p, sin_p, q_rot_out + static_cast<size_t>(bid) * hd,
                         nullptr, hd, rot_dim, eps);
    for (uint32_t i = tid; i < hd; i += blockDim.x) {
      gate_out[static_cast<size_t>(bid) * hd + i] = g_src[i];
    }
  } else if (bid < nq + nkv) {
    const uint32_t kh = bid - nq;
    uint16_t* kc = k_cache_bf16 + (static_cast<size_t>(pos) * nkv + kh) * hd;
    uint16_t* vc = v_cache_bf16 + (static_cast<size_t>(pos) * nkv + kh) * hd;
    apply_norm_rope_head(k_proj_out + static_cast<size_t>(kh) * hd, k_norm_w, cos_p, sin_p, nullptr,
                         kc, hd, rot_dim, eps);
    const float* vs = v_proj_out + static_cast<size_t>(kh) * hd;
    for (uint32_t i = tid; i < hd; i += blockDim.x) {
      vc[i] = f32_to_bf16_rn(vs[i]);
    }
  } else if (idx_qk_out != nullptr && bid < nq + nkv + idx_nh) {
    const uint32_t ih = bid - nq - nkv;
    const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
    apply_norm_rope_head(idx_qk_out + static_cast<size_t>(ih) * idx_hd, idx_q_norm_w, cos_p, sin_p,
                         idx_q_rot_out + static_cast<size_t>(ih) * idx_hd, nullptr, idx_hd, idx_rot,
                         eps);
  } else if (idx_qk_out != nullptr && bid == nq + nkv + idx_nh) {
    const float* k_raw_src = idx_qk_out + static_cast<size_t>(idx_nh) * idx_hd;
    float* raw_dst = idx_k_raw_cache + static_cast<size_t>(pos) * idx_hd;
    for (uint32_t i = tid; i < idx_hd; i += blockDim.x) {
      raw_dst[i] = k_raw_src[i];
    }
    __syncthreads();
    if (((pos + 1u) % kpool) == 0u) {
      const uint32_t p_idx = pos / kpool;
      const uint32_t first_pos = p_idx * kpool;
      __shared__ float s_mean[256];
      for (uint32_t i = tid; i < idx_hd; i += blockDim.x) {
        float s = 0.0f;
        for (uint32_t m = 0u; m < kpool; ++m) {
          s += idx_k_raw_cache[static_cast<size_t>(first_pos + m) * idx_hd + i];
        }
        s_mean[i] = s / static_cast<float>(kpool);
      }
      __syncthreads();
      const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
      const float* cos_fp = cos_table + static_cast<size_t>(first_pos) * half;
      const float* sin_fp = sin_table + static_cast<size_t>(first_pos) * half;
      apply_norm_rope_head(s_mean, idx_k_norm_w, cos_fp, sin_fp,
                           idx_k_pool_cache + static_cast<size_t>(p_idx) * idx_hd, nullptr, idx_hd,
                           idx_rot, eps);
    }
  }
}

// =============================================================================
// 6. QSA Single-Token Decode Attention (FlashDecoding + O(N) 4-pass 8-bit Radix Top-M Selector)
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_qsa_indexer_score_pools(
    const float* __restrict__ idx_q_rot, const float* __restrict__ idx_k_pool,
    const int32_t* __restrict__ pos_buf, float* __restrict__ pool_scores, uint32_t idx_nh,
    uint32_t idx_hd, uint32_t kpool, uint32_t budget) {
  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  if (seq_len <= budget) return;
  const uint32_t n_pool = seq_len / kpool;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t p = blockIdx.x * 8u + warp_id;
  if (p >= n_pool) return;

  const float* kp = idx_k_pool + static_cast<size_t>(p) * idx_hd;
  const float inv_sqrt = rsqrtf(static_cast<float>(idx_hd));
  float total = 0.0f;
  for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
    const float* qp = idx_q_rot + static_cast<size_t>(ih) * idx_hd;
    float dot = 0.0f;
    for (uint32_t i = lane; i < idx_hd; i += 32u) {
      dot = fmaf(qp[i], kp[i], dot);
    }
    dot = warp_sum(dot);
    if (dot > 0.0f) total += dot * inv_sqrt;
  }
  if (lane == 0u) {
    pool_scores[p] = total;
  }
}

// Exact O(np) 4-pass 8-bit Radix-Select top-M pool selector (1 CTA, 256 threads, <= 18 syncs vs 4,608!).
// Supports up to 4096 pools (max_seq <= 16384 @ kpool=4); larger contexts route to the unbounded selector.
__global__ __launch_bounds__(256, 1) void k_qsa_select_cells(const float* __restrict__ pool_scores,
                                                             const int32_t* __restrict__ pos_buf,
                                                             int32_t* __restrict__ sel_cells,
                                                             int32_t* __restrict__ sel_len_buf,
                                                             uint32_t kpool, uint32_t budget) {
  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  const uint32_t tid = threadIdx.x;
  if (seq_len <= budget) {
    if (tid == 0u) sel_len_buf[0] = static_cast<int32_t>(seq_len);
    return;
  }
  const uint32_t n_pool = seq_len / kpool;
  const uint32_t top_m = budget / kpool;
  const uint32_t tail_start = n_pool * kpool;
  const uint32_t tail_cnt = seq_len - tail_start;
  const uint32_t np = (n_pool < 4096u) ? n_pool : 4096u;
  const uint32_t pick = (top_m < np) ? top_m : np;

  __shared__ uint32_t s_keys[4096];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_tot[8];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_out_cnt;

  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  for (uint32_t i = tid; i < np; i += 256u) {
    s_keys[i] = float_to_ordered_u32(pool_scores[i]);
  }
  if (tid == 0u) {
    s_prefix = 0u;
    s_mask = 0u;
    s_rem = pick;
    s_out_cnt = 0u;
  }
  __syncthreads();

// 4 radix passes (MSByte -> LSByte) locate exact `pick`-th largest ordered key in `s_prefix`
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    s_hist[tid] = 0u;
    __syncthreads();

    const uint32_t cur_pref = s_prefix;
    const uint32_t cur_mask = s_mask;
    const uint32_t cur_rem = s_rem;
    for (uint32_t i = tid; i < np; i += 256u) {
      const uint32_t k = s_keys[i];
      if ((k & cur_mask) == cur_pref) {
        atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    // Parallel 8-warp suffix sum across 256 buckets: reverse index `r = 255 - tid`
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
        const uint32_t t = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += t;
      }
    }
    __syncthreads();
    const uint32_t ge_cnt = inclusive + s_warp_tot[warp_id];  // count of buckets >= (255 - tid)
    const uint32_t gt_cnt = ge_cnt - c;                       // count of buckets >  (255 - tid)
    if (gt_cnt < cur_rem && ge_cnt >= cur_rem) {
      const uint32_t b = 255u - tid;
      s_prefix = cur_pref | (b << shift);
      s_mask = cur_mask | (0xFFu << shift);
      s_rem = cur_rem - gt_cnt;
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  // Phase 1: emit all pools strictly greater than threshold (guaranteed < pick)
  for (uint32_t i = tid; i < np; i += 256u) {
    if (s_keys[i] > thresh) {
      const uint32_t slot = atomicAdd(&s_out_cnt, 1u);
      if (slot < pick) {
        for (uint32_t m = 0u; m < kpool; ++m) {
          sel_cells[slot * kpool + m] = static_cast<int32_t>(i * kpool + m);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2: deterministic ascending-index emission of pools == thresh (matches torch.topk tie-breaking!)
  for (uint32_t base = 0u; base < np; base += 256u) {
    const uint32_t cur_cnt = s_out_cnt;
    if (cur_cnt >= pick) break;
    const uint32_t idx = base + tid;
    const bool eq = (idx < np) && (s_keys[idx] == thresh);
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, eq);
    const uint32_t wcnt = __popc(wmask);
    const uint32_t wrank = __popc(wmask & ((1u << lane) - 1u));
    if (lane == 0u) s_warp_tot[warp_id] = wcnt;
    __syncthreads();
    if (tid == 0u) {
      uint32_t run = 0u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t t = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += t;
      }
      const uint32_t next_cnt = cur_cnt + run;
      s_out_cnt = (next_cnt < pick) ? next_cnt : pick;
    }
    __syncthreads();
    if (eq) {
      const uint32_t slot = cur_cnt + s_warp_tot[warp_id] + wrank;
      if (slot < pick) {
        for (uint32_t m = 0u; m < kpool; ++m) {
          sel_cells[slot * kpool + m] = static_cast<int32_t>(idx * kpool + m);
        }
      }
    }
    __syncthreads();
  }

  if (tid == 0u) {
    for (uint32_t m = 0u; m < tail_cnt; ++m) {
      sel_cells[pick * kpool + m] = static_cast<int32_t>(tail_start + m);
    }
    sel_len_buf[0] = static_cast<int32_t>(pick * kpool + tail_cnt);
  }
}

// FlashDecoding Split-Seq Pass 1: Grid (nq, split_s), Block 128
// Warp-per-split vectorized LDG.E.128 FlashDecoding Pass 1 for hd == 256 (ZERO __syncthreads() in KV loop!).
// Grid: ((nq * split_s + 3) / 4), Block: 128 (4 independent warps, 1 warp owns 1 (head, split)).
__global__ __launch_bounds__(128, 4) void k_qsa_flash_decode_part_hd256(
    const float* __restrict__ q_rot, const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16, const int32_t* __restrict__ pos_buf,
    const int32_t* __restrict__ sel_cells, const int32_t* __restrict__ sel_len_buf,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t nq, uint32_t nkv, uint32_t budget, uint32_t split_s) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t pair = blockIdx.x * 4u + warp_id;
  if (pair >= nq * split_s) return;
  const uint32_t h = pair / split_s;
  const uint32_t sp = pair - h * split_s;

  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  const bool use_sel = (sel_cells != nullptr && sel_len_buf != nullptr && seq_len > budget);
  const uint32_t total_n = use_sel ? static_cast<uint32_t>(sel_len_buf[0]) : seq_len;
  const uint32_t t0 = q4qsa2::qsa_split_bound(total_n, sp, split_s);
  const uint32_t t1 = q4qsa2::qsa_split_bound(total_n, sp + 1u, split_s);

  const uint32_t gqa = nq / nkv;
  const uint32_t kh = h / gqa;
  constexpr float scale = 0.0625f;  // 1 / sqrt(256)

  const float* qp = q_rot + static_cast<size_t>(h) * 256u + lane * 8u;
  const float4 q03 = *reinterpret_cast<const float4*>(qp);
  const float4 q47 = *reinterpret_cast<const float4*>(qp + 4u);
  const float q0 = q03.x * scale, q1 = q03.y * scale, q2 = q03.z * scale, q3 = q03.w * scale;
  const float q4 = q47.x * scale, q5 = q47.y * scale, q6 = q47.z * scale, q7 = q47.w * scale;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float m_run = -1e38f;
  float l_run = 0.0f;

  for (uint32_t ti = t0; ti < t1; ++ti) {
    const uint32_t cell = use_sel ? static_cast<uint32_t>(sel_cells[ti]) : ti;
    const size_t kv_off = (static_cast<size_t>(cell) * nkv + kh) * 256u + lane * 8u;
    const uint4 k4 = __ldg(reinterpret_cast<const uint4*>(k_cache_bf16 + kv_off));
    float dot = 0.0f;
    dot = fmaf(q0, bf16_to_f32(k4.x & 0xFFFFu), dot);
    dot = fmaf(q1, bf16_to_f32(k4.x >> 16u), dot);
    dot = fmaf(q2, bf16_to_f32(k4.y & 0xFFFFu), dot);
    dot = fmaf(q3, bf16_to_f32(k4.y >> 16u), dot);
    dot = fmaf(q4, bf16_to_f32(k4.z & 0xFFFFu), dot);
    dot = fmaf(q5, bf16_to_f32(k4.z >> 16u), dot);
    dot = fmaf(q6, bf16_to_f32(k4.w & 0xFFFFu), dot);
    dot = fmaf(q7, bf16_to_f32(k4.w >> 16u), dot);
    const float score = warp_sum(dot);

    const float m_new = fmaxf(m_run, score);
    const float alpha = (m_run > -1e37f) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l_run = l_run * alpha + p;
    m_run = m_new;

    const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_cache_bf16 + kv_off));
    a0 = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), a0 * alpha);
    a1 = fmaf(p, bf16_to_f32(v4.x >> 16u), a1 * alpha);
    a2 = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), a2 * alpha);
    a3 = fmaf(p, bf16_to_f32(v4.y >> 16u), a3 * alpha);
    a4 = fmaf(p, bf16_to_f32(v4.z & 0xFFFFu), a4 * alpha);
    a5 = fmaf(p, bf16_to_f32(v4.z >> 16u), a5 * alpha);
    a6 = fmaf(p, bf16_to_f32(v4.w & 0xFFFFu), a6 * alpha);
    a7 = fmaf(p, bf16_to_f32(v4.w >> 16u), a7 * alpha);
  }

  float* ob = part_out + (static_cast<size_t>(h) * split_s + sp) * 256u + lane * 8u;
  *reinterpret_cast<float4*>(ob) = make_float4(a0, a1, a2, a3);
  *reinterpret_cast<float4*>(ob + 4u) = make_float4(a4, a5, a6, a7);
  if (lane == 0u) {
    part_m[h * split_s + sp] = m_run;
    part_l[h * split_s + sp] = l_run;
  }
}

__global__ __launch_bounds__(128, 4) void k_qsa_flash_decode_part(
    const float* __restrict__ q_rot, const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16, const int32_t* __restrict__ pos_buf,
    const int32_t* __restrict__ sel_cells, const int32_t* __restrict__ sel_len_buf,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t budget, uint32_t split_s) {
  const uint32_t h = blockIdx.x;
  const uint32_t sp = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (h >= nq || sp >= split_s) return;

  const uint32_t seq_len = static_cast<uint32_t>(pos_buf[0]) + 1u;
  const bool use_sel = (sel_cells != nullptr && sel_len_buf != nullptr && seq_len > budget);
  const uint32_t total_n = use_sel ? static_cast<uint32_t>(sel_len_buf[0]) : seq_len;
  const uint32_t t0 = q4qsa2::qsa_split_bound(total_n, sp, split_s);
  const uint32_t t1 = q4qsa2::qsa_split_bound(total_n, sp + 1u, split_s);

  const uint32_t gqa = nq / nkv;
  const uint32_t kh = h / gqa;
  const float scale = rsqrtf(static_cast<float>(hd));

  __shared__ float s_q[256];
  __shared__ float s_wsum[4];
  for (uint32_t i = tid; i < hd; i += blockDim.x) {
    s_q[i] = q_rot[static_cast<size_t>(h) * hd + i] * scale;
  }
  __syncthreads();

  float acc0 = 0.0f, acc1 = 0.0f;
  float m_run = -1e38f;
  float l_run = 0.0f;

  for (uint32_t ti = t0; ti < t1; ++ti) {
    const uint32_t cell = use_sel ? static_cast<uint32_t>(sel_cells[ti]) : ti;
    const size_t kv_off = (static_cast<size_t>(cell) * nkv + kh) * hd;
    const uint16_t* kp = k_cache_bf16 + kv_off;
    const uint16_t* vp = v_cache_bf16 + kv_off;

    float dot = 0.0f;
    if (tid < hd) dot = fmaf(s_q[tid], bf16_to_f32(kp[tid]), dot);
    if (tid + 128u < hd) dot = fmaf(s_q[tid + 128u], bf16_to_f32(kp[tid + 128u]), dot);
    dot = warp_sum(dot);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = dot;
    __syncthreads();
    const float score = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
    __syncthreads();

    const float m_new = fmaxf(m_run, score);
    const float alpha = (m_run > -1e37f) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l_run = l_run * alpha + p;
    if (tid < hd) acc0 = fmaf(p, bf16_to_f32(vp[tid]), acc0 * alpha);
    if (tid + 128u < hd) acc1 = fmaf(p, bf16_to_f32(vp[tid + 128u]), acc1 * alpha);
    m_run = m_new;
  }

  const size_t ob = (static_cast<size_t>(h) * split_s + sp) * hd;
  if (tid < hd) part_out[ob + tid] = acc0;
  if (tid + 128u < hd) part_out[ob + tid + 128u] = acc1;
  if (tid == 0u) {
    part_m[h * split_s + sp] = m_run;
    part_l[h * split_s + sp] = l_run;
  }
}

// FlashDecoding Pass 2: combine split_s partitions + apply sigmoid(gate) -> o_flat [nq * hd] (BF16 rounded)
__global__ __launch_bounds__(128, 4) void k_qsa_flash_decode_reduce(
    const float* __restrict__ part_out, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ gate, float* __restrict__ o_flat,
    uint32_t nq, uint32_t hd, uint32_t split_s) {
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (h >= nq) return;

  float m_max = -1e38f;
  for (uint32_t sp = 0u; sp < split_s; ++sp) {
    m_max = fmaxf(m_max, part_m[h * split_s + sp]);
  }
  float l_tot = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;
  for (uint32_t sp = 0u; sp < split_s; ++sp) {
    const float ls = part_l[h * split_s + sp];
    if (ls <= 0.0f) continue;
    const float w = expf(part_m[h * split_s + sp] - m_max);
    l_tot += ls * w;
    const size_t ob = (static_cast<size_t>(h) * split_s + sp) * hd;
    if (tid < hd) o0 = fmaf(part_out[ob + tid], w, o0);
    if (tid + 128u < hd) o1 = fmaf(part_out[ob + tid + 128u], w, o1);
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  const size_t base = static_cast<size_t>(h) * hd;
  if (tid < hd) o_flat[base + tid] = bf16_round_f32((o0 * inv_l) * sigmoid_f32(gate[base + tid]));
  if (tid + 128u < hd)
    o_flat[base + tid + 128u] = bf16_round_f32((o1 * inv_l) * sigmoid_f32(gate[base + tid + 128u]));
}

// =============================================================================
// Pure-CUDA C++17 Launch Wrapper
// =============================================================================
cudaError_t launch_qsa_decode_step(
    const float* q_proj_out, const float* k_proj_out, const float* v_proj_out,
    const float* idx_qk_out, const float* q_norm_w, const float* k_norm_w,
    const float* idx_q_norm_w, const float* idx_k_norm_w, const float* cos_table,
    const float* sin_table, const int32_t* pos_buf, float* q_rot_out, float* gate_out,
    uint16_t* k_cache_bf16, uint16_t* v_cache_bf16, float* idx_q_rot_out, float* idx_k_raw_cache,
    float* idx_k_pool_cache, float* pool_scores, int32_t* sel_cells, int32_t* sel_len_buf,
    float* part_out, float* part_m, float* part_l, float* o_flat, uint32_t nq, uint32_t nkv,
    uint32_t hd, uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
    uint32_t budget, uint32_t max_seq, uint32_t max_pools, uint32_t split_s, float eps, bool qsa_v2,
    cudaStream_t stream) {
  const bool has_idx = (idx_qk_out != nullptr);
  if (hd == 0u || hd > 256u || rot_dim == 0u || (rot_dim & 1u) != 0u || rot_dim > hd || nq == 0u ||
      nkv == 0u || (nq % nkv) != 0u || split_s == 0u) {
    return cudaErrorInvalidValue;
  }
  if (has_idx && (idx_hd == 0u || idx_hd > 256u || kpool == 0u || max_pools == 0u)) {
    return cudaErrorInvalidValue;
  }

  const uint32_t grd_w = nq + nkv + (has_idx ? (idx_nh + 1u) : 0u);
  k_qsa_rope_kv_write<<<dim3(grd_w), dim3(128u), 0, stream>>>(
      q_proj_out, k_proj_out, v_proj_out, has_idx ? idx_qk_out : nullptr, q_norm_w, k_norm_w,
      has_idx ? idx_q_norm_w : nullptr, has_idx ? idx_k_norm_w : nullptr, cos_table, sin_table,
      pos_buf, q_rot_out, gate_out, k_cache_bf16, v_cache_bf16, has_idx ? idx_q_rot_out : nullptr,
      has_idx ? idx_k_raw_cache : nullptr, has_idx ? idx_k_pool_cache : nullptr, nq, nkv, hd,
      rot_dim, idx_nh, idx_hd, kpool, max_seq, eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  if (has_idx) {
    k_qsa_indexer_score_pools<<<dim3((max_pools + 7u) / 8u), dim3(256u), 0, stream>>>(
        idx_q_rot_out, idx_k_pool_cache, pos_buf, pool_scores, idx_nh, idx_hd, kpool, budget);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // > 4096 pools (or v2 ON): unbounded streaming radix selector, never truncating pools >= 4096.
    if (qsa_v2 || q4qsa2::needs_unbounded_select(max_pools)) {
      err = q4qsa2::launch_qsa_select_cells_unbounded(pool_scores, pos_buf, sel_cells, sel_len_buf,
                                                      kpool, budget, stream);
    } else {
      k_qsa_select_cells<<<dim3(1u), dim3(256u), 0, stream>>>(pool_scores, pos_buf, sel_cells,
                                                              sel_len_buf, kpool, budget);
      err = cudaGetLastError();
    }
    if (err != cudaSuccess) return err;
  }

  const bool hd256_aligned = hd == 256u && (reinterpret_cast<uintptr_t>(q_rot_out) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(k_cache_bf16) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(v_cache_bf16) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(part_out) & 15u) == 0u;
  if (qsa_v2 && hd256_aligned) {
    return q4qsa2::launch_qsa_decode_attn_v2(q_rot_out, gate_out, k_cache_bf16, v_cache_bf16,
                                             pos_buf, has_idx ? sel_cells : nullptr,
                                             has_idx ? sel_len_buf : nullptr, part_out, part_m,
                                             part_l, o_flat, nq, nkv, budget, split_s, stream);
  }
  if (hd256_aligned) {
    const uint32_t n_pairs = nq * split_s;
    k_qsa_flash_decode_part_hd256<<<dim3((n_pairs + 3u) / 4u), dim3(128u), 0, stream>>>(
        q_rot_out, k_cache_bf16, v_cache_bf16, pos_buf, has_idx ? sel_cells : nullptr,
        has_idx ? sel_len_buf : nullptr, part_out, part_m, part_l, nq, nkv, budget, split_s);
  } else {
    k_qsa_flash_decode_part<<<dim3(nq, split_s), dim3(128u), 0, stream>>>(
        q_rot_out, k_cache_bf16, v_cache_bf16, pos_buf, has_idx ? sel_cells : nullptr,
        has_idx ? sel_len_buf : nullptr, part_out, part_m, part_l, nq, nkv, hd, budget, split_s);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_qsa_flash_decode_reduce<<<dim3(nq), dim3(128u), 0, stream>>>(part_out, part_m, part_l, gate_out,
                                                                 o_flat, nq, hd, split_s);
  return cudaGetLastError();
}

}  // namespace q4dec
