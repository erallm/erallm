// Pure-CUDA QSA Prefill RoPE/KV Write, Radix Pool Selection, & Online-Softmax SDPA Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_v2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// clang-format on

namespace q4pre {
using namespace q4math;

// =============================================================================
// 5. QSA Prefill: RoPE + KV/Indexer Write, Radix Pool Selection, Online-Softmax SDPA
// =============================================================================
__global__ __launch_bounds__(128, 4) void k_qsa_prefill_rope_kv_write(
    const float* __restrict__ q_proj_out, const float* __restrict__ k_proj_out,
    const float* __restrict__ v_proj_out, const float* __restrict__ idx_qk_out,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    uint16_t* __restrict__ q_rot_bf16, uint16_t* __restrict__ k_cache_bf16,
    uint16_t* __restrict__ v_cache_bf16, float* __restrict__ idx_k_raw_cache, uint32_t T,
    uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rot_dim, uint32_t idx_nh,
    uint32_t idx_hd, float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t hb = blockIdx.y;
  if (t >= T) return;
  const uint32_t pos = pos0 + t;
  const uint32_t half = rot_dim >> 1u;
  const float* cos_p = cos_table + static_cast<size_t>(pos) * half;
  const float* sin_p = sin_table + static_cast<size_t>(pos) * half;
  const uint32_t tid = threadIdx.x;

  if (hb < nq) {
    const float* q_src = q_proj_out + (static_cast<size_t>(t) * nq + hb) * (2u * hd);
    uint16_t* q_dst = q_rot_bf16 + (static_cast<size_t>(t) * nq + hb) * hd;
    apply_norm_rope_head(q_src, q_norm_w, cos_p, sin_p, nullptr, q_dst, hd, rot_dim, eps);
  } else if (hb < nq + nkv) {
    const uint32_t kh = hb - nq;
    const float* k_src = k_proj_out + (static_cast<size_t>(t) * nkv + kh) * hd;
    const float* v_src = v_proj_out + (static_cast<size_t>(t) * nkv + kh) * hd;
    uint16_t* kc = k_cache_bf16 + (static_cast<size_t>(pos) * nkv + kh) * hd;
    uint16_t* vc = v_cache_bf16 + (static_cast<size_t>(pos) * nkv + kh) * hd;
    apply_norm_rope_head(k_src, k_norm_w, cos_p, sin_p, nullptr, kc, hd, rot_dim, eps);
    for (uint32_t i = tid; i < hd; i += blockDim.x) {
      vc[i] = f32_to_bf16_rn(v_src[i]);
    }
  } else if (hb == nq + nkv && idx_qk_out != nullptr) {
    const float* k_raw_src = idx_qk_out + static_cast<size_t>(t) * (idx_nh + 1u) * idx_hd +
                             static_cast<size_t>(idx_nh) * idx_hd;
    float* raw_dst = idx_k_raw_cache + static_cast<size_t>(pos) * idx_hd;
    for (uint32_t i = tid; i < idx_hd; i += blockDim.x) {
      raw_dst[i] = k_raw_src[i];
    }
  }
}

__global__ __launch_bounds__(128, 4) void k_qsa_prefill_pool_update(
    const float* __restrict__ idx_k_raw_cache, const float* __restrict__ idx_k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    float* __restrict__ idx_k_pool_cache, uint32_t first_p, uint32_t p_cnt, uint32_t idx_hd,
    uint32_t rot_dim, uint32_t kpool, float eps) {
  const uint32_t rel = blockIdx.x;
  if (rel >= p_cnt) return;
  const uint32_t p_idx = first_p + rel;
  const uint32_t first_pos = p_idx * kpool;
  const uint32_t tid = threadIdx.x;
  __shared__ float s_mean[256];

  for (uint32_t i = tid; i < idx_hd; i += blockDim.x) {
    float s = 0.0f;
    for (uint32_t m = 0u; m < kpool; ++m) {
      s += idx_k_raw_cache[static_cast<size_t>(first_pos + m) * idx_hd + i];
    }
    s_mean[i] = s / static_cast<float>(kpool);
  }
  __syncthreads();

  const uint32_t half = rot_dim >> 1u;
  const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
  const float* cos_fp = cos_table + static_cast<size_t>(first_pos) * half;
  const float* sin_fp = sin_table + static_cast<size_t>(first_pos) * half;
  apply_norm_rope_head(s_mean, idx_k_norm_w, cos_fp, sin_fp,
                       idx_k_pool_cache + static_cast<size_t>(p_idx) * idx_hd, nullptr, idx_hd,
                       idx_rot, eps);
}

__global__ __launch_bounds__(128, 4) void k_qsa_prefill_idx_q_rope(
    const float* __restrict__ idx_qk_out, const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    float* __restrict__ idx_q_rot_out, uint32_t T, uint32_t pos0, uint32_t idx_nh, uint32_t idx_hd,
    uint32_t rot_dim, float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t ih = blockIdx.y;
  if (t >= T || ih >= idx_nh) return;
  const uint32_t pos = pos0 + t;
  const uint32_t half = rot_dim >> 1u;
  const uint32_t idx_rot = (rot_dim < idx_hd) ? rot_dim : idx_hd;
  const float* cos_p = cos_table + static_cast<size_t>(pos) * half;
  const float* sin_p = sin_table + static_cast<size_t>(pos) * half;
  const float* q_src = idx_qk_out + (static_cast<size_t>(t) * (idx_nh + 1u) + ih) * idx_hd;
  float* q_dst = idx_q_rot_out + (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
  apply_norm_rope_head(q_src, idx_q_norm_w, cos_p, sin_p, q_dst, nullptr, idx_hd, idx_rot, eps);
}

// Per-query O(n_pool) 4-pass 8-bit Radix-Select top-M pool selector (exact tie-break matching torch.topk!).
// Grid: (T), Block: 256 (8 warps). Up to 4096 pools; more route to `q4qsa2::launch_qsa_prefill_select_pools_v2`.
__global__ __launch_bounds__(256, 1) void k_qsa_prefill_select_pools(
    const float* __restrict__ idx_q_rot,   // [T, idx_nh, idx_hd]
    const float* __restrict__ idx_k_pool,  // [max_pools, idx_hd]
    int32_t* __restrict__ sel_pools,       // [T, top_m]
    uint32_t T, uint32_t pos0, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool, uint32_t budget) {
  const uint32_t t = blockIdx.x;
  if (t >= T) return;
  const uint32_t q_len = pos0 + t + 1u;
  if (q_len <= budget) return;

  const uint32_t n_pool = q_len / kpool;
  const uint32_t top_m = budget / kpool;
  const uint32_t np = (n_pool < 4096u) ? n_pool : 4096u;
  const uint32_t pick = (top_m < np) ? top_m : np;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_keys[4096];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_tot[8];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_out_cnt;

  const float inv_sqrt = rsqrtf(static_cast<float>(idx_hd));
  const float* q_t = idx_q_rot + static_cast<size_t>(t) * idx_nh * idx_hd;

  // 8 warps score all valid causal pools p in [0, np)
  for (uint32_t p = warp_id; p < np; p += 8u) {
    const float* kp = idx_k_pool + static_cast<size_t>(p) * idx_hd;
    float total = 0.0f;
    for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
      const float* qp = q_t + static_cast<size_t>(ih) * idx_hd;
      float dot = 0.0f;
      for (uint32_t i = lane; i < idx_hd; i += 32u) {
        dot = fmaf(__ldg(qp + i), __ldg(kp + i), dot);
      }
      dot = warp_sum(dot);
      if (dot > 0.0f) total += dot * inv_sqrt;
    }
    if (lane == 0u) {
      s_keys[p] = float_to_ordered_u32(total);
    }
  }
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

    const uint32_t c = s_hist[255u - tid];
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
        const uint32_t tv = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += tv;
      }
    }
    __syncthreads();
    const uint32_t ge_cnt = inclusive + s_warp_tot[warp_id];
    const uint32_t gt_cnt = ge_cnt - c;
    if (gt_cnt < cur_rem && ge_cnt >= cur_rem) {
      const uint32_t b = 255u - tid;
      s_prefix = cur_pref | (b << shift);
      s_mask = cur_mask | (0xFFu << shift);
      s_rem = cur_rem - gt_cnt;
    }
    __syncthreads();
  }

  int32_t* dst = sel_pools + static_cast<size_t>(t) * top_m;
  const uint32_t thresh = s_prefix;

  for (uint32_t i = tid; i < np; i += 256u) {
    if (s_keys[i] > thresh) {
      const uint32_t slot = atomicAdd(&s_out_cnt, 1u);
      if (slot < pick) dst[slot] = static_cast<int32_t>(i);
    }
  }
  __syncthreads();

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
        const uint32_t tv = s_warp_tot[w];
        s_warp_tot[w] = run;
        run += tv;
      }
      const uint32_t next_cnt = cur_cnt + run;
      s_out_cnt = (next_cnt < pick) ? next_cnt : pick;
    }
    __syncthreads();
    if (eq) {
      const uint32_t slot = cur_cnt + s_warp_tot[warp_id] + wrank;
      if (slot < pick) dst[slot] = static_cast<int32_t>(idx);
    }
    __syncthreads();
  }
}

// Pure-CUDA FP32 online-softmax QSA prefill SDPA (hd == 256 specialized GQA-fused LDG.E.128 path).
// O(1) shared memory (16 KiB/CTA), zero S x S score matrix, supports BOTH dense causal (q_len <= budget)
// and sparse pool-selected + tail (q_len > budget), fused output sigmoid(gate) + BF16 rounding.
// Grid: (T, nkv, (gqa + 7) / 8), Block: 256 (8 warps share K/V tile across GQA heads).
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_sdpa_bf16_hd256(
    const uint16_t* __restrict__ q_rot_bf16, const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16, const float* __restrict__ qp_gate,
    const int32_t* __restrict__ sel_pools, float* __restrict__ o_flat, uint32_t T, uint32_t pos0,
    uint32_t nq, uint32_t nkv, uint32_t kpool, uint32_t budget) {
  const uint32_t t = blockIdx.x;
  const uint32_t kh = blockIdx.y;
  const uint32_t grp = blockIdx.z;
  if (t >= T || kh >= nkv) return;

  const uint32_t gqa = nq / nkv;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t local_g = grp * 8u + warp_id;
  const bool active = (local_g < gqa);
  const uint32_t h = kh * gqa + local_g;

  const uint32_t q_len = pos0 + t + 1u;
  const bool use_sparse = (sel_pools != nullptr && q_len > budget);
  const uint32_t top_m = budget / kpool;
  const uint32_t tail_lo = (q_len / kpool) * kpool;
  const uint32_t tail_cnt = q_len - tail_lo;
  const uint32_t n_keys = use_sparse ? (top_m * kpool + tail_cnt) : q_len;
  const int32_t* sp_row = use_sparse ? (sel_pools + static_cast<size_t>(t) * top_m) : nullptr;

  constexpr float scale = 0.0625f;  // 1 / sqrt(256)
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
  if (active) {
    const uint16_t* qp = q_rot_bf16 + (static_cast<size_t>(t) * nq + h) * 256u + lane * 8u;
    const uint4 q4v = __ldg(reinterpret_cast<const uint4*>(qp));
    q0 = bf16_to_f32(q4v.x & 0xFFFFu) * scale;
    q1 = bf16_to_f32(q4v.x >> 16u) * scale;
    q2 = bf16_to_f32(q4v.y & 0xFFFFu) * scale;
    q3 = bf16_to_f32(q4v.y >> 16u) * scale;
    q4 = bf16_to_f32(q4v.z & 0xFFFFu) * scale;
    q5 = bf16_to_f32(q4v.z >> 16u) * scale;
    q6 = bf16_to_f32(q4v.w & 0xFFFFu) * scale;
    q7 = bf16_to_f32(q4v.w >> 16u) * scale;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float m_run = -INFINITY;  // osm_*: no contributing key yet
  float l_run = 0.0f;

  alignas(16) __shared__ uint16_t s_k[16][256];
  alignas(16) __shared__ uint16_t s_v[16][256];

  for (uint32_t k0 = 0u; k0 < n_keys; k0 += 16u) {
    const uint32_t bk = (k0 + 16u <= n_keys) ? 16u : (n_keys - k0);
#pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
      const uint32_t vidx = tid + step * 256u;
      const uint32_t j = vidx >> 5u;
      const uint32_t l = vidx & 31u;
      if (j < bk) {
        const uint32_t ki = k0 + j;
        uint32_t cell = ki;
        if (use_sparse) {
          if (ki < top_m * kpool) {
            cell = static_cast<uint32_t>(sp_row[ki / kpool]) * kpool + (ki % kpool);
          } else {
            cell = tail_lo + (ki - top_m * kpool);
          }
        }
        const size_t kv_off = (static_cast<size_t>(cell) * nkv + kh) * 256u + l * 8u;
        *reinterpret_cast<uint4*>(&s_k[j][l * 8u]) =
            __ldg(reinterpret_cast<const uint4*>(k_cache_bf16 + kv_off));
        *reinterpret_cast<uint4*>(&s_v[j][l * 8u]) =
            __ldg(reinterpret_cast<const uint4*>(v_cache_bf16 + kv_off));
      }
    }
    __syncthreads();

    if (active) {
      for (uint32_t j = 0u; j < bk; ++j) {
        const uint4 k4 = *reinterpret_cast<const uint4*>(&s_k[j][lane * 8u]);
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
        // osm_* online softmax shared with the union kernel: a -inf score (warp-uniform) never
        // touches a0..a7, so its V (even NaN / inf) is skipped. For finite scores when the
        // previous m_run > -1e37f, osm_step matches the prior sentinel update (m_run init
        // -1e38f, alpha = 0 unless previous m_run > -1e37f) bit-for-bit. When the previous
        // m_run <= -1e37f (finite), osm_step retains the earlier contribution
        // (alpha = exp(m_run - m_new)) instead of resetting alpha = 0; for NaN scores, osm_max
        // propagates NaN into the running maximum (previously fmaxf kept m_run finite while
        // expf(NaN - m_new) already propagated NaN into l and a). The CPU mirror is an
        // independent host reference applying the same osm_step update.
        if (q4qsa2::qsa_is_neginf(score)) continue;
        const q4qsa2::OsmStep st =
            q4qsa2::osm_step(score, m_run, l_run);  // shared with the CPU mirrors
        const float alpha = st.alpha, p = st.p;

        const uint4 v4 = *reinterpret_cast<const uint4*>(&s_v[j][lane * 8u]);
        a0 = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), a0 * alpha);
        a1 = fmaf(p, bf16_to_f32(v4.x >> 16u), a1 * alpha);
        a2 = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), a2 * alpha);
        a3 = fmaf(p, bf16_to_f32(v4.y >> 16u), a3 * alpha);
        a4 = fmaf(p, bf16_to_f32(v4.z & 0xFFFFu), a4 * alpha);
        a5 = fmaf(p, bf16_to_f32(v4.z >> 16u), a5 * alpha);
        a6 = fmaf(p, bf16_to_f32(v4.w & 0xFFFFu), a6 * alpha);
        a7 = fmaf(p, bf16_to_f32(v4.w >> 16u), a7 * alpha);
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = q4qsa2::osm_inv_l(l_run);
    const float* gp = qp_gate + ((static_cast<size_t>(t) * nq + h) * 2u + 1u) * 256u + lane * 8u;
    const float4 g03 = *reinterpret_cast<const float4*>(gp);
    const float4 g47 = *reinterpret_cast<const float4*>(gp + 4u);
    float* dst = o_flat + (static_cast<size_t>(t) * nq + h) * 256u + lane * 8u;
    *reinterpret_cast<float4*>(dst) =
        make_float4(bf16_round_f32(bf16_round_f32(a0 * inv_l) * sigmoid_f32(g03.x)),
                    bf16_round_f32(bf16_round_f32(a1 * inv_l) * sigmoid_f32(g03.y)),
                    bf16_round_f32(bf16_round_f32(a2 * inv_l) * sigmoid_f32(g03.z)),
                    bf16_round_f32(bf16_round_f32(a3 * inv_l) * sigmoid_f32(g03.w)));
    *reinterpret_cast<float4*>(dst + 4u) =
        make_float4(bf16_round_f32(bf16_round_f32(a4 * inv_l) * sigmoid_f32(g47.x)),
                    bf16_round_f32(bf16_round_f32(a5 * inv_l) * sigmoid_f32(g47.y)),
                    bf16_round_f32(bf16_round_f32(a6 * inv_l) * sigmoid_f32(g47.z)),
                    bf16_round_f32(bf16_round_f32(a7 * inv_l) * sigmoid_f32(g47.w)));
  }
}

// General hd <= 256 FP32 online-softmax QSA prefill SDPA (supports e.g. hd=64, 128, 256, 0 spills!).
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_sdpa_bf16_gen(
    const uint16_t* __restrict__ q_rot_bf16, const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16, const float* __restrict__ qp_gate,
    const int32_t* __restrict__ sel_pools, float* __restrict__ o_flat, uint32_t T, uint32_t pos0,
    uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t kpool, uint32_t budget) {
  const uint32_t t = blockIdx.x;
  const uint32_t kh = blockIdx.y;
  const uint32_t grp = blockIdx.z;
  if (t >= T || kh >= nkv) return;

  const uint32_t gqa = nq / nkv;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t local_g = grp * 8u + warp_id;
  const bool active = (local_g < gqa);
  const uint32_t h = kh * gqa + local_g;

  const uint32_t q_len = pos0 + t + 1u;
  const bool use_sparse = (sel_pools != nullptr && q_len > budget);
  const uint32_t top_m = budget / kpool;
  const uint32_t tail_lo = (q_len / kpool) * kpool;
  const uint32_t tail_cnt = q_len - tail_lo;
  const uint32_t n_keys = use_sparse ? (top_m * kpool + tail_cnt) : q_len;
  const int32_t* sp_row = use_sparse ? (sel_pools + static_cast<size_t>(t) * top_m) : nullptr;

  const float scale = rsqrtf(static_cast<float>(hd));
  float q_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float a_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (active) {
    const uint16_t* qp = q_rot_bf16 + (static_cast<size_t>(t) * nq + h) * hd;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const uint32_t d = lane + c * 32u;
      if (d < hd) q_r[c] = bf16_to_f32(qp[d]) * scale;
    }
  }

  float m_run = -INFINITY;  // osm_*: no contributing key yet
  float l_run = 0.0f;

  __shared__ uint16_t s_k[16][256];
  __shared__ uint16_t s_v[16][256];

  for (uint32_t k0 = 0u; k0 < n_keys; k0 += 16u) {
    const uint32_t bk = (k0 + 16u <= n_keys) ? 16u : (n_keys - k0);
    for (uint32_t idx = tid; idx < bk * hd; idx += 256u) {
      const uint32_t j = idx / hd;
      const uint32_t d = idx - j * hd;
      const uint32_t ki = k0 + j;
      uint32_t cell = ki;
      if (use_sparse) {
        if (ki < top_m * kpool) {
          cell = static_cast<uint32_t>(sp_row[ki / kpool]) * kpool + (ki % kpool);
        } else {
          cell = tail_lo + (ki - top_m * kpool);
        }
      }
      const size_t kv_off = (static_cast<size_t>(cell) * nkv + kh) * hd + d;
      s_k[j][d] = __ldg(k_cache_bf16 + kv_off);
      s_v[j][d] = __ldg(v_cache_bf16 + kv_off);
    }
    __syncthreads();

    if (active) {
      for (uint32_t j = 0u; j < bk; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = lane + c * 32u;
          if (d < hd) dot = fmaf(q_r[c], bf16_to_f32(s_k[j][d]), dot);
        }
        const float score = warp_sum(dot);
        if (q4qsa2::qsa_is_neginf(score)) continue;  // osm_*, as in k_qsa_prefill_sdpa_bf16_hd256
        const float m_new = q4qsa2::osm_max(m_run, score);
        const float alpha = q4qsa2::osm_weight(m_run, m_new);
        const float p = q4qsa2::osm_weight(score, m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = lane + c * 32u;
          if (d < hd) a_r[c] = fmaf(p, bf16_to_f32(s_v[j][d]), a_r[c] * alpha);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = q4qsa2::osm_inv_l(l_run);
    const float* gp = qp_gate + ((static_cast<size_t>(t) * nq + h) * 2u + 1u) * hd;
    float* dst = o_flat + (static_cast<size_t>(t) * nq + h) * hd;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const uint32_t d = lane + c * 32u;
      if (d < hd) {
        dst[d] = bf16_round_f32(bf16_round_f32(a_r[c] * inv_l) * sigmoid_f32(gp[d]));
      }
    }
  }
}

// =============================================================================
// Pure-CUDA C++17 Launch Wrappers
// =============================================================================
cudaError_t launch_qsa_prefill_rope_kv_write(
    const float* q_proj_out, const float* k_proj_out, const float* v_proj_out,
    const float* idx_qk_out, const float* q_norm_w, const float* k_norm_w,
    const float* idx_k_norm_w, const float* cos_table, const float* sin_table, uint16_t* q_rot_bf16,
    uint16_t* k_cache_bf16, uint16_t* v_cache_bf16, float* idx_k_raw_cache, float* idx_k_pool_cache,
    uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rot_dim,
    uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool, float eps, cudaStream_t stream) {
  if (T == 0u || hd == 0u || hd > 256u || rot_dim == 0u || (rot_dim & 1u) != 0u || rot_dim > hd) {
    return cudaErrorInvalidValue;
  }
  if (idx_qk_out != nullptr && (idx_hd == 0u || idx_hd > 256u)) {
    return cudaErrorInvalidValue;
  }
  const uint64_t y_blks64 = static_cast<uint64_t>(nq) + nkv + (idx_qk_out != nullptr ? 1u : 0u);
  if (y_blks64 == 0u || y_blks64 > 65535u) return cudaErrorInvalidValue;
  const uint32_t y_blks = static_cast<uint32_t>(y_blks64);
  k_qsa_prefill_rope_kv_write<<<dim3(T, y_blks), dim3(128u), 0, stream>>>(
      q_proj_out, k_proj_out, v_proj_out, idx_qk_out, q_norm_w, k_norm_w, cos_table, sin_table,
      q_rot_bf16, k_cache_bf16, v_cache_bf16, idx_k_raw_cache, T, pos0, nq, nkv, hd, rot_dim,
      idx_nh, idx_hd, eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  if (idx_qk_out != nullptr && kpool > 0u) {
    const uint32_t first_p = pos0 / kpool;
    const uint32_t last_p = (pos0 + T) / kpool;
    if (last_p > first_p) {
      k_qsa_prefill_pool_update<<<dim3(last_p - first_p), dim3(128u), 0, stream>>>(
          idx_k_raw_cache, idx_k_norm_w, cos_table, sin_table, idx_k_pool_cache, first_p,
          last_p - first_p, idx_hd, rot_dim, kpool, eps);
      return cudaGetLastError();
    }
  }
  return cudaSuccess;
}

cudaError_t launch_qsa_prefill_idx_q_rope(const float* idx_qk_out, const float* idx_q_norm_w,
                                          const float* cos_table, const float* sin_table,
                                          float* idx_q_rot_out, uint32_t T, uint32_t pos0,
                                          uint32_t idx_nh, uint32_t idx_hd, uint32_t rot_dim,
                                          float eps, cudaStream_t stream) {
  if (T == 0u || idx_nh == 0u || idx_nh > 65535u || idx_hd == 0u || idx_hd > 256u ||
      rot_dim == 0u || (rot_dim & 1u) != 0u) {
    return cudaErrorInvalidValue;
  }
  k_qsa_prefill_idx_q_rope<<<dim3(T, idx_nh), dim3(128u), 0, stream>>>(
      idx_qk_out, idx_q_norm_w, cos_table, sin_table, idx_q_rot_out, T, pos0, idx_nh, idx_hd,
      rot_dim, eps);
  return cudaGetLastError();
}

cudaError_t launch_qsa_prefill_select_pools(const float* idx_q_rot, const float* idx_k_pool,
                                            int32_t* sel_pools, uint32_t T, uint32_t pos0,
                                            uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
                                            uint32_t budget, bool qsa_v2, float* v2_scores,
                                            size_t v2_scores_cap, cudaStream_t stream) {
  if (T == 0u || idx_nh == 0u || idx_hd == 0u || kpool == 0u) return cudaErrorInvalidValue;
  // > 4096 pools (or v2 ON): tiled 16-query scorer + unbounded radix select (no 4096-pool truncation).
  if (qsa_v2 || q4qsa2::needs_unbounded_select((static_cast<uint64_t>(pos0) + T) / kpool)) {
    return q4qsa2::launch_qsa_prefill_select_pools_v2(idx_q_rot, idx_k_pool, sel_pools, v2_scores,
                                                      v2_scores_cap, T, pos0, idx_nh, idx_hd, kpool,
                                                      budget, stream);
  }
  k_qsa_prefill_select_pools<<<dim3(T), dim3(256u), 0, stream>>>(
      idx_q_rot, idx_k_pool, sel_pools, T, pos0, idx_nh, idx_hd, kpool, budget);
  return cudaGetLastError();
}

cudaError_t launch_qsa_prefill_sdpa_bf16(const uint16_t* q_rot_bf16, const uint16_t* k_cache_bf16,
                                         const uint16_t* v_cache_bf16, const float* qp_gate,
                                         const int32_t* sel_pools, float* o_flat, uint32_t T,
                                         uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t hd,
                                         uint32_t kpool, uint32_t budget, bool qsa_v2,
                                         bool qsa_mma_off, uint32_t* union_scratch,
                                         size_t union_cap, cudaStream_t stream) {
  if (T == 0u || nq == 0u || nkv == 0u || nkv > 65535u || (nq % nkv) != 0u || hd == 0u ||
      hd > 256u || q_rot_bf16 == nullptr || k_cache_bf16 == nullptr || v_cache_bf16 == nullptr ||
      qp_gate == nullptr || o_flat == nullptr) {
    return cudaErrorInvalidValue;
  }
  const uint32_t gqa = nq / nkv;
  if (gqa > 65535u * 8u) return cudaErrorInvalidValue;
  const dim3 grd(T, nkv, (gqa + 7u) / 8u);
  const dim3 blk(256u, 1u, 1u);
  auto a16 = [](const void* p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
  };
  const bool qkv_a16 = a16(q_rot_bf16) && a16(k_cache_bf16) && a16(v_cache_bf16);
  const bool gate_out_a16 = a16(qp_gate) && a16(o_flat);
  // `qsa_mma_off`: the calling engine's ERALLM_CUDA_QSA_MMA=0 (`kernel_env`, strict at init); the legacy route
  // honors it only on the aligned hd == 256 MMA path, V2 checks it for the conflict reject.
  const bool mma_off = qsa_mma_off && (qsa_v2 || (hd == 256u && qkv_a16 && gate_out_a16));
  const q4qsa2::QsaPrefillRoute rt = q4qsa2::qsa_prefill_route(
      qsa_v2, mma_off, hd, qkv_a16, gate_out_a16, sel_pools != nullptr, T, pos0, budget, nq);
  q4qsa2::QsaPrefillKernel kernel = rt.kernel;
  if (kernel == q4qsa2::QsaPrefillKernel::kReject) {
    std::fprintf(stderr, "erallm-cuda: launch_qsa_prefill_sdpa_bf16: %s\n", rt.reject);
    return cudaErrorInvalidValue;
  }
  if (rt.require_mma) {
    const cudaError_t cap =
        q4qsa2::require_qsa_bf16_mma("launch_qsa_prefill_sdpa_bf16 (all-dense)");
    if (cap != cudaSuccess) return cap;
  } else if (rt.probe_mma) {
    bool supported = false;
    const char* reason = nullptr;
    const cudaError_t perr = q4qsa2::probe_qsa_bf16_mma(&supported, &reason);
    const int err = q4qsa2::qsa_legacy_mma_resolve(static_cast<int>(perr), supported, &kernel);
    if (err != 0) return static_cast<cudaError_t>(err);
  }
  switch (kernel) {
    case q4qsa2::QsaPrefillKernel::kV2Launcher:
      return q4qsa2::launch_qsa_prefill_sdpa_bf16_v2(
          q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate, sel_pools, o_flat, union_scratch,
          union_cap, T, pos0, nq, nkv, kpool, budget, stream);
    case q4qsa2::QsaPrefillKernel::kDenseMma:
      return launch_qsa_prefill_sdpa_bf16_mma_hd256(q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate,
                                                    o_flat, T, pos0, nq, nkv, stream);
    case q4qsa2::QsaPrefillKernel::kScalarHd256:
      k_qsa_prefill_sdpa_bf16_hd256<<<grd, blk, 0, stream>>>(q_rot_bf16, k_cache_bf16, v_cache_bf16,
                                                             qp_gate, sel_pools, o_flat, T, pos0,
                                                             nq, nkv, kpool, budget);
      break;
    default:
      k_qsa_prefill_sdpa_bf16_gen<<<grd, blk, 0, stream>>>(q_rot_bf16, k_cache_bf16, v_cache_bf16,
                                                           qp_gate, sel_pools, o_flat, T, pos0, nq,
                                                           nkv, hd, kpool, budget);
      break;
  }
  return cudaGetLastError();
}

}  // namespace q4pre
