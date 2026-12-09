// Multi-Row (M=1..6) HC4, BF16 GEMV, Router, Delayed-Commit GDN (Q38_GDN_DC) & PLE Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace q4spec {
using namespace q4math;

static constexpr uint32_t MAX_M = 6u;

// =============================================================================
// =============================================================================
// 3. Delayed-Commit GDN (Q38_GDN_DC): Conv+SiLU+AB & 1x-BW Recurrence Verify/Flush
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_gdn_dc_conv_and_ab_m(
    const int32_t* __restrict__ ctl,         // [pos, prev_A, prev_p, cur_p]
    const float* __restrict__ qkv_in_m,      // [M, conv_dim]
    float* __restrict__ conv_state,          // [conv_dim, klen - 1]
    float* __restrict__ qkv_dc_0,            // [M_MAX, conv_dim]
    float* __restrict__ qkv_dc_1,            // [M_MAX, conv_dim]
    const float* __restrict__ conv_w,        // [conv_dim, klen]
    float* __restrict__ conv_out_m,          // [M, conv_dim]
    const uint16_t* __restrict__ xa_bf16_m,  // [M, D]
    const uint16_t* __restrict__ w_a_bf16,   // [nv, D]
    const uint16_t* __restrict__ w_b_bf16,   // [nv, D]
    float* __restrict__ a_out_m,             // [M, nv]
    float* __restrict__ b_out_m,             // [M, nv]
    uint32_t M, uint32_t conv_dim, uint32_t klen, uint32_t nv, uint32_t D, uint32_t conv_blks) {
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (bid < conv_blks) {
    const uint32_t c = bid * 256u + tid;
    if (c >= conv_dim) return;
    const uint32_t hist = klen - 1u;
    const uint32_t prev_a = static_cast<uint32_t>(ctl[1]);
    const float* prev_qkv = (ctl[2] == 0) ? qkv_dc_0 : qkv_dc_1;
    float* cur_qkv = (ctl[3] == 0) ? qkv_dc_0 : qkv_dc_1;

    float* st = conv_state + static_cast<size_t>(c) * hist;
    const float* w = conv_w + static_cast<size_t>(c) * klen;

    // 1. Commit previous accepted tokens into `conv_state` (supports arbitrary klen >= 1, 0 stack frame!).
    for (uint32_t a = 0u; a < prev_a; ++a) {
      for (uint32_t i = 0u; i + 1u < hist; ++i) st[i] = st[i + 1u];
      if (hist > 0u) st[hist - 1u] = prev_qkv[static_cast<size_t>(a) * conv_dim + c];
    }

    // 2. Speculatively advance M tokens directly from committed `st` + `qkv_in_m` (0 local array!).
    for (uint32_t t = 0u; t < M; ++t) {
      const float cur = qkv_in_m[static_cast<size_t>(t) * conv_dim + c];
      cur_qkv[static_cast<size_t>(t) * conv_dim + c] = cur;
      float acc = 0.0f;
      for (uint32_t j = 0u; j < hist; ++j) {
        const uint32_t lag = hist - j;
        const float v = (t >= lag) ? qkv_in_m[static_cast<size_t>(t - lag) * conv_dim + c]
                                   : st[hist - (lag - t)];
        acc = fmaf(v, w[j], acc);
      }
      acc = fmaf(cur, w[hist], acc);
      conv_out_m[static_cast<size_t>(t) * conv_dim + c] = silu_f32(acc);
    }
    return;
  }

  // Fused weight-amortized in_proj_a / in_proj_b across M tokens
  const uint32_t r = bid - conv_blks;
  if (r >= 2u * nv) return;
  const bool is_a = (r < nv);
  const uint32_t row = is_a ? r : (r - nv);
  const uint4* wv =
      reinterpret_cast<const uint4*>((is_a ? w_a_bf16 : w_b_bf16) + static_cast<size_t>(row) * D);
  const uint32_t k_vec8 = D >> 3u;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  float acc[MAX_M];
#pragma unroll
  for (uint32_t t = 0u; t < MAX_M; ++t) acc[t] = 0.0f;

  for (uint32_t vi = tid; vi < k_vec8; vi += 256u) {
    const uint4 w4 = __ldg(wv + vi);
    const float w0 = bf16_to_f32(w4.x & 0xFFFFu), w1 = bf16_to_f32(w4.x >> 16u);
    const float w2 = bf16_to_f32(w4.y & 0xFFFFu), w3 = bf16_to_f32(w4.y >> 16u);
    const float w4f = bf16_to_f32(w4.z & 0xFFFFu), w5 = bf16_to_f32(w4.z >> 16u);
    const float w6 = bf16_to_f32(w4.w & 0xFFFFu), w7 = bf16_to_f32(w4.w >> 16u);
#pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
      if (t < M) {
        const uint4 x4 =
            __ldg(reinterpret_cast<const uint4*>(xa_bf16_m + static_cast<size_t>(t) * D) + vi);
        acc[t] = fmaf(w0, bf16_to_f32(x4.x & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w1, bf16_to_f32(x4.x >> 16u), acc[t]);
        acc[t] = fmaf(w2, bf16_to_f32(x4.y & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w3, bf16_to_f32(x4.y >> 16u), acc[t]);
        acc[t] = fmaf(w4f, bf16_to_f32(x4.z & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w5, bf16_to_f32(x4.z >> 16u), acc[t]);
        acc[t] = fmaf(w6, bf16_to_f32(x4.w & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w7, bf16_to_f32(x4.w >> 16u), acc[t]);
      }
    }
  }
  __shared__ float s_w[MAX_M][8];
#pragma unroll
  for (uint32_t t = 0u; t < MAX_M; ++t) {
    if (t < M) {
      const float ws = warp_sum(acc[t]);
      if (lane == 0u) s_w[t][warp_id] = ws;
    }
  }
  __syncthreads();
  if (tid < M) {
    const float res = bf16_round_f32(s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] +
                                     s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7]);
    if (is_a)
      a_out_m[static_cast<size_t>(tid) * nv + row] = res;
    else
      b_out_m[static_cast<size_t>(tid) * nv + row] = res;
  }
}

// Delayed-Commit GDN Recurrence Verify (`Q38_GDN_DC`):
// 1x read + 1x write of `state` regardless of M! Zero state copies, 0-ULP bit-identical to serial M=1!
// Grid: (nv, dv / 32), Block: 128 threads (4 warps split DK).
template <uint32_t DK>
__global__ __launch_bounds__(128, 4) void k_gdn_dc_verify_step(
    const int32_t* __restrict__ ctl,       // [pos, prev_A, prev_p, cur_p]
    const float* __restrict__ conv_out_m,  // [M, 2*nk*DK + nv*dv]
    const float* __restrict__ a_in_m,      // [M, nv]
    const float* __restrict__ b_in_m,      // [M, nv]
    const float* __restrict__ a_log,       // [nv]
    const float* __restrict__ dt_bias,     // [nv]
    float* __restrict__ state,             // [nv, DK, dv] committed in-place
    float* __restrict__ dc_k_0,            // [M_MAX, nk * DK]
    float* __restrict__ dc_delta_0,        // [M_MAX, nv * dv]
    float* __restrict__ dc_g_0,            // [M_MAX, nv]
    float* __restrict__ dc_k_1, float* __restrict__ dc_delta_1, float* __restrict__ dc_g_1,
    float* __restrict__ y_raw_m,  // [M, nv * dv]
    uint32_t M, uint32_t nk, uint32_t nv, uint32_t dv) {
  constexpr uint32_t K_PER_WARP = DK >> 2u;
  const uint32_t hv = blockIdx.x;
  const uint32_t vb = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (hv >= nv) return;

  const uint32_t ratio = nv / nk;
  const uint32_t hk = hv / ratio;
  const uint32_t key_dim = nk * DK;
  const uint32_t conv_dim = 2u * key_dim + nv * dv;
  const uint32_t v_col = vb * 32u + lane;
  const uint32_t k0 = warp_id * K_PER_WARP;

  __shared__ float s_q[DK];
  __shared__ float s_k[DK];
  __shared__ float s_red[4][32];
  __shared__ float s_g;
  __shared__ float s_beta;

  float* st_hv = state + static_cast<size_t>(hv) * DK * dv;
  float r_st[K_PER_WARP];
#pragma unroll
  for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
    r_st[i] = st_hv[static_cast<size_t>(k0 + i) * dv + v_col];
  }

  // 1. Replay `prev_A` accepted tokens in registers (ZERO __syncthreads()!) and commit ONCE!
  const uint32_t prev_a = static_cast<uint32_t>(ctl[1]);
  if (prev_a > 0u) {
    const float* pk = (ctl[2] == 0) ? dc_k_0 : dc_k_1;
    const float* pd = (ctl[2] == 0) ? dc_delta_0 : dc_delta_1;
    const float* pg = (ctl[2] == 0) ? dc_g_0 : dc_g_1;
    for (uint32_t a = 0u; a < prev_a; ++a) {
      const float gt = pg[static_cast<size_t>(a) * nv + hv];
      const float dt = pd[static_cast<size_t>(a) * (nv * dv) + hv * dv + v_col];
      const float* kp = pk + static_cast<size_t>(a) * key_dim + hk * DK;
#pragma unroll
      for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
        r_st[i] = fmaf(kp[k0 + i], dt, r_st[i] * gt);
      }
    }
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
      st_hv[static_cast<size_t>(k0 + i) * dv + v_col] = r_st[i];
    }
  }

  // 2. Speculatively verify M candidate tokens strictly in registers (save factors to cur slot)
  float* ck = (ctl[3] == 0) ? dc_k_0 : dc_k_1;
  float* cd = (ctl[3] == 0) ? dc_delta_0 : dc_delta_1;
  float* cg = (ctl[3] == 0) ? dc_g_0 : dc_g_1;
  const float a_exp = expf(a_log[hv]);
  const float dtb = dt_bias[hv];

  for (uint32_t t = 0u; t < M; ++t) {
    const float* co = conv_out_m + static_cast<size_t>(t) * conv_dim;
    const float* q_src = co + hk * DK;
    const float* k_src = co + key_dim + hk * DK;

    if (warp_id == 0u) {
      float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
      for (uint32_t i = lane; i < DK; i += 32u) {
        const float qv = q_src[i], kv = k_src[i];
        q2 = fmaf(qv, qv, q2);
        k2 = fmaf(kv, kv, k2);
      }
      q2 = warp_sum(q2);
      k2 = warp_sum(k2);
      const float q_inv = rsqrtf(q2 + 1e-6f) * rsqrtf(static_cast<float>(DK));
      const float k_inv = rsqrtf(k2 + 1e-6f);
      float* ck_dst = ck + static_cast<size_t>(t) * key_dim + hk * DK;
      const bool write_k = (vb == 0u && (hv == hk * ratio));
#pragma unroll
      for (uint32_t i = lane; i < DK; i += 32u) {
        s_q[i] = q_src[i] * q_inv;
        const float kn = k_src[i] * k_inv;
        s_k[i] = kn;
        if (write_k) ck_dst[i] = kn;
      }
    } else if (tid == 32u) {
      const float gv = expf(-a_exp * softplus_f32(a_in_m[static_cast<size_t>(t) * nv + hv] + dtb));
      s_g = gv;
      s_beta = sigmoid_f32(b_in_m[static_cast<size_t>(t) * nv + hv]);
      if (vb == 0u) cg[static_cast<size_t>(t) * nv + hv] = gv;
    }
    __syncthreads();

    const float g = s_g;
    const float beta = s_beta;
    const float v_val = co[2u * key_dim + hv * dv + v_col];

    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
      const uint32_t kk = k0 + i;
      r_st[i] *= g;
      kv_part = fmaf(r_st[i], s_k[kk], kv_part);
    }
    s_red[warp_id][lane] = kv_part;
    __syncthreads();

    const float kv_mem = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
    const float delta = (v_val - kv_mem) * beta;
    if (warp_id == 0u) {
      cd[static_cast<size_t>(t) * (nv * dv) + hv * dv + v_col] = delta;
    }

    float y_part = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
      const uint32_t kk = k0 + i;
      r_st[i] = fmaf(s_k[kk], delta, r_st[i]);
      y_part = fmaf(r_st[i], s_q[kk], y_part);
    }
    __syncthreads();
    s_red[warp_id][lane] = y_part;
    __syncthreads();
    if (warp_id == 0u) {
      y_raw_m[static_cast<size_t>(t) * (nv * dv) + hv * dv + v_col] =
          s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
    }
  }
}

// Standalone flush kernels (called only when transitioning from spec -> serial M=1 / prefill / snapshot)
template <uint32_t DK>
__global__ __launch_bounds__(128, 4) void k_gdn_dc_commit_flush(const float* __restrict__ dc_k,
                                                                const float* __restrict__ dc_delta,
                                                                const float* __restrict__ dc_g,
                                                                float* __restrict__ state,
                                                                uint32_t prev_a, uint32_t nk,
                                                                uint32_t nv, uint32_t dv) {
  constexpr uint32_t K_PER_WARP = DK >> 2u;
  const uint32_t hv = blockIdx.x;
  const uint32_t vb = blockIdx.y;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  if (hv >= nv || prev_a == 0u) return;

  const uint32_t hk = hv / (nv / nk);
  const uint32_t key_dim = nk * DK;
  const uint32_t v_col = vb * 32u + lane;
  const uint32_t k0 = warp_id * K_PER_WARP;
  float* st_hv = state + static_cast<size_t>(hv) * DK * dv;

  float r_st[K_PER_WARP];
#pragma unroll
  for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
    r_st[i] = st_hv[static_cast<size_t>(k0 + i) * dv + v_col];
  }
  for (uint32_t a = 0u; a < prev_a; ++a) {
    const float gt = dc_g[static_cast<size_t>(a) * nv + hv];
    const float dt = dc_delta[static_cast<size_t>(a) * (nv * dv) + hv * dv + v_col];
    const float* kp = dc_k + static_cast<size_t>(a) * key_dim + hk * DK;
#pragma unroll
    for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
      r_st[i] = fmaf(kp[k0 + i], dt, r_st[i] * gt);
    }
  }
#pragma unroll
  for (uint32_t i = 0u; i < K_PER_WARP; ++i) {
    st_hv[static_cast<size_t>(k0 + i) * dv + v_col] = r_st[i];
  }
}

__global__ __launch_bounds__(256, 4) void k_gdn_dc_conv_flush(const float* __restrict__ qkv_dc,
                                                              float* __restrict__ conv_state,
                                                              uint32_t prev_a, uint32_t conv_dim,
                                                              uint32_t klen) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= conv_dim || prev_a == 0u || klen <= 1u) return;
  const uint32_t hist = klen - 1u;
  float* st = conv_state + static_cast<size_t>(c) * hist;
  for (uint32_t a = 0u; a < prev_a; ++a) {
    for (uint32_t i = 0u; i + 1u < hist; ++i) st[i] = st[i + 1u];
    st[hist - 1u] = qkv_dc[static_cast<size_t>(a) * conv_dim + c];
  }
}

__global__ __launch_bounds__(128, 4) void k_rms_gated_sigmoid_m(const float* __restrict__ y_raw_m,
                                                                const float* __restrict__ z_in_m,
                                                                const float* __restrict__ norm_w,
                                                                float* __restrict__ out_m,
                                                                uint32_t M, uint32_t nv,
                                                                uint32_t dv, float eps) {
  const uint32_t hv = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (hv >= nv || t >= M) return;

  const size_t base = (static_cast<size_t>(t) * nv + hv) * dv;
  __shared__ float s_wsum[4];
  float sq = 0.0f;
  for (uint32_t i = tid; i < dv; i += 128u) {
    const float v = y_raw_m[base + i];
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_wsum[tid >> 5u] = sq;
  __syncthreads();
  const float r =
      rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) / static_cast<float>(dv) + eps);
  for (uint32_t i = tid; i < dv; i += 128u) {
    out_m[base + i] =
        bf16_round_f32(y_raw_m[base + i] * r * norm_w[i] * sigmoid_f32(z_in_m[base + i]));
  }
}

// =============================================================================
// 4. Multi-Row PLE Layer-1 (Scale, Gate+Norm, Delayed-Commit Dilated Conv & Flush)
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_ple_scale_m(const uint16_t* __restrict__ ple_in_m,
                                                        uint16_t* __restrict__ ple_scaled_m,
                                                        uint32_t n_elems, float scale) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i < n_elems) {
    ple_scaled_m[i] = f32_to_bf16_rn(bf16_to_f32(ple_in_m[i]) * scale);
  }
}

__global__ __launch_bounds__(256, 4) void k_ple_gate_norm_m(
    const float* __restrict__ h_m, const float* __restrict__ keys_raw_m,
    const float* __restrict__ vals_m, const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_query_w, const float* __restrict__ norm_conv_w,
    float* __restrict__ gated_m, float* __restrict__ normed_m, uint32_t M, uint32_t D, uint32_t hc,
    float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t s = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (t >= M || s >= hc) return;

  const uint32_t H = hc * D;
  const size_t h_off = static_cast<size_t>(t) * H + static_cast<size_t>(s) * D;
  const uint32_t w_base = s * D;
  const float* hs = h_m + h_off;
  const float* ks = keys_raw_m + h_off;
  const float* vs = vals_m + static_cast<size_t>(t) * D;

  __shared__ float s_kq[8], s_qq[8], s_dot[8], s_g2[8];
  float k2 = 0.0f, q2 = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kv = ks[i], qv = hs[i];
    k2 = fmaf(kv, kv, k2);
    q2 = fmaf(qv, qv, q2);
  }
  k2 = warp_sum(k2);
  q2 = warp_sum(q2);
  if ((tid & 31u) == 0u) {
    s_kq[tid >> 5u] = k2;
    s_qq[tid >> 5u] = q2;
  }
  __syncthreads();
  const float rk =
      rsqrtf((s_kq[0] + s_kq[1] + s_kq[2] + s_kq[3] + s_kq[4] + s_kq[5] + s_kq[6] + s_kq[7]) /
                 static_cast<float>(D) +
             eps);
  const float rq =
      rsqrtf((s_qq[0] + s_qq[1] + s_qq[2] + s_qq[3] + s_qq[4] + s_qq[5] + s_qq[6] + s_qq[7]) /
                 static_cast<float>(D) +
             eps);

  float dot = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float kn = ks[i] * rk * norm_key_w[w_base + i];
    const float qn = hs[i] * rq * norm_query_w[w_base + i];
    dot = fmaf(kn, qn, dot);
  }
  dot = warp_sum(dot);
  if ((tid & 31u) == 0u) s_dot[tid >> 5u] = dot;
  __syncthreads();
  const float g_raw =
      (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7]) *
      rsqrtf(static_cast<float>(D));
  const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
  const float gate = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g_raw), 1e-6f)));

  float g2 = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float gv = gate * vs[i];
    gated_m[h_off + i] = gv;
    g2 = fmaf(gv, gv, g2);
  }
  g2 = warp_sum(g2);
  if ((tid & 31u) == 0u) s_g2[tid >> 5u] = g2;
  __syncthreads();
  const float rg =
      rsqrtf((s_g2[0] + s_g2[1] + s_g2[2] + s_g2[3] + s_g2[4] + s_g2[5] + s_g2[6] + s_g2[7]) /
                 static_cast<float>(D) +
             eps);
  for (uint32_t i = tid; i < D; i += 256u) {
    normed_m[h_off + i] = gated_m[h_off + i] * rg * norm_conv_w[w_base + i];
  }
}

__global__ __launch_bounds__(256, 4) void k_ple_dc_conv_commit_and_step(
    const int32_t* __restrict__ ctl,
    const float* __restrict__ gated_m,   // [M, H]
    const float* __restrict__ normed_m,  // [M, H]
    float* __restrict__ ple_state,       // [H, hist]
    float* __restrict__ ple_dc_0,        // [M_MAX, H]
    float* __restrict__ ple_dc_1,        // [M_MAX, H]
    const float* __restrict__ conv_w,    // [H, klen]
    float* __restrict__ out_m,           // [M, H]
    uint32_t M, uint32_t H, uint32_t klen, uint32_t dil) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= H) return;
  const uint32_t hist = (klen - 1u) * dil;
  const uint32_t prev_a = static_cast<uint32_t>(ctl[1]);
  const float* prev_n = (ctl[2] == 0) ? ple_dc_0 : ple_dc_1;
  float* cur_n = (ctl[3] == 0) ? ple_dc_0 : ple_dc_1;

  float* st = ple_state + static_cast<size_t>(c) * hist;
  const float* w = conv_w + static_cast<size_t>(c) * klen;

  // Commit `prev_a` tokens into `ple_state`
  for (uint32_t a = 0u; a < prev_a; ++a) {
    for (uint32_t i = 0u; i + 1u < hist; ++i) st[i] = st[i + 1u];
    if (hist > 0u) st[hist - 1u] = prev_n[static_cast<size_t>(a) * H + c];
  }

  // Speculatively step M tokens directly from committed `st` + `normed_m` (ZERO local array / stack frame!)
  for (uint32_t t = 0u; t < M; ++t) {
    const float cur = normed_m[static_cast<size_t>(t) * H + c];
    cur_n[static_cast<size_t>(t) * H + c] = cur;
    float acc = 0.0f;
    for (uint32_t j = 0u; j + 1u < klen; ++j) {
      const uint32_t lag = (klen - 1u - j) * dil;
      const float v =
          (t >= lag) ? normed_m[static_cast<size_t>(t - lag) * H + c] : st[hist - (lag - t)];
      acc = fmaf(v, w[j], acc);
    }
    acc = fmaf(cur, w[klen - 1u], acc);
    out_m[static_cast<size_t>(t) * H + c] = gated_m[static_cast<size_t>(t) * H + c] + silu_f32(acc);
  }
}

__global__ __launch_bounds__(256, 4) void k_ple_dc_conv_flush(const float* __restrict__ ple_dc,
                                                              float* __restrict__ ple_state,
                                                              uint32_t prev_a, uint32_t H,
                                                              uint32_t hist) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= H || prev_a == 0u || hist == 0u) return;
  float* st = ple_state + static_cast<size_t>(c) * hist;
  for (uint32_t a = 0u; a < prev_a; ++a) {
    for (uint32_t i = 0u; i + 1u < hist; ++i) st[i] = st[i + 1u];
    st[hist - 1u] = ple_dc[static_cast<size_t>(a) * H + c];
  }
}

__global__ __launch_bounds__(256, 4) void k_add_f32_inplace_m(float* __restrict__ dst,
                                                              const float* __restrict__ src,
                                                              uint32_t n) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

// =============================================================================
// Launch Wrappers
cudaError_t launch_gdn_dc_verify_all(
    const int32_t* ctl, const float* qkv_in_m, const float* z_in_m, const uint16_t* xa_bf16_m,
    const uint16_t* w_a_bf16, const uint16_t* w_b_bf16, float* a_buf_m, float* b_buf_m,
    float* conv_state, float* qkv_dc_0, float* qkv_dc_1, const float* conv_w, const float* a_log,
    const float* dt_bias, const float* norm_w, float* gdn_state, float* dc_k_0, float* dc_delta_0,
    float* dc_g_0, float* dc_k_1, float* dc_delta_1, float* dc_g_1, float* conv_out_m,
    float* y_raw_m, float* out_in_m, uint32_t M, uint32_t conv_dim, uint32_t klen, uint32_t D,
    uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv, float eps, cudaStream_t stream) {
  if (M == 0u || M > MAX_M || conv_dim == 0u || klen == 0u || (D & 7u) != 0u ||
      (dk != 64u && dk != 128u) || dv == 0u || (dv & 31u) != 0u || nk == 0u || (nv % nk) != 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t conv_blks = (conv_dim + 255u) / 256u;
  // Serial M = 1 decode projects A/B with the 256-thread fused conv+ab kernel only for dv == 128 and with the
  // 128-thread pair GEMV otherwise; verify mirrors that split so each row keeps the serial FP32 reduction order.
  const bool fused_ab = (dv == 128u);
  k_gdn_dc_conv_and_ab_m<<<dim3(conv_blks + (fused_ab ? 2u * nv : 0u)), dim3(256u), 0, stream>>>(
      ctl, qkv_in_m, conv_state, qkv_dc_0, qkv_dc_1, conv_w, conv_out_m, xa_bf16_m, w_a_bf16,
      w_b_bf16, a_buf_m, b_buf_m, M, conv_dim, klen, nv, D, conv_blks);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (!fused_ab) {
    err = q4dec::launch_bf16_gemv_pair_m(xa_bf16_m, w_a_bf16, w_b_bf16, a_buf_m, b_buf_m, M, nv, nv,
                                         D, true, true, stream);
    if (err != cudaSuccess) return err;
  }

  const dim3 grd(nv, dv >> 5u, 1u);
  if (dk == 64u) {
    k_gdn_dc_verify_step<64u><<<grd, dim3(128u), 0, stream>>>(
        ctl, conv_out_m, a_buf_m, b_buf_m, a_log, dt_bias, gdn_state, dc_k_0, dc_delta_0, dc_g_0,
        dc_k_1, dc_delta_1, dc_g_1, y_raw_m, M, nk, nv, dv);
  } else {
    k_gdn_dc_verify_step<128u><<<grd, dim3(128u), 0, stream>>>(
        ctl, conv_out_m, a_buf_m, b_buf_m, a_log, dt_bias, gdn_state, dc_k_0, dc_delta_0, dc_g_0,
        dc_k_1, dc_delta_1, dc_g_1, y_raw_m, M, nk, nv, dv);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_rms_gated_sigmoid_m<<<dim3(nv, M, 1u), dim3(128u), 0, stream>>>(y_raw_m, z_in_m, norm_w,
                                                                    out_in_m, M, nv, dv, eps);
  return cudaGetLastError();
}

cudaError_t launch_gdn_dc_flush_layer(const float* qkv_dc, float* conv_state, const float* dc_k,
                                      const float* dc_delta, const float* dc_g, float* gdn_state,
                                      uint32_t prev_a, uint32_t conv_dim, uint32_t klen,
                                      uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv,
                                      cudaStream_t stream) {
  if (prev_a == 0u) return cudaSuccess;
  if ((dk != 64u && dk != 128u) || dv == 0u || (dv & 31u) != 0u || nk == 0u || (nv % nk) != 0u) {
    return cudaErrorInvalidValue;
  }
  k_gdn_dc_conv_flush<<<dim3((conv_dim + 255u) / 256u), dim3(256u), 0, stream>>>(
      qkv_dc, conv_state, prev_a, conv_dim, klen);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const dim3 grd(nv, dv >> 5u, 1u);
  if (dk == 64u) {
    k_gdn_dc_commit_flush<64u>
        <<<grd, dim3(128u), 0, stream>>>(dc_k, dc_delta, dc_g, gdn_state, prev_a, nk, nv, dv);
  } else {
    k_gdn_dc_commit_flush<128u>
        <<<grd, dim3(128u), 0, stream>>>(dc_k, dc_delta, dc_g, gdn_state, prev_a, nk, nv, dv);
  }
  return cudaGetLastError();
}

cudaError_t launch_ple_dc_verify_m(const int32_t* ctl, const uint16_t* ple_in_m,
                                   uint16_t* ple_scaled_m, const ple_a8::Affine8View& key_proj,
                                   const ple_a8::Affine8View& val_proj, const float* norm_key_w,
                                   const float* norm_query_w, const float* norm_conv_w,
                                   const float* conv_w, float* h_m, float* keys_raw_m,
                                   float* vals_m, float* gated_m, float* normed_m, float* ple_state,
                                   float* ple_dc_0, float* ple_dc_1, float* out_m, uint32_t M,
                                   uint32_t D, uint32_t hc, uint32_t ple_dim, uint32_t klen,
                                   uint32_t dil, float scale, float eps, cudaStream_t stream) {
  if (M == 0u || M > MAX_M || D == 0u || hc == 0u || ple_dim == 0u || klen == 0u || dil == 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t H = hc * D;
  k_ple_scale_m<<<dim3((M * ple_dim + 255u) / 256u), dim3(256u), 0, stream>>>(
      ple_in_m, ple_scaled_m, M * ple_dim, scale);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // Same 128-thread pair GEMV as M = 1 decode, one grid row per token (bit-identical per row).
  err = ple_a8::launch_affine8_gemv_pair_m(ple_scaled_m, key_proj, val_proj, keys_raw_m, vals_m, M,
                                           H, D, ple_dim, true, true, stream);
  if (err != cudaSuccess) return err;

  k_ple_gate_norm_m<<<dim3(M, hc, 1u), dim3(256u), 0, stream>>>(h_m, keys_raw_m, vals_m, norm_key_w,
                                                                norm_query_w, norm_conv_w, gated_m,
                                                                normed_m, M, D, hc, eps);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_ple_dc_conv_commit_and_step<<<dim3((H + 255u) / 256u), dim3(256u), 0, stream>>>(
      ctl, gated_m, normed_m, ple_state, ple_dc_0, ple_dc_1, conv_w, out_m, M, H, klen, dil);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_add_f32_inplace_m<<<dim3((M * H + 255u) / 256u), dim3(256u), 0, stream>>>(h_m, out_m, M * H);
  return cudaGetLastError();
}

cudaError_t launch_ple_dc_flush(const float* ple_dc, float* ple_state, uint32_t prev_a, uint32_t H,
                                uint32_t hist, cudaStream_t stream) {
  if (prev_a == 0u || hist == 0u) return cudaSuccess;
  k_ple_dc_conv_flush<<<dim3((H + 255u) / 256u), dim3(256u), 0, stream>>>(ple_dc, ple_state, prev_a,
                                                                          H, hist);
  return cudaGetLastError();
}

}  // namespace q4spec
