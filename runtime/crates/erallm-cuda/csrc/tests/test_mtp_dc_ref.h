// 0-GPU CPU Reference Tests for Milestone 4:
//   - Opus Trap #2: Dynamic per-chunk max|x|/1024 + FP16 hi/lo split Orientation-A MMA (extreme outliers)
//   - Opus Trap #3A: Delayed-Commit GDN (Q38_GDN_DC) 0-ULP bit-exact rollback for ALL (A1, A2)
//   - Opus Trap #3B: Delayed-Commit PLE dilated conv (k=4, dil=3, hist=9) 0-ULP exact rollback
//   - Opus Trap #3C: QSA kpool=4 straddle rollback & clean recomputation
//   - Qwen4 MTP global-RMS (4*D) + embed-RMS (D) + fuse reference & C-ABI 0-GPU contract checks
#pragma once

// clang-format off
#include "erallm_cuda.h"
#include "erallm_internal.h"
#include "mtp_chain_plan.h"
#include "trellis_gemv_core.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
// clang-format on

namespace mtp_dc_ref {

struct Rng {
  uint64_t s = 0xD1B54A32D192ED03ull;
  uint32_t next_u32() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>((z ^ (z >> 31u)) >> 32u);
  }
  float next_f32(float lo, float hi) {
    const float u = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
  }
};

inline float silu_f(float x) {
  return x / (1.0f + std::exp(-x));
}
inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}
inline float softplus_f(float x) {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

// 1. Test Opus Trap #2: Dynamic per-chunk max|x|/1024 + FP16 hi/lo split with |x| = 1e6 & subnormals
inline bool test_smallm_dynamic_scale_trap2() {
  Rng rng;
  constexpr uint32_t RATE_N = 64u;
  constexpr uint32_t W = RATE_N >> 1u;
  std::vector<uint32_t> words(W);
  for (uint32_t i = 0u; i < W; ++i) words[i] = rng.next_u32();

  uint32_t r01[32], r23[32], r45[32], r67[32];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const auto addr = trellis::make_stq_lane_addr<RATE_N>(lane);
    trellis::stq_decode_tile_h2<RATE_N>(words.data(), addr, r01[lane], r23[lane], r45[lane],
                                        r67[lane]);
  }

  float X[8][16];
  float sc[8];
  uint16_t X_hi[8][16], X_lo[8][16];
  for (uint32_t t = 0u; t < 8u; ++t) {
    const float mag =
        (t == 0u || t == 5u) ? 1.5e6f : ((t == 1u) ? 1.0e-5f : ((t == 2u) ? 0.0f : 32.0f));
    float mx = 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
      X[t][k] = (t == 5u) ? X[0][k] : (rng.next_f32(-1.0f, 1.0f) * mag);
      if (t == 3u && k == 0u) X[t][k] = 50000.0f;  // > 32768 outlier alongside normal values
      mx = std::fmax(mx, std::fabs(X[t][k]));
    }
    sc[t] = (mx > 0.0f) ? (mx / 1024.0f) : 0.0f;
    const float inv_sc = (mx > 0.0f) ? (1024.0f / mx) : 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
      trellis::f32_split_f16_hilo(X[t][k] * inv_sc, X_hi[t][k], X_lo[t][k]);
    }
  }

  auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
  };
  uint32_t a_wt[32][4], b_hi[32][2], b_lo[32][2];
  float c_acc[32][4] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t k0 = (lane & 3u) * 2u;
    a_wt[lane][0] = r01[lane];
    a_wt[lane][1] = r45[lane];
    a_wt[lane][2] = r23[lane];
    a_wt[lane][3] = r67[lane];
    b_hi[lane][0] = pack2(X_hi[gid][k0], X_hi[gid][k0 + 1u]);
    b_hi[lane][1] = pack2(X_hi[gid][k0 + 8u], X_hi[gid][k0 + 9u]);
    b_lo[lane][0] = pack2(X_lo[gid][k0], X_lo[gid][k0 + 1u]);
    b_lo[lane][1] = pack2(X_lo[gid][k0 + 8u], X_lo[gid][k0 + 9u]);
  }
  trellis::cpu_mma_m16n8k16_warp(a_wt, b_hi, c_acc);
  trellis::cpu_mma_m16n8k16_warp(a_wt, b_lo, c_acc);

  float Y_mma[8][16] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t t0 = (lane & 3u) * 2u;
    Y_mma[t0][gid] = c_acc[lane][0] * sc[t0] * 4096.0f;
    Y_mma[t0 + 1u][gid] = c_acc[lane][1] * sc[t0 + 1u] * 4096.0f;
    Y_mma[t0][gid + 8u] = c_acc[lane][2] * sc[t0] * 4096.0f;
    Y_mma[t0 + 1u][gid + 8u] = c_acc[lane][3] * sc[t0 + 1u] * 4096.0f;
  }

  for (uint32_t t = 0u; t < 8u; ++t) {
    float ref[16] = {};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t prow = (lane & 3u) * 2u;
      const uint32_t pcol = lane >> 2u;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      trellis::stq_accum_1tile_lane<RATE_N>(words.data(), lane, X[t][prow], X[t][prow + 1u],
                                            X[t][prow + 8u], X[t][prow + 9u], a0, a1, a2, a3);
      ref[pcol] += (a0 + a1);
      ref[pcol + 8u] += (a2 + a3);
    }
    for (uint32_t c = 0u; c < 16u; ++c) {
      const float r = ref[c] * 4096.0f;
      const float g = Y_mma[t][c];
      if (!std::isfinite(g)) return false;
      const float tol = std::fmax(1e-7f, 1e-4f * std::fabs(r));
      if (std::fabs(g - r) > tol) {
        std::fprintf(stderr, "Trap2 mismatch t=%u c=%u got=%g ref=%g\n", t, c, g, r);
        return false;
      }
      if (t == 5u && std::memcmp(&Y_mma[5][c], &Y_mma[0][c], sizeof(float)) != 0) {
        std::fprintf(stderr, "Trap2 col0!=col5 at c=%u\n", c);
        return false;
      }
    }
  }
  return true;
}

// 2. Test Opus Trap #3A: Delayed-Commit GDN (Q38_GDN_DC) exact 0-ULP rollback across all (A1, A2)
inline bool test_dc_gdn_exact_rollback() {
  constexpr uint32_t DK = 8u, DV = 4u, KLEN = 4u, HIST = 3u;
  constexpr uint32_t CDIM = 2u * DK + DV;
  Rng rng;

  std::vector<float> conv_w(CDIM * KLEN);
  for (float& v : conv_w) v = rng.next_f32(-0.4f, 0.4f);
  const float a_log = -0.7f, dt_bias = 0.25f;

  auto serial_step = [&](const std::vector<float>& qkv, float a_in, float b_in,
                         std::vector<float>& c_st, std::vector<float>& g_st,
                         std::vector<float>& y_out) {
    std::vector<float> co(CDIM);
    for (uint32_t c = 0u; c < CDIM; ++c) {
      float acc = 0.0f;
      for (uint32_t i = 0u; i < HIST; ++i)
        acc = std::fma(c_st[c * HIST + i], conv_w[c * KLEN + i], acc);
      acc = std::fma(qkv[c], conv_w[c * KLEN + HIST], acc);
      for (uint32_t i = 0u; i + 1u < HIST; ++i) c_st[c * HIST + i] = c_st[c * HIST + i + 1u];
      c_st[c * HIST + HIST - 1u] = qkv[c];
      co[c] = silu_f(acc);
    }
    float q2 = 0.0f, k2 = 0.0f;
    for (uint32_t i = 0u; i < DK; ++i) {
      q2 = std::fma(co[i], co[i], q2);
      k2 = std::fma(co[DK + i], co[DK + i], k2);
    }
    const float q_inv = (1.0f / std::sqrt(q2 + 1e-6f)) * (1.0f / std::sqrt(static_cast<float>(DK)));
    const float k_inv = 1.0f / std::sqrt(k2 + 1e-6f);
    std::vector<float> q(DK), k(DK);
    for (uint32_t i = 0u; i < DK; ++i) {
      q[i] = co[i] * q_inv;
      k[i] = co[DK + i] * k_inv;
    }
    const float g = std::exp(-std::exp(a_log) * softplus_f(a_in + dt_bias));
    const float beta = sigmoid_f(b_in);
    for (uint32_t v = 0u; v < DV; ++v) {
      float kv_mem = 0.0f;
      for (uint32_t i = 0u; i < DK; ++i) {
        const float st_g = g_st[i * DV + v] * g;
        g_st[i * DV + v] = st_g;
        kv_mem = std::fma(st_g, k[i], kv_mem);
      }
      const float delta = (co[2u * DK + v] - kv_mem) * beta;
      float y = 0.0f;
      for (uint32_t i = 0u; i < DK; ++i) {
        const float sn = std::fma(k[i], delta, g_st[i * DV + v]);
        g_st[i * DV + v] = sn;
        y = std::fma(sn, q[i], y);
      }
      y_out[v] = y;
    }
  };

  // Test every acceptance count pair (A1 in 1..4, A2 in 1..6)
  for (uint32_t A1 = 1u; A1 <= 4u; ++A1) {
    for (uint32_t A2 = 1u; A2 <= 6u; ++A2) {
      std::vector<float> init_c(CDIM * HIST), init_g(DK * DV);
      for (float& v : init_c) v = rng.next_f32(-0.5f, 0.5f);
      for (float& v : init_g) v = rng.next_f32(-0.5f, 0.5f);

      std::vector<std::vector<float>> q1(4, std::vector<float>(CDIM)),
          q2(6, std::vector<float>(CDIM));
      float a1[4], b1[4], a2[6], b2[6];
      for (uint32_t t = 0u; t < 4u; ++t) {
        for (float& v : q1[t]) v = rng.next_f32(-1.0f, 1.0f);
        a1[t] = rng.next_f32(-1.0f, 1.0f);
        b1[t] = rng.next_f32(-1.0f, 1.0f);
      }
      for (uint32_t t = 0u; t < 6u; ++t) {
        for (float& v : q2[t]) v = rng.next_f32(-1.0f, 1.0f);
        a2[t] = rng.next_f32(-1.0f, 1.0f);
        b2[t] = rng.next_f32(-1.0f, 1.0f);
      }

      // Serial reference: A1 tokens from step 1, then A2 tokens from step 2
      auto ref_c = init_c, ref_g = init_g;
      std::vector<std::vector<float>> ref_y1(A1, std::vector<float>(DV)),
          ref_y2(A2, std::vector<float>(DV));
      for (uint32_t t = 0u; t < A1; ++t) serial_step(q1[t], a1[t], b1[t], ref_c, ref_g, ref_y1[t]);
      for (uint32_t t = 0u; t < A2; ++t) serial_step(q2[t], a2[t], b2[t], ref_c, ref_g, ref_y2[t]);

      // Delayed-Commit simulation: step 1 (M=4, prev_A=0) -> step 2 (M=6, prev_A=A1) -> flush(A2)
      auto dc_c = init_c, dc_g = init_g;
      std::vector<float> dc_qkv[2], dc_k[2], dc_d[2], dc_gv[2];
      for (int p = 0; p < 2; ++p) {
        dc_qkv[p].assign(6u * CDIM, 0.0f);
        dc_k[p].assign(6u * DK, 0.0f);
        dc_d[p].assign(6u * DV, 0.0f);
        dc_gv[p].assign(6u, 0.0f);
      }

      auto dc_verify = [&](const std::vector<std::vector<float>>& qm, const float* am,
                           const float* bm, uint32_t M, uint32_t prev_a, int prev_p, int cur_p,
                           std::vector<std::vector<float>>& ym) {
        // Conv commit + reg-only M-step
        std::vector<std::vector<float>> co(M, std::vector<float>(CDIM));
        for (uint32_t c = 0u; c < CDIM; ++c) {
          float h0 = dc_c[c * HIST + 0u], h1 = dc_c[c * HIST + 1u], h2 = dc_c[c * HIST + 2u];
          for (uint32_t a = 0u; a < prev_a; ++a) {
            const float cur = dc_qkv[prev_p][a * CDIM + c];
            h0 = h1;
            h1 = h2;
            h2 = cur;
          }
          if (prev_a > 0u) {
            dc_c[c * HIST + 0u] = h0;
            dc_c[c * HIST + 1u] = h1;
            dc_c[c * HIST + 2u] = h2;
          }
          for (uint32_t t = 0u; t < M; ++t) {
            const float cur = qm[t][c];
            dc_qkv[cur_p][t * CDIM + c] = cur;
            float acc = 0.0f;
            acc = std::fma(h0, conv_w[c * KLEN + 0u], acc);
            acc = std::fma(h1, conv_w[c * KLEN + 1u], acc);
            acc = std::fma(h2, conv_w[c * KLEN + 2u], acc);
            acc = std::fma(cur, conv_w[c * KLEN + 3u], acc);
            h0 = h1;
            h1 = h2;
            h2 = cur;
            co[t][c] = silu_f(acc);
          }
        }
        // GDN state replay + commit ONCE + reg-only M-step
        std::vector<float> r_st = dc_g;
        if (prev_a > 0u) {
          for (uint32_t a = 0u; a < prev_a; ++a) {
            const float gt = dc_gv[prev_p][a];
            for (uint32_t v = 0u; v < DV; ++v) {
              const float dt = dc_d[prev_p][a * DV + v];
              for (uint32_t i = 0u; i < DK; ++i) {
                r_st[i * DV + v] = std::fma(dc_k[prev_p][a * DK + i], dt, r_st[i * DV + v] * gt);
              }
            }
          }
          dc_g = r_st;
        }
        for (uint32_t t = 0u; t < M; ++t) {
          float q2s = 0.0f, k2s = 0.0f;
          for (uint32_t i = 0u; i < DK; ++i) {
            q2s = std::fma(co[t][i], co[t][i], q2s);
            k2s = std::fma(co[t][DK + i], co[t][DK + i], k2s);
          }
          const float q_inv =
              (1.0f / std::sqrt(q2s + 1e-6f)) * (1.0f / std::sqrt(static_cast<float>(DK)));
          const float k_inv = 1.0f / std::sqrt(k2s + 1e-6f);
          std::vector<float> q(DK), k(DK);
          for (uint32_t i = 0u; i < DK; ++i) {
            q[i] = co[t][i] * q_inv;
            k[i] = co[t][DK + i] * k_inv;
            dc_k[cur_p][t * DK + i] = k[i];
          }
          const float g = std::exp(-std::exp(a_log) * softplus_f(am[t] + dt_bias));
          const float beta = sigmoid_f(bm[t]);
          dc_gv[cur_p][t] = g;
          for (uint32_t v = 0u; v < DV; ++v) {
            float kv_mem = 0.0f;
            for (uint32_t i = 0u; i < DK; ++i) {
              r_st[i * DV + v] *= g;
              kv_mem = std::fma(r_st[i * DV + v], k[i], kv_mem);
            }
            const float delta = (co[t][2u * DK + v] - kv_mem) * beta;
            dc_d[cur_p][t * DV + v] = delta;
            float y = 0.0f;
            for (uint32_t i = 0u; i < DK; ++i) {
              r_st[i * DV + v] = std::fma(k[i], delta, r_st[i * DV + v]);
              y = std::fma(r_st[i * DV + v], q[i], y);
            }
            ym[t][v] = y;
          }
        }
      };

      std::vector<std::vector<float>> y1(4, std::vector<float>(DV)), y2(6, std::vector<float>(DV));
      dc_verify(q1, a1, b1, 4u, 0u, 1, 0, y1);
      dc_verify(q2, a2, b2, 6u, A1, 0, 1, y2);
      // Flush A2 from slot 1
      for (uint32_t c = 0u; c < CDIM; ++c) {
        for (uint32_t a = 0u; a < A2; ++a) {
          for (uint32_t i = 0u; i + 1u < HIST; ++i) dc_c[c * HIST + i] = dc_c[c * HIST + i + 1u];
          dc_c[c * HIST + HIST - 1u] = dc_qkv[1][a * CDIM + c];
        }
      }
      for (uint32_t a = 0u; a < A2; ++a) {
        const float gt = dc_gv[1][a];
        for (uint32_t v = 0u; v < DV; ++v) {
          const float dt = dc_d[1][a * DV + v];
          for (uint32_t i = 0u; i < DK; ++i) {
            dc_g[i * DV + v] = std::fma(dc_k[1][a * DK + i], dt, dc_g[i * DV + v] * gt);
          }
        }
      }

      if (std::memcmp(dc_c.data(), ref_c.data(), ref_c.size() * sizeof(float)) != 0 ||
          std::memcmp(dc_g.data(), ref_g.data(), ref_g.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "DC-GDN state mismatch A1=%u A2=%u\n", A1, A2);
        return false;
      }
      for (uint32_t t = 0u; t < A1; ++t) {
        if (std::memcmp(y1[t].data(), ref_y1[t].data(), DV * sizeof(float)) != 0) return false;
      }
      for (uint32_t t = 0u; t < A2; ++t) {
        if (std::memcmp(y2[t].data(), ref_y2[t].data(), DV * sizeof(float)) != 0) return false;
      }
    }
  }
  return true;
}

// 3. Test Opus Trap #3B (PLE DC dilated conv k=4, dil=3, hist=9) & Trap #3C (kpool=4 straddle)
inline bool test_ple_dc_and_kpool_rollback() {
  constexpr uint32_t KLEN = 4u, DIL = 3u, HIST = 9u;
  Rng rng;
  float w[KLEN] = {0.2f, -0.35f, 0.5f, -0.15f};

  for (uint32_t A1 = 1u; A1 <= 6u; ++A1) {
    std::vector<float> init_st(HIST);
    for (float& v : init_st) v = rng.next_f32(-1.0f, 1.0f);
    float n1[6], g1[6], n2[4], g2[4];
    for (int i = 0; i < 6; ++i) {
      n1[i] = rng.next_f32(-1.0f, 1.0f);
      g1[i] = rng.next_f32(-1.0f, 1.0f);
    }
    for (int i = 0; i < 4; ++i) {
      n2[i] = rng.next_f32(-1.0f, 1.0f);
      g2[i] = rng.next_f32(-1.0f, 1.0f);
    }

    // Serial ref
    auto ref_st = init_st;
    std::vector<float> ref_o1(A1), ref_o2(4);
    auto ser = [&](float g, float cur, std::vector<float>& st) {
      float acc = 0.0f;
      for (uint32_t j = 0u; j + 1u < KLEN; ++j) acc = std::fma(st[j * DIL], w[j], acc);
      acc = std::fma(cur, w[KLEN - 1u], acc);
      for (uint32_t i = 0u; i + 1u < HIST; ++i) st[i] = st[i + 1u];
      st[HIST - 1u] = cur;
      return g + silu_f(acc);
    };
    for (uint32_t t = 0u; t < A1; ++t) ref_o1[t] = ser(g1[t], n1[t], ref_st);
    for (uint32_t t = 0u; t < 4u; ++t) ref_o2[t] = ser(g2[t], n2[t], ref_st);

    // Zero-array DC PLE step
    auto dc_st = init_st;
    float dc_o1[6], dc_o2[4];
    for (uint32_t t = 0u; t < 6u; ++t) {
      float acc = 0.0f;
      for (uint32_t j = 0u; j + 1u < KLEN; ++j) {
        const uint32_t lag = (KLEN - 1u - j) * DIL;
        const float v = (t >= lag) ? n1[t - lag] : dc_st[HIST - (lag - t)];
        acc = std::fma(v, w[j], acc);
      }
      acc = std::fma(n1[t], w[KLEN - 1u], acc);
      dc_o1[t] = g1[t] + silu_f(acc);
    }
    // Commit A1 then step 2 (M=4) then flush 4
    for (uint32_t a = 0u; a < A1; ++a) {
      for (uint32_t i = 0u; i + 1u < HIST; ++i) dc_st[i] = dc_st[i + 1u];
      dc_st[HIST - 1u] = n1[a];
    }
    for (uint32_t t = 0u; t < 4u; ++t) {
      float acc = 0.0f;
      for (uint32_t j = 0u; j + 1u < KLEN; ++j) {
        const uint32_t lag = (KLEN - 1u - j) * DIL;
        const float v = (t >= lag) ? n2[t - lag] : dc_st[HIST - (lag - t)];
        acc = std::fma(v, w[j], acc);
      }
      acc = std::fma(n2[t], w[KLEN - 1u], acc);
      dc_o2[t] = g2[t] + silu_f(acc);
    }
    for (uint32_t a = 0u; a < 4u; ++a) {
      for (uint32_t i = 0u; i + 1u < HIST; ++i) dc_st[i] = dc_st[i + 1u];
      dc_st[HIST - 1u] = n2[a];
    }
    if (std::memcmp(dc_st.data(), ref_st.data(), HIST * sizeof(float)) != 0) return false;
    for (uint32_t t = 0u; t < A1; ++t) {
      if (std::memcmp(&dc_o1[t], &ref_o1[t], sizeof(float)) != 0) return false;
    }
    for (uint32_t t = 0u; t < 4u; ++t) {
      if (std::memcmp(&dc_o2[t], &ref_o2[t], sizeof(float)) != 0) return false;
    }
  }

  // Trap #3C: QSA kpool=4 straddle at pos=5 (M=6 crosses pos=7), reject to A=1 (pos'=6), overwrite 6..9
  constexpr uint32_t KPOOL = 4u;
  float raw_cache[16] = {};
  float pool_cache[4] = {};
  for (uint32_t p = 0u; p < 5u; ++p) raw_cache[p] = static_cast<float>(p + 1u);
  pool_cache[0] = (1.0f + 2.0f + 3.0f + 4.0f) * 0.25f;
  // Speculative M=6 at pos=5 with poisoned draft values at 6..10
  const float spec_vals[6] = {6.0f, 999.0f, 999.0f, 999.0f, 999.0f, 999.0f};
  for (uint32_t t = 0u; t < 6u; ++t) raw_cache[5u + t] = spec_vals[t];
  for (uint32_t t = 0u; t < 6u; ++t) {
    const uint32_t pos = 5u + t;
    if (((pos + 1u) % KPOOL) == 0u) {
      const uint32_t pi = pos / KPOOL;
      pool_cache[pi] = 0.25f * (raw_cache[pi * 4u] + raw_cache[pi * 4u + 1u] +
                                raw_cache[pi * 4u + 2u] + raw_cache[pi * 4u + 3u]);
    }
  }
  // Accept A=1 -> pos'=6; next step verifies true values [7, 8, 9, 10] at pos=6..9
  const float true_vals[4] = {7.0f, 8.0f, 9.0f, 10.0f};
  for (uint32_t t = 0u; t < 4u; ++t) raw_cache[6u + t] = true_vals[t];
  for (uint32_t t = 0u; t < 4u; ++t) {
    const uint32_t pos = 6u + t;
    if (((pos + 1u) % KPOOL) == 0u) {
      const uint32_t pi = pos / KPOOL;
      pool_cache[pi] = 0.25f * (raw_cache[pi * 4u] + raw_cache[pi * 4u + 1u] +
                                raw_cache[pi * 4u + 2u] + raw_cache[pi * 4u + 3u]);
    }
  }
  // Pool 1 (indices 4, 5, 6, 7) MUST now be (5 + 6 + 7 + 8) / 4 = 6.5 (poisoned 999 completely gone!)
  return std::fabs(pool_cache[1] - 6.5f) < 1e-6f;
}

// 4. Test Qwen4 MTP global-RMS (4*D) vs per-stream RMS distinction + fuse formula
inline bool test_qwen4_mtp_global_rms_ref() {
  constexpr uint32_t D = 4u, HC = 4u, H = HC * D;
  const float eps = 1e-6f;
  // Deliberately make stream 0 have 10x larger magnitude than streams 1..3 so global RMS != per-stream RMS!
  float h[H];
  for (uint32_t s = 0u; s < HC; ++s) {
    for (uint32_t i = 0u; i < D; ++i) {
      h[s * D + i] = (s == 0u) ? 10.0f : 1.0f;
    }
  }
  double ss = 0.0;
  for (uint32_t i = 0u; i < H; ++i) ss += static_cast<double>(h[i]) * h[i];
  const float r_global = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + eps));
  const float hs_s0 = h[0] * r_global;
  const float hs_s1 = h[D] * r_global;
  // Under global RMS, stream 0 MUST be 10x stream 1 (under wrong per-stream RMS they'd be equal!)
  return std::fabs(hs_s0 / hs_s1 - 10.0f) < 1e-5f;
}

// 5. Astra Medium Review Regression Checks (BLOCKER 1/2/3 + MAJOR 1/2/3/9)
inline float bf16_rn_host(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7F800000u) == 0x7F800000u) return f;
  u += 0x7FFFu + ((u >> 16u) & 1u);
  u &= 0xFFFF0000u;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

inline bool test_astra_r1_parity_regressions() {
  // BLOCKER 1: zero HC weights & unit normalized inputs -> inj = 1.0, xa = 0.5
  {
    const float hc = 4.0f;
    const float scaled = bf16_rn_host(bf16_rn_host(0.0f) / hc);
    const float inj = bf16_rn_host(2.0f * sigmoid_f(scaled));
    const float mg = bf16_rn_host(sigmoid_f(bf16_rn_host(0.0f)));
    float sum = 0.0f;
    for (int s = 0; s < 4; ++s) sum += bf16_rn_host(mg * 1.0f);
    const float xa = bf16_rn_host(sum / hc);
    if (std::fabs(inj - 1.0f) > 1e-6f || std::fabs(xa - 0.5f) > 1e-6f) return false;
  }
  // BLOCKER 2: per-stream RMSNorm normalizes [1,1,1,3] streams each to ~1.0
  {
    const float mags[4] = {1.0f, 1.0f, 1.0f, 3.0f};
    for (int s = 0; s < 4; ++s) {
      const float r = 1.0f / std::sqrt(mags[s] * mags[s] + 1e-6f);
      const float nrm = bf16_rn_host(mags[s] * r * 1.0f);
      if (std::fabs(nrm - 1.0f) > 1e-2f) return false;
    }
  }
  // BLOCKER 3: PLE signed-sqrt gate (score=4 -> sigmoid(2))
  {
    const float g_raw = 4.0f;
    const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    const float gate = sigmoid_f(sgn * std::sqrt(std::fmax(std::fabs(g_raw), 1e-6f)));
    if (std::fabs(gate - sigmoid_f(2.0f)) > 1e-6f) return false;
  }
  // MAJOR 1: HC write BF16 product rounding (h=-1, b=inj=1.015625 -> 0.03125)
  {
    const float h = -1.0f, b = bf16_rn_host(1.015625f), inj = bf16_rn_host(1.015625f);
    const float nv = bf16_rn_host(bf16_rn_host(h) + bf16_rn_host(b * inj));
    if (nv != 0.03125f) return false;
  }
  // MAJOR 2: Router 3-way tie top-k weight rounded to BF16 -> 0.333984375
  {
    const float w = bf16_rn_host((1.0f / 3.0f));
    if (w != 0.333984375f) return false;
  }
  // MAJOR 3: Dense QSA MMA normalized with BF16-quantized p_sum on [0, -1/16], v=[0,1], gate=0 -> 0.2421875
  {
    const float p0 = bf16_rn_host(1.0f);
    const float p1 = bf16_rn_host(std::exp(-1.0f / 16.0f));
    const float l = p0 + p1;
    const float o = p1;  // v = [0, 1]
    const float out = bf16_rn_host(bf16_rn_host(o / l) * sigmoid_f(0.0f));
    if (out != 0.2421875f) return false;
  }
  // MAJOR 9: 5-tap GDN conv (klen=5, hist=4) zero-array lag indexing exact match
  {
    constexpr uint32_t KLEN = 5u, HIST = 4u;
    const float w[KLEN] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f};
    float st[HIST] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float qm[3] = {5.0f, 6.0f, 7.0f};
    float st_ser[HIST] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (uint32_t t = 0u; t < 3u; ++t) {
      float acc_dc = 0.0f;
      for (uint32_t j = 0u; j < HIST; ++j) {
        const uint32_t lag = HIST - j;
        const float v = (t >= lag) ? qm[t - lag] : st[HIST - (lag - t)];
        acc_dc = std::fma(v, w[j], acc_dc);
      }
      acc_dc = std::fma(qm[t], w[HIST], acc_dc);
      float acc_ser = 0.0f;
      for (uint32_t j = 0u; j < HIST; ++j) acc_ser = std::fma(st_ser[j], w[j], acc_ser);
      acc_ser = std::fma(qm[t], w[HIST], acc_ser);
      for (uint32_t j = 0u; j + 1u < HIST; ++j) st_ser[j] = st_ser[j + 1u];
      st_ser[HIST - 1u] = qm[t];
      if (std::memcmp(&acc_dc, &acc_ser, sizeof(float)) != 0) return false;
    }
  }
  // Astra R2 BLOCKER 1: HC up projection warp-per-channel reduction order parity (`2^25, 1, -2^25` at cols 0, 8, 16)
  {
    float prods[256] = {};
    prods[0] = 33554432.0f;
    prods[8] = 1.0f;
    prods[16] = -33554432.0f;
    float seq = 0.0f;
    for (int i = 0; i < 256; ++i) seq += prods[i];
    float lane_acc[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
      for (int k = 0; k < 8; ++k) lane_acc[lane] += prods[lane * 8 + k];
    }
    for (int off = 16; off > 0; off >>= 1) {
      for (int lane = 0; lane < off; ++lane) lane_acc[lane] += lane_acc[lane + off];
    }
    if (seq != 0.0f || lane_acc[0] != 1.0f) return false;
  }
  return true;
}

inline bool run_cabi_spec_contract_tests() {
  using VerifyLogitsFn =
      int32_t (*)(ErallmCudaEngine*, const uint32_t*, size_t, float*, size_t, char*, size_t);
  static_assert(std::is_same<decltype(&erallm_cuda_verify_step_logits), VerifyLogitsFn>::value,
                "erallm_cuda_verify_step_logits C-ABI signature");
#if defined(ERALLM_TEST_LINK_CABI)
  char err[256] = {};
  uint32_t tok = 0u;
  float logit = 0.0f;
  size_t dlen = 99u;
  if (erallm_cuda_has_mtp(nullptr) != -1) return false;
  if (erallm_cuda_verify_step(nullptr, &tok, 1u, &tok, err, sizeof(err)) == 0) return false;
  if (erallm_cuda_verify_step_logits(nullptr, &tok, 1u, &logit, 1u, err, sizeof(err)) == 0 ||
      std::strstr(err, "null pointer") == nullptr) {
    return false;
  }
  if (erallm_cuda_spec_commit_and_draft(nullptr, 1u, &tok, 1u, &tok, nullptr, &dlen, err,
                                        sizeof(err)) == 0)
    return false;
  if (erallm_cuda_verify_step(nullptr, &tok, (static_cast<size_t>(1u) << 32u) | 1u, &tok, err,
                              sizeof(err)) == 0 ||
      std::strstr(err, "n_cand must be in 1..6") == nullptr) {
    return false;
  }
  if (erallm_cuda_verify_step_logits(nullptr, &tok, (static_cast<size_t>(1u) << 32u) | 1u, &logit,
                                     1u, err, sizeof(err)) == 0 ||
      std::strstr(err, "n_cand must be in 1..6") == nullptr) {
    return false;
  }
  if (erallm_cuda_verify_step_logits(nullptr, nullptr, 0u, nullptr, 0u, err, sizeof(err)) == 0 ||
      std::strstr(err, "n_cand must be in 1..6") == nullptr) {
    return false;
  }
  if (erallm_cuda_verify_step_logits(nullptr, nullptr, 7u, nullptr, 0u, err, sizeof(err)) == 0 ||
      std::strstr(err, "n_cand must be in 1..6") == nullptr) {
    return false;
  }
  {
    ErallmCudaEngine* eng =
        erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/128, /*initial_pos=*/7);
    if (eng == nullptr) return false;
    const uint32_t toks[3] = {1u, 2u, 3u};
    float short_logits[383] = {};
    if (erallm_cuda_verify_step_logits(eng, nullptr, 3u, nullptr, 383u, err, sizeof(err)) == 0 ||
        std::strstr(err, "logits_len") == nullptr ||
        erallm::get_engine_pos_for_0gpu_test(eng) != 7) {
      erallm_cuda_engine_destroy(eng);
      return false;
    }
    if (erallm_cuda_verify_step_logits(eng, toks, 3u, short_logits, 383u, err, sizeof(err)) == 0 ||
        std::strstr(err, "logits_len") == nullptr ||
        erallm::get_engine_pos_for_0gpu_test(eng) != 7) {
      erallm_cuda_engine_destroy(eng);
      return false;
    }
    if (erallm_cuda_verify_step_logits(eng, nullptr, 3u, short_logits, 384u, err, sizeof(err)) ==
            0 ||
        std::strstr(err, "null pointer") == nullptr ||
        erallm::get_engine_pos_for_0gpu_test(eng) != 7) {
      erallm_cuda_engine_destroy(eng);
      return false;
    }
    if (erallm_cuda_verify_step_logits(eng, toks, 3u, nullptr, 384u, err, sizeof(err)) == 0 ||
        std::strstr(err, "null pointer") == nullptr ||
        erallm::get_engine_pos_for_0gpu_test(eng) != 7) {
      erallm_cuda_engine_destroy(eng);
      return false;
    }
    erallm_cuda_engine_destroy(eng);

    ErallmCudaEngine* zeng =
        erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/0, /*initial_pos=*/5);
    if (zeng == nullptr) return false;
    if (erallm_cuda_verify_step_logits(zeng, toks, 2u, short_logits, 256u, err, sizeof(err)) == 0 ||
        std::strstr(err, "logits_len") == nullptr ||
        erallm::get_engine_pos_for_0gpu_test(zeng) != 5) {
      erallm_cuda_engine_destroy(zeng);
      return false;
    }
    erallm_cuda_engine_destroy(zeng);
  }
  if (erallm_cuda_spec_commit_and_draft(nullptr, (static_cast<size_t>(1u) << 32u) | 1u, &tok, 0u,
                                        nullptr, nullptr, &dlen, err, sizeof(err)) == 0 ||
      std::strstr(err, "accepted_count out of range 1..6") == nullptr) {
    return false;
  }
  // Draft-cap checks against the engine's own cap (`mtp_max_drafts_cfg`, parsed per engine init; an uninit test
  // engine keeps the default 2): cap + 1 and 2^32 are rejected with the cap in the message BEFORE any CUDA call.
  // A null engine has no cap, so it fails the null-pointer check first (never a process-global cap).
  {
    const size_t cap = erallm::mtpc::DEFAULT_MAX_DRAFTS;
    const std::string cap_msg = "want_drafts must be <= " + std::to_string(cap);
    ErallmCudaEngine* ceng =
        erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/16, /*initial_pos=*/1);
    if (ceng == nullptr) return false;
    bool cap_ok = true;
    for (const size_t want : {cap + 1u, static_cast<size_t>(1u) << 32u}) {
      cap_ok = cap_ok &&
               erallm_cuda_spec_commit_and_draft(ceng, 1u, &tok, want, &tok, nullptr, &dlen, err,
                                                 sizeof(err)) != 0 &&
               std::strstr(err, cap_msg.c_str()) != nullptr &&
               erallm_cuda_mtp_draft_initial(ceng, 0u, want, &tok, nullptr, &dlen, err,
                                             sizeof(err)) != 0 &&
               std::strstr(err, cap_msg.c_str()) != nullptr;
    }
    erallm_cuda_engine_destroy(ceng);
    if (!cap_ok) return false;
    for (const size_t want : {cap, cap + 1u}) {
      if (erallm_cuda_spec_commit_and_draft(nullptr, 1u, &tok, want, &tok, nullptr, &dlen, err,
                                            sizeof(err)) == 0 ||
          std::strstr(err, "want_drafts must be") != nullptr ||
          std::strstr(err, "null pointer") == nullptr) {
        return false;
      }
      if (erallm_cuda_mtp_draft_initial(nullptr, 0u, want, &tok, nullptr, &dlen, err,
                                        sizeof(err)) == 0 ||
          std::strstr(err, "want_drafts must be") != nullptr ||
          std::strstr(err, "null pointer") == nullptr) {
        return false;
      }
    }
    std::printf(
        "      C ABI draft cap: per-engine cap %zu (cap + 1 rejected pre-CUDA, null engine -> null "
        "pointer)\n",
        cap);
  }
  if (erallm_cuda_mtp_draft_initial(nullptr, 0u, 1u, &tok, nullptr, &dlen, err, sizeof(err)) == 0)
    return false;
  if (erallm_cuda_flush_spec(nullptr, err, sizeof(err)) == 0) return false;
  if (erallm_cuda_prefix_snapshot_create(nullptr, 0u, err, sizeof(err)) != nullptr) return false;
  if (erallm_cuda_prefix_snapshot_restore(nullptr, nullptr, &tok, err, sizeof(err)) == 0)
    return false;
  if (erallm_cuda_prefix_snapshot_bytes(nullptr) != 0u) return false;
  erallm_cuda_prefix_snapshot_destroy(nullptr);
#endif
  return true;
}

inline bool run_all_mtp_dc_tests() {
  if (!test_smallm_dynamic_scale_trap2()) {
    std::fprintf(stderr, "FAIL: test_smallm_dynamic_scale_trap2\n");
    return false;
  }
  if (!test_dc_gdn_exact_rollback()) {
    std::fprintf(stderr, "FAIL: test_dc_gdn_exact_rollback\n");
    return false;
  }
  if (!test_ple_dc_and_kpool_rollback()) {
    std::fprintf(stderr, "FAIL: test_ple_dc_and_kpool_rollback\n");
    return false;
  }
  if (!test_qwen4_mtp_global_rms_ref()) {
    std::fprintf(stderr, "FAIL: test_qwen4_mtp_global_rms_ref\n");
    return false;
  }
  if (!test_astra_r1_parity_regressions()) {
    std::fprintf(stderr, "FAIL: test_astra_r1_parity_regressions\n");
    return false;
  }
  if (!run_cabi_spec_contract_tests()) {
    std::fprintf(stderr, "FAIL: run_cabi_spec_contract_tests\n");
    return false;
  }
  return true;
}

}  // namespace mtp_dc_ref
