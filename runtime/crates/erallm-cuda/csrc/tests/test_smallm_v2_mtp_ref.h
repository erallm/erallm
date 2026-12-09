// 0-GPU CPU model of CUDA Wave 3 (`trellis_smallm_mma_v2.cu`, `cuda_engine_mtp_chain.cu`):
//   1. Small-M MMA for all 9 trellis-w15 rates: v1 (post-H128 scale), v2 mode 1 ((v, e) xf H128, per-K-tile
//      FP16 hi/lo) and mode 2 (same, single FP16) vs an FP64 oracle, split_k in {1, 2, 4, 8}; (v, e)
//      tile fold + split reduction + xf output H128; extreme / zero / non-finite rows; last-CTA
//      reduction arrival-order test.
//   2. `test_smallm_v2_edge_ref.h`: separate runs for every M in 1..8 (inactive-row zeroing), K and
//      N tails (K = 640 / 1664, N = 384 / 640), Astra R1 regressions (epilogue overflow, 1e-20 rows),
//      SM75 / PTX-JIT fail-fast (no fallback path), lm_head mode, graph-capture error policy.
//   3. Split-K planning, env parsers (draft cap 1..4), sm80 probe, Gate 5 sizing (0 elements when unset).
//   4. MTP d1..d4 chain KV/RoPE state machine (kv = mtp_kv_len + s - 1, rope = pos + s - 1).
//   5. `test_smallm_v2_r2_ref.h`: Astra R2..R4 regressions (v2-only image rejected, exact-exponent
//      products at both FP32 range ends, graph-replay fault propagation, (v, e) folds);
//      `test_smallm_v2_r5_ref.h`: Astra R5 (xf H128 on both sides, per-K-tile operand exponents);
//      `test_smallm_v2_r6_ref.h`: finite-range MMA contract (lifted lo plane, wide in-tile range,
//      M = 1..8 at K = 4096) and strict cross-token bitwise prefix invariance (Astra R7-M1).
// Evidence scope: CPU emulation of operand prep (bit-exact helper reuse), per-tile MMA as sequential
// FP32 FMA (a model of tensor-core FP32 accumulation, NOT bit-exact HW), chunk folding, split
// reduction and output H128. Weights come from `stq_decode_tile_h2` on random trellis words.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "trellis_gemv_core.cuh"
#include "trellis_mma_prefill_v2.cuh"
#include "trellis_smallm_mma_v2.cuh"
#include "test_qsa_gdn_ref.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
// clang-format on

namespace smv2_test {

using erallm_test::SplitMix64;
namespace smv2 = trellis::smv2;

#define SMV2_REQUIRE(cond)                                                                 \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "[smv2] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                                        \
    }                                                                                      \
  } while (0)

// Running max of one per-case error, which must be finite FIRST (R8-m5): std::max(w, NaN) keeps w, so a
// NaN case would otherwise vanish behind an earlier finite maximum. Use as SMV2_REQUIRE(track_finite(..)).
inline bool track_finite(double& worst, double e) {
  if (!std::isfinite(e)) return false;
  worst = std::max(worst, e);
  return true;
}

constexpr uint32_t NC = smv2::BLK_COLS;  // one CTA column block (8 warps x 16 cols)
constexpr uint32_t MT = smv2::M_TILE;    // 8 token columns
constexpr int MODE_V1 = 0;               // emulate the v1 kernel (H128 first, then scale)

struct Problem {
  uint32_t K = 0u;
  uint32_t N = NC;         // output cols, multiple of 128 (one emulated CTA per 128-col block)
  std::vector<float> W;    // [K][N] decoded unscaled weights (exact FP16 values)
  std::vector<float> suh;  // [K]
  std::vector<float> svh;  // [N]
  std::vector<float> x;    // [MT][K]
};

inline float f16r(float v) {
  return trellis::f16_u16_to_f32_host(trellis::f32_to_f16_u16_host(v));
}

// Decode a K x N block tile by tile with the kernel's lane path (Orientation A: a = r01, r45, r23, r67).
template <uint32_t R>
void decode_weights(Problem& p, SplitMix64& rng) {
  constexpr uint32_t W = R >> 1u;
  p.W.assign(static_cast<size_t>(p.K) * p.N, 0.0f);
  uint32_t words[48] = {};
  auto lo = [](uint32_t v) {
    return trellis::f16_u16_to_f32_host(static_cast<uint16_t>(v & 0xFFFFu));
  };
  auto hi = [](uint32_t v) {
    return trellis::f16_u16_to_f32_host(static_cast<uint16_t>(v >> 16u));
  };
  for (uint32_t tk = 0u; tk < p.K / 16u; ++tk) {
    for (uint32_t tn = 0u; tn < p.N / 16u; ++tn) {
      for (uint32_t i = 0u; i < W; ++i) words[i] = static_cast<uint32_t>(rng.next_u64());
      auto set = [&](uint32_t n, uint32_t k, float v) {
        p.W[static_cast<size_t>(tk * 16u + k) * p.N + tn * 16u + n] = v;
      };
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t r01 = 0u, r23 = 0u, r45 = 0u, r67 = 0u;
        const auto addr = trellis::make_stq_lane_addr<R>(lane);
        trellis::stq_decode_tile_h2<R>(words, addr, r01, r23, r45, r67);
        const uint32_t g = lane >> 2u, k0 = (lane & 3u) * 2u;
        set(g, k0, lo(r01));
        set(g, k0 + 1u, hi(r01));
        set(g + 8u, k0, lo(r45));
        set(g + 8u, k0 + 1u, hi(r45));
        set(g, k0 + 8u, lo(r23));
        set(g, k0 + 9u, hi(r23));
        set(g + 8u, k0 + 8u, lo(r67));
        set(g + 8u, k0 + 9u, hi(r67));
      }
    }
  }
}

enum class Kind { Normal, Spike, Small, Extreme };

inline void fill_inputs(Problem& p, Kind kind, SplitMix64& rng) {
  p.suh.resize(p.K);
  p.svh.resize(p.N);
  for (auto& s : p.suh) s = f16r((rng.next_f32() < 0.0f ? -1.0f : 1.0f) * rng.next_f32(0.5f, 1.5f));
  for (auto& s : p.svh) s = f16r((rng.next_f32() < 0.0f ? -1.0f : 1.0f) * rng.next_f32(0.5f, 1.5f));
  p.x.resize(static_cast<size_t>(MT) * p.K);
  for (uint32_t t = 0u; t < MT; ++t) {
    for (uint32_t k = 0u; k < p.K; ++k) {
      float v = rng.next_f32(-2.0f, 2.0f);
      if (kind == Kind::Spike) v = (k % 61u == 7u) ? 40.0f * v : 0.05f * v;
      if (kind == Kind::Small) v *= 1e-5f;
      // Extreme: every chunk's first 128-col block carries same-sign |x * suh| >= 4e36 (sum >= 5e38).
      if (kind == Kind::Extreme && (k % smv2::CHUNK_K) < 128u) {
        v = (p.suh[k] < 0.0f ? -1e37f : 1e37f) * rng.next_f32(0.8f, 1.0f);
      }
      p.x[static_cast<size_t>(t) * p.K + k] = v;
    }
  }
}

// Per-unit MMA accumulators cc[u][t][n] and unit scales sc[u][t] for one emulated kernel mode. A unit
// is a 512-col chunk for v1 (shared chunk scale) and one 16-row K-tile for v2 (per-tile exponent).
struct ChunkData {
  int mode = MODE_V1;
  uint32_t nu = 0u;   // units
  uint32_t upc = 1u;  // units per 512-col chunk
  uint32_t N = NC;
  std::vector<float> cc;
  std::vector<float> sc;
  float cc_at(uint32_t u, uint32_t t, uint32_t n) const {
    return cc[(static_cast<size_t>(u) * MT + t) * N + n];
  }
};

// v2 operand quantization: mode 1 = (hi, lo * 2^11) via `split_hilo_lift` (l is the lifted plane).
inline void quantize(int mode, float v, float& h, float& l) {
  if (mode == smv2::MODE_SINGLE) {
    h = f16r(v);
    l = 0.0f;
    return;
  }
  uint16_t hu = 0u, lu = 0u;
  smv2::split_hilo_lift(v, hu, lu);
  h = trellis::f16_u16_to_f32_host(hu);
  l = trellis::f16_u16_to_f32_host(lu);
}

// v1 operand prep of token t, chunk u (mirrors `load_xprep_smallm_chunk`, unlifted hi / lo split).
inline void prep_chunk_v1(const Problem& p, uint32_t t, uint32_t u, float* hi, float* lo, float& sc,
                          uint32_t& ncols) {
  const uint32_t hb0 = u * smv2::CHUNK_HBLK;
  const uint32_t hb_cnt = std::min(smv2::CHUNK_HBLK, (p.K >> 7u) - hb0);
  ncols = hb_cnt * 128u;
  float v[smv2::CHUNK_K], r[smv2::CHUNK_K];
  const float* xr = p.x.data() + static_cast<size_t>(t) * p.K + hb0 * 128u;
  for (uint32_t j = 0u; j < ncols; ++j) v[j] = xr[j] * p.suh[hb0 * 128u + j];
  float max_a = 0.0f;
  for (uint32_t b = 0u; b < hb_cnt; ++b) trellis::stq_h128_cpu_sim(v + b * 128u, r + b * 128u);
  for (uint32_t j = 0u; j < ncols; ++j) max_a = std::fmax(max_a, std::fabs(r[j]));
  const bool nz = (max_a > 0.0f) && std::isfinite(max_a);
  sc = nz ? (max_a * (1.0f / 1024.0f)) : 0.0f;
  const float inv = nz ? (1024.0f / max_a) : 0.0f;
  for (uint32_t j = 0u; j < ncols; ++j) {
    uint16_t hu = 0u, lu = 0u;
    trellis::f32_split_f16_hilo(r[j] * inv, hu, lu);
    hi[j] = trellis::f16_u16_to_f32_host(hu);
    lo[j] = trellis::f16_u16_to_f32_host(lu);
  }
}

// v2 operand prep of token t, H128 block b (mirrors `load_x_xf`): (v, e) = xf_mul_f32(x, suh), xf H128,
// then per 16-row K-tile sc[tile] = tile_scale_exp(max e) and operands scale_to(v, e, sc[tile]).
inline void prep_block_v2(const Problem& p, int mode, uint32_t t, uint32_t b, float* hi, float* lo,
                          float* sc) {
  const float* xr = p.x.data() + static_cast<size_t>(t) * p.K + b * 128u;
  const float* sr = p.suh.data() + b * 128u;
  float v[128], e[128];
  for (uint32_t j = 0u; j < 128u; ++j) smv2::xf_mul_f32(xr[j], sr[j], v[j], e[j]);
  smv2::xf_h128_cpu_sim(v, e);
  for (uint32_t tl = 0u; tl < smv2::HBLK_TILES; ++tl) {
    float em = smv2::EXP_ZERO;
    for (uint32_t j = tl * 16u; j < tl * 16u + 16u; ++j) em = smv2::exp_max(em, e[j]);
    sc[tl] = smv2::tile_scale_exp(em);
    const bool live = (sc[tl] > smv2::EXP_ZERO);
    for (uint32_t j = tl * 16u; j < tl * 16u + 16u; ++j) {
      quantize(mode, live ? smv2::scale_to(v[j], e[j], sc[tl]) : 0.0f, hi[j], lo[j]);
    }
  }
}

// Rows t >= m_active model warps >= m_cnt: zero operands and sc = 0 (v1) / EXP_ZERO (v2 exponent).
// Every token row is computed independently (no cross-token state, as on the device). Per-tile MMA = sequential FP32 FMA (mode 1: hi into cc, lo * 2^11 into its
// own lc, cc + lc * 2^-11). `max_operand` tracks |hi + lo| in operand units (lo unlifted).
inline ChunkData compute_chunks(const Problem& p, int mode, float* max_operand = nullptr,
                                uint32_t m_active = MT) {
  const bool v1 = (mode == MODE_V1);
  ChunkData cd;
  cd.mode = mode;
  cd.N = p.N;
  cd.upc = v1 ? 1u : smv2::CHUNK_TILES;
  cd.nu = v1 ? smv2::num_chunks(p.K) : (p.K / smv2::TILE_K);
  cd.cc.assign(static_cast<size_t>(cd.nu) * MT * p.N, 0.0f);
  cd.sc.assign(static_cast<size_t>(cd.nu) * MT, v1 ? 0.0f : smv2::EXP_ZERO);
  const float lo_scale = v1 ? 1.0f : smv2::LO_UNLIFT;
  auto mma_unit = [&](uint32_t u, uint32_t t, size_t k_base, const float* h, const float* l,
                      uint32_t ncols) {
    for (uint32_t n = 0u; n < p.N; ++n) {
      float cc = 0.0f;
      for (uint32_t tile = 0u; tile < ncols / 16u; ++tile) {
        const float* w = p.W.data() + (k_base + tile * 16u) * p.N + n;
        float lc = 0.0f;
        for (uint32_t k = 0u; k < 16u; ++k) cc = std::fma(w[k * p.N], h[tile * 16u + k], cc);
        for (uint32_t k = 0u; k < 16u && mode != smv2::MODE_SINGLE; ++k) {
          if (mode == MODE_V1)
            cc = std::fma(w[k * p.N], l[tile * 16u + k], cc);
          else
            lc = std::fma(w[k * p.N], l[tile * 16u + k], lc);
        }
        cc += lc * smv2::LO_UNLIFT;  // lc = 0 for v1 / mode 2
      }
      cd.cc[(static_cast<size_t>(u) * MT + t) * p.N + n] = cc;
    }
  };
  auto track = [&](const float* h, const float* l, uint32_t ncols) {
    if (max_operand == nullptr) return;
    for (uint32_t j = 0u; j < ncols; ++j) {
      const float a = std::fabs(h[j] + l[j] * lo_scale);
      *max_operand = std::isfinite(a) ? std::fmax(*max_operand, a) : INFINITY;
    }
  };
  if (v1) {
    float hi[smv2::CHUNK_K], lo[smv2::CHUNK_K];
    for (uint32_t t = 0u; t < m_active; ++t) {
      for (uint32_t u = 0u; u < cd.nu; ++u) {
        uint32_t ncols = 0u;
        prep_chunk_v1(p, t, u, hi, lo, cd.sc[u * MT + t], ncols);
        track(hi, lo, ncols);
        mma_unit(u, t, static_cast<size_t>(u) * smv2::CHUNK_K, hi, lo, ncols);
      }
    }
    return cd;
  }
  const uint32_t nch = smv2::num_chunks(p.K);
  std::vector<float> hi(MT * smv2::CHUNK_K), lo(hi.size()), sc(MT * smv2::CHUNK_TILES);
  for (uint32_t c = 0u; c < nch; ++c) {
    const uint32_t hb0 = c * smv2::CHUNK_HBLK;
    const uint32_t hb_cnt = std::min(smv2::CHUNK_HBLK, (p.K >> 7u) - hb0);
    for (uint32_t t = 0u; t < m_active; ++t) {
      for (uint32_t bi = 0u; bi < hb_cnt; ++bi) {
        const size_t o = static_cast<size_t>(t) * smv2::CHUNK_K + bi * 128u;
        prep_block_v2(p, mode, t, hb0 + bi, &hi[o], &lo[o], &sc[t * smv2::CHUNK_TILES + bi * 8u]);
        track(&hi[o], &lo[o], 128u);
      }
      for (uint32_t tl = 0u; tl < hb_cnt * smv2::HBLK_TILES; ++tl) {
        const uint32_t u = c * smv2::CHUNK_TILES + tl;
        const size_t o = static_cast<size_t>(t) * smv2::CHUNK_K + tl * 16u;
        cd.sc[u * MT + t] = sc[t * smv2::CHUNK_TILES + tl];
        mma_unit(u, t, static_cast<size_t>(u) * smv2::TILE_K, &hi[o], &lo[o], 16u);
      }
    }
  }
  return cd;
}

// Split partial for (t, n): v1 folds cc * sc; v2 folds every K-tile partial (cc, sc) into the normalized
// (v, e) accumulator with `smv2::xf_fold` (as `mma_chunk_v2`).
struct Partial {
  float tot = 0.0f;
  float e = smv2::EXP_ZERO;
};

inline Partial split_partial(const ChunkData& cd, uint32_t K, uint32_t sk, uint32_t s, uint32_t t,
                             uint32_t n) {
  const uint32_t cps = smv2::chunks_per_split(K, sk);
  const uint32_t u_end = std::min((s * cps + cps) * cd.upc, cd.nu);
  Partial r;
  for (uint32_t u = s * cps * cd.upc; u < u_end; ++u) {
    if (cd.mode == MODE_V1) {
      r.tot = std::fma(cd.cc_at(u, t, n), cd.sc[u * MT + t], r.tot);
    } else {
      smv2::xf_fold(r.tot, r.e, cd.cc_at(u, t, n), cd.sc[u * MT + t]);
    }
  }
  return r;
}

// Accumulator handed to the epilogue: v1 = raw sum (ex unused, EXP_ZERO), v2 = (v, e) per entry.
struct Acc {
  std::vector<float> acc;  // [MT][N]
  std::vector<float> ex;   // [MT][N]
};

// Fixed-order split reduction (`finish_split_v2`): `xf_fold` splits 0..sk-1 ascending. v1 runs at
// split_k = 1 only.
inline Acc reduce_fixed_order(const ChunkData& cd, uint32_t K, uint32_t sk) {
  Acc a;
  a.acc.assign(static_cast<size_t>(MT) * cd.N, 0.0f);
  a.ex.assign(static_cast<size_t>(MT) * cd.N, smv2::EXP_ZERO);
  for (uint32_t t = 0u; t < MT; ++t) {
    for (uint32_t n = 0u; n < cd.N; ++n) {
      const size_t i = static_cast<size_t>(t) * cd.N + n;
      if (sk <= 1u) {
        const Partial pt = split_partial(cd, K, 1u, 0u, t, n);
        a.acc[i] = pt.tot;
        a.ex[i] = (cd.mode == MODE_V1) ? smv2::EXP_ZERO : pt.e;
        continue;
      }
      for (uint32_t s = 0u; s < sk; ++s) {
        const Partial pt = split_partial(cd, K, sk, s, t, n);
        smv2::xf_fold(a.acc[i], a.ex[i], pt.tot, pt.e);
      }
    }
  }
  return a;
}

// Epilogue per 128-col block: v1 = svh * H128(4096 * acc); v2 = xf H128 on the row's 128 (v, e) entries,
// then out_value(v, svh, e) per entry (`out_row_h128_svh`).
inline void finish_output(const Problem& p, int mode, const Acc& a, std::vector<float>& y) {
  y.assign(static_cast<size_t>(MT) * p.N, 0.0f);
  for (uint32_t t = 0u; t < MT; ++t) {
    for (uint32_t b = 0u; b < p.N / NC; ++b) {
      float s_out[NC], o[NC];
      const size_t base = static_cast<size_t>(t) * p.N + b * NC;
      for (uint32_t n = 0u; n < NC; ++n) {
        s_out[n] = a.acc[base + n];
        o[n] = a.ex[base + n];
      }
      if (mode == MODE_V1) {
        for (uint32_t n = 0u; n < NC; ++n) s_out[n] *= 4096.0f;
        trellis::stq_h128_cpu_sim(s_out, o);
        for (uint32_t n = 0u; n < NC; ++n) y[base + n] = o[n] * p.svh[b * NC + n];
        continue;
      }
      smv2::xf_h128_cpu_sim(s_out, o);
      for (uint32_t n = 0u; n < NC; ++n)
        y[base + n] = smv2::out_value(s_out[n], p.svh[b * NC + n], o[n]);
    }
  }
}

inline std::vector<float> run_kernel_model(const Problem& p, const ChunkData& cd, uint32_t sk) {
  std::vector<float> y;
  finish_output(p, cd.mode, reduce_fixed_order(cd, p.K, sk), y);
  return y;
}

inline void fwht128(double* v) {
  for (uint32_t h = 1u; h < 128u; h <<= 1u) {
    for (uint32_t i = 0u; i < 128u; i += 2u * h) {
      for (uint32_t j = i; j < i + h; ++j) {
        const double a = v[j], b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  for (uint32_t j = 0u; j < 128u; ++j) v[j] *= 1.0 / std::sqrt(128.0);
}

// FP64 oracle: y = svh * H128(4096 * W^T H128(x * suh)); `pre` = W^T H128(x * suh) (accumulator domain).
inline void oracle(const Problem& p, std::vector<double>& y, std::vector<double>& pre) {
  y.assign(static_cast<size_t>(MT) * p.N, 0.0);
  pre.assign(static_cast<size_t>(MT) * p.N, 0.0);
  std::vector<double> h(p.K);
  for (uint32_t t = 0u; t < MT; ++t) {
    for (uint32_t k = 0u; k < p.K; ++k)
      h[k] = static_cast<double>(p.x[static_cast<size_t>(t) * p.K + k]) * p.suh[k];
    for (uint32_t b = 0u; b < p.K / 128u; ++b) fwht128(h.data() + b * 128u);
    for (uint32_t b = 0u; b < p.N / NC; ++b) {
      double s[NC];
      for (uint32_t n = 0u; n < NC; ++n) {
        const uint32_t col = b * NC + n;
        double a = 0.0;
        for (uint32_t k = 0u; k < p.K; ++k)
          a += static_cast<double>(p.W[static_cast<size_t>(k) * p.N + col]) * h[k];
        pre[static_cast<size_t>(t) * p.N + col] = a;
        s[n] = 4096.0 * a;
      }
      fwht128(s);
      for (uint32_t n = 0u; n < NC; ++n)
        y[static_cast<size_t>(t) * p.N + b * NC + n] = s[n] * p.svh[b * NC + n];
    }
  }
}

// Relative L2 over the first `m` token rows of an [MT][n_cols] tensor.
template <typename T>
inline double rel_l2(const std::vector<T>& got, const std::vector<double>& ref, uint32_t m,
                     uint32_t n_cols = NC) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0u; i < static_cast<size_t>(m) * n_cols; ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// 2^e for a scale exponent (0 for EXP_ZERO, NaN propagates).
inline double pow2_exp(float e) {
  if (e != e) return std::numeric_limits<double>::quiet_NaN();
  return (e == smv2::EXP_ZERO) ? 0.0 : std::ldexp(1.0, static_cast<int>(e));
}

// v2 accumulator mapped back to the FP64 `pre` domain: acc[i] * 2^ex[i].
inline std::vector<double> acc_pre_domain(const Acc& a) {
  std::vector<double> out(a.acc.size());
  for (size_t i = 0u; i < a.acc.size(); ++i)
    out[i] = static_cast<double>(a.acc[i]) * pow2_exp(a.ex[i]);
  return out;
}
#include "test_smallm_v2_mtp_ref_part2.h"
