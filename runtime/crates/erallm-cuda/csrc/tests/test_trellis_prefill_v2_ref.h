// 0-GPU CPU verification for the Wave 2B STQ-MMA prefill v2 kernel (trellis_mma_prefill_v2.cu):
//   A. XOR-swizzle + ldmatrix.x4 address mapping == direct row-major A fragments (all lanes,
//      4 M-tiles, k_sub 0/1) and conflict-free 8-lane ldmatrix phases.
//   B. cp.async trellis stage layout (16B and 4B loaders) == direct global trellis reads, 9 rates.
//   C. Full 64x128 tile emulation: v2 FP32-acc bit-identical to v1; v2 FP16-acc (K=32 fold) vs
//      FP64 oracle across 9 rates, K=512/2048, normal/spike/small/tiny/zero rows, partial tile_len.
//   D. FP16-acc overflow proof: |w_unscaled| < 2^-10 for all 9 rates and worst-case |A| = 65504.
// FP16-acc model: D_h = fp16_rn(fp32(C_h) + fp32 FMA chain over k) per mma.m16n8k16 (hardware
// internal accumulation order/width is not specified by PTX; quiet 4090 ABBA remains the gate).
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "trellis_mma_prefill_v2.cuh"
#include "test_qsa_gdn_ref.h"
#include "test_wave2_failfast_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
// clang-format on

namespace pv2_test {

using erallm_test::SplitMix64;
using trellis::f16_u16_to_f32_host;
using trellis::f32_to_f16_u16_host;
namespace pv2 = trellis::pv2;

inline uint32_t pack_h2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

#define PV2_REQUIRE(cond)                                                    \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

// CPU model of `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (see header note).
inline void cpu_mma_f16acc_warp(const uint32_t a[32][4], const uint32_t b[32][2],
                                uint32_t c[32][2]) {
  float cf[32][4];
  for (uint32_t l = 0u; l < 32u; ++l) {
    cf[l][0] = f16_u16_to_f32_host(static_cast<uint16_t>(c[l][0] & 0xFFFFu));
    cf[l][1] = f16_u16_to_f32_host(static_cast<uint16_t>(c[l][0] >> 16u));
    cf[l][2] = f16_u16_to_f32_host(static_cast<uint16_t>(c[l][1] & 0xFFFFu));
    cf[l][3] = f16_u16_to_f32_host(static_cast<uint16_t>(c[l][1] >> 16u));
  }
  trellis::cpu_mma_m16n8k16_warp(a, b, cf);
  for (uint32_t l = 0u; l < 32u; ++l) {
    c[l][0] = pack_h2(f32_to_f16_u16_host(cf[l][0]), f32_to_f16_u16_host(cf[l][1]));
    c[l][1] = pack_h2(f32_to_f16_u16_host(cf[l][2]), f32_to_f16_u16_host(cf[l][3]));
  }
}

// Emulate the 256-thread cp.async A loader for stage ks into a swizzled stage buffer.
inline void load_a_stage(const std::vector<uint16_t>& A, uint32_t K, uint32_t tile_len, uint32_t ks,
                         uint16_t* sA) {
  for (uint32_t tid = 0u; tid < pv2::THREADS; ++tid) {
    const uint32_t r = pv2::a_load_row(tid);
    const uint32_t c = pv2::a_load_chunk(tid);
    const uint32_t dst = pv2::a_smem_off_halves(r, c);
    for (uint32_t e = 0u; e < 8u; ++e) {
      sA[dst + e] =
          (r < tile_len) ? A[static_cast<size_t>(r) * K + ks * pv2::TILE_K + c * 8u + e] : 0u;
    }
  }
}

// Emulate ldmatrix.x4: lane L reg i <- row-address of lane 8i + L/4, 4-byte word (L & 3).
inline void ldmatrix_emul(const uint16_t* sA, uint32_t m, uint32_t k_sub, uint32_t regs[32][4]) {
  for (uint32_t L = 0u; L < 32u; ++L) {
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t src = 8u * i + (L >> 2u);
      const uint32_t off =
          pv2::a_smem_off_halves(pv2::ldm_row(m, src), pv2::ldm_chunk(k_sub, src)) + (L & 3u) * 2u;
      regs[L][i] = pack_h2(sA[off], sA[off + 1u]);
    }
  }
}

// Direct (v1-style) row-major A fragment for K-tile column base k_base.
inline void direct_a_frag(const std::vector<uint16_t>& A, uint32_t K, uint32_t tile_len, uint32_t m,
                          uint32_t k_base, uint32_t regs[32][4]) {
  for (uint32_t L = 0u; L < 32u; ++L) {
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t r = m * 16u + (L >> 2u) + (i & 1u) * 8u;
      const uint32_t k = k_base + (L & 3u) * 2u + (i >> 1u) * 8u;
      const bool ok = r < tile_len;
      const size_t o = static_cast<size_t>(r) * K + k;
      regs[L][i] = ok ? pack_h2(A[o], A[o + 1u]) : 0u;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// A. Swizzle + ldmatrix mapping
// ---------------------------------------------------------------------------------------------
inline bool test_swizzle_ldmatrix_mapping() {
  SplitMix64 rng(0x5A11ULL);
  const uint32_t K = pv2::TILE_K;
  std::vector<uint16_t> A(64u * K);
  for (auto& v : A) v = static_cast<uint16_t>(rng.next_u64() & 0x7BFFu);
  // Writer mapping is a bijection onto the 2048-half stage.
  std::vector<int> hit(pv2::A_STAGE_HALVES, 0);
  for (uint32_t tid = 0u; tid < pv2::THREADS; ++tid) {
    const uint32_t dst = pv2::a_smem_off_halves(pv2::a_load_row(tid), pv2::a_load_chunk(tid));
    PV2_REQUIRE(dst % 8u == 0u && dst + 8u <= pv2::A_STAGE_HALVES);
    for (uint32_t e = 0u; e < 8u; ++e) ++hit[dst + e];
  }
  for (int h : hit) PV2_REQUIRE(h == 1);

  for (uint32_t tl : {64u, 37u, 16u, 1u}) {
    uint16_t sA[pv2::A_STAGE_HALVES];
    load_a_stage(A, K, tl, 0u, sA);
    for (uint32_t m = 0u; m < 4u; ++m) {
      for (uint32_t ks = 0u; ks < 2u; ++ks) {
        uint32_t got[32][4], want[32][4];
        ldmatrix_emul(sA, m, ks, got);
        direct_a_frag(A, K, tl, m, ks * 16u, want);
        for (uint32_t L = 0u; L < 32u; ++L) {
          for (uint32_t i = 0u; i < 4u; ++i) PV2_REQUIRE(got[L][i] == want[L][i]);
        }
        // Each 8-lane ldmatrix phase touches 8 distinct 16B bank groups (conflict-free).
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
          uint32_t mask = 0u;
          for (uint32_t l = ph * 8u; l < ph * 8u + 8u; ++l) {
            mask |= 1u << pv2::a_bank_group(pv2::ldm_row(m, l), pv2::ldm_chunk(ks, l));
          }
          PV2_REQUIRE(mask == 0xFFu);
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// B. Trellis stage layout (all 9 rates)
// ---------------------------------------------------------------------------------------------
template <uint32_t N>
inline void load_b_stage_vec(const std::vector<uint32_t>& tr, uint32_t ks, uint32_t ot_total,
                             uint32_t n_blk, uint32_t* sB) {
  for (uint32_t q = 0u; q < pv2::b_stage_chunks<N>(); ++q) {
    const size_t src = pv2::b_chunk_src_word<N>(ks, q, ot_total, n_blk);
    for (uint32_t e = 0u; e < 4u; ++e) sB[q * 4u + e] = tr[src + e];
  }
}

template <uint32_t N>
inline bool verify_trellis_stage_rate(uint64_t seed) {
  constexpr uint32_t W = N >> 1u;
  static_assert(pv2::b_stage_chunks<N>() <= pv2::THREADS, "one 16B chunk per thread");
  static_assert(pv2::b_stage_words<N>() <= pv2::B_STAGE_WORDS_MAX, "stage fits");
  SplitMix64 rng(seed);
  const uint32_t K = 256u, ot_total = 16u;  // N_cols = 256 -> 2 column blocks
  std::vector<uint32_t> tr(static_cast<size_t>(K / 16u) * ot_total * W);
  for (auto& w : tr) w = static_cast<uint32_t>(rng.next_u64());
  for (uint32_t n_blk = 0u; n_blk < 2u; ++n_blk) {
    for (uint32_t ks = 0u; ks < K / 32u; ++ks) {
      // 16B chunk sources are 16B aligned whenever the base is (8*W*4 B = 16*RATE_N B).
      PV2_REQUIRE((pv2::b_chunk_src_word<N>(ks, 0u, ot_total, n_blk) * 4u) % 16u == 0u);
      uint32_t sB[pv2::B_STAGE_WORDS_MAX] = {}, sB4[pv2::B_STAGE_WORDS_MAX] = {};
      load_b_stage_vec<N>(tr, ks, ot_total, n_blk, sB);
      for (uint32_t w = 0u; w < pv2::b_stage_words<N>(); ++w) {
        sB4[w] = tr[pv2::b_word_src<N>(ks, w, ot_total, n_blk)];
      }
      for (uint32_t w = 0u; w < pv2::b_stage_words<N>(); ++w) PV2_REQUIRE(sB[w] == sB4[w]);
      for (uint32_t kk = 0u; kk < 2u; ++kk) {
        for (uint32_t warp = 0u; warp < 8u; ++warp) {
          const uint32_t* gp =
              tr.data() + (static_cast<size_t>(ks * 2u + kk) * ot_total + n_blk * 8u + warp) * W;
          const uint32_t* sp = sB + pv2::b_tile_word_off<N>(kk, warp);
          for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const trellis::StqLaneAddr<N> ad = trellis::make_stq_lane_addr<N>(lane);
            const trellis::U32Pair g = trellis::stq_lane_read_hoisted<N>(gp, ad);
            const trellis::U32Pair s = pv2::stq_lane_read_smem<N>(sp, ad);
            PV2_REQUIRE(g.x == s.x && g.y == s.y);
            uint32_t g0, g1, g2, g3, s0, s1, s2, s3;
            trellis::stq_decode_tile_h2<N>(gp, ad, g0, g1, g2, g3);
            pv2::stq_decode_tile_h2_smem<N>(sp, ad, s0, s1, s2, s3);
            PV2_REQUIRE(g0 == s0 && g1 == s1 && g2 == s2 && g3 == s3);
          }
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// C. Full tile emulation (v1 / v2 FP32-acc / v2 FP16-acc) + FP64 oracle
// ---------------------------------------------------------------------------------------------
enum class Mode { V1, V2F32, V2F16 };

struct TileProblem {
  uint32_t K = 0u, tile_len = 0u, ot_total = 16u, n_blk = 1u;
  std::vector<uint16_t> A;   // [64, K] FP16 row-scaled activations
  std::vector<float> sc;     // [64] row scales
  std::vector<float> svh;    // [128] FP16-rounded output sign/scale vector
  std::vector<uint32_t> tr;  // [K/16, ot_total, W] trellis
};

template <uint32_t N>
inline void decode_b_frags(const uint32_t* tile_words, bool smem, uint32_t b[32][4]) {
  for (uint32_t L = 0u; L < 32u; ++L) {
    const trellis::StqLaneAddr<N> ad = trellis::make_stq_lane_addr<N>(L);
    if (smem) {
      pv2::stq_decode_tile_h2_smem<N>(tile_words, ad, b[L][0], b[L][1], b[L][2], b[L][3]);
    } else {
      trellis::stq_decode_tile_h2<N>(tile_words, ad, b[L][0], b[L][1], b[L][2], b[L][3]);
    }
  }
}

// out: [64][128] unscaled accumulators (pre x4096, pre H128). max_h: max |FP16 accumulator| seen.
template <uint32_t N>
inline void emulate_tile(Mode mode, const TileProblem& P, std::vector<float>& out, float& max_h) {
  constexpr uint32_t W = N >> 1u;
  static float acc[4][8][32][8];
  for (auto& a : acc)
    for (auto& b : a)
      for (auto& c : b)
        for (float& v : c) v = 0.0f;
  const uint32_t m_tiles = (mode == Mode::V1) ? 4u : ((P.tile_len + 15u) >> 4u);
  max_h = 0.0f;

  auto mma_f32 = [](uint32_t a[32][4], uint32_t b0[32][2], float* c_base, uint32_t off) {
    float c[32][4];
    for (uint32_t L = 0u; L < 32u; ++L)
      for (uint32_t j = 0u; j < 4u; ++j) c[L][j] = c_base[L * 8u + off + j];
    trellis::cpu_mma_m16n8k16_warp(a, b0, c);
    for (uint32_t L = 0u; L < 32u; ++L)
      for (uint32_t j = 0u; j < 4u; ++j) c_base[L * 8u + off + j] = c[L][j];
  };

  uint16_t sA[pv2::A_STAGE_HALVES];
  uint32_t sB[pv2::B_STAGE_WORDS_MAX];
  for (uint32_t ks = 0u; ks < P.K / 32u; ++ks) {
    if (mode != Mode::V1) {
      load_a_stage(P.A, P.K, P.tile_len, ks, sA);
      load_b_stage_vec<N>(P.tr, ks, P.ot_total, P.n_blk, sB);
    }
    static uint32_t acc_h[4][8][32][4];
    for (auto& a : acc_h)
      for (auto& b : a)
        for (auto& c : b)
          for (uint32_t& v : c) v = 0u;
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
      for (uint32_t warp = 0u; warp < 8u; ++warp) {
        uint32_t b[32][4];
        if (mode == Mode::V1) {
          decode_b_frags<N>(
              P.tr.data() +
                  (static_cast<size_t>(ks * 2u + kk) * P.ot_total + P.n_blk * 8u + warp) * W,
              false, b);
        } else {
          decode_b_frags<N>(sB + pv2::b_tile_word_off<N>(kk, warp), true, b);
        }
        uint32_t bl[32][2], br[32][2];
        for (uint32_t L = 0u; L < 32u; ++L) {
          bl[L][0] = b[L][0];
          bl[L][1] = b[L][1];
          br[L][0] = b[L][2];
          br[L][1] = b[L][3];
        }
        for (uint32_t m = 0u; m < m_tiles; ++m) {
          uint32_t a[32][4];
          if (mode == Mode::V1) {
            direct_a_frag(P.A, P.K, P.tile_len, m, ks * 32u + kk * 16u, a);
          } else {
            ldmatrix_emul(sA, m, kk, a);
          }
          if (mode == Mode::V2F16) {
            uint32_t cl[32][2], cr[32][2];
            for (uint32_t L = 0u; L < 32u; ++L) {
              cl[L][0] = acc_h[m][warp][L][0];
              cl[L][1] = acc_h[m][warp][L][1];
              cr[L][0] = acc_h[m][warp][L][2];
              cr[L][1] = acc_h[m][warp][L][3];
            }
            cpu_mma_f16acc_warp(a, bl, cl);
            cpu_mma_f16acc_warp(a, br, cr);
            for (uint32_t L = 0u; L < 32u; ++L) {
              acc_h[m][warp][L][0] = cl[L][0];
              acc_h[m][warp][L][1] = cl[L][1];
              acc_h[m][warp][L][2] = cr[L][0];
              acc_h[m][warp][L][3] = cr[L][1];
            }
          } else {
            mma_f32(a, bl, &acc[m][warp][0][0], 0u);
            mma_f32(a, br, &acc[m][warp][0][0], 4u);
          }
        }
      }
    }
    if (mode == Mode::V2F16) {  // fold once per K=32 stage (kernel order: lo then hi per reg)
      for (uint32_t m = 0u; m < m_tiles; ++m)
        for (uint32_t w = 0u; w < 8u; ++w)
          for (uint32_t L = 0u; L < 32u; ++L) {
            for (uint32_t r = 0u; r < 4u; ++r) {
              const float lo =
                  f16_u16_to_f32_host(static_cast<uint16_t>(acc_h[m][w][L][r] & 0xFFFFu));
              const float hi = f16_u16_to_f32_host(static_cast<uint16_t>(acc_h[m][w][L][r] >> 16u));
              max_h = std::max(max_h, std::max(std::fabs(lo), std::fabs(hi)));
              acc[m][w][L][2u * r] += lo;
              acc[m][w][L][2u * r + 1u] += hi;
            }
          }
    }
  }
  out.assign(64u * 128u, 0.0f);
  for (uint32_t m = 0u; m < m_tiles; ++m)
    for (uint32_t w = 0u; w < 8u; ++w)
      for (uint32_t L = 0u; L < 32u; ++L) {
        const uint32_t r0 = m * 16u + (L >> 2u), c0 = w * 16u + (L & 3u) * 2u;
        const float* v = acc[m][w][L];
        const uint32_t rr[8] = {r0, r0, r0 + 8u, r0 + 8u, r0, r0, r0 + 8u, r0 + 8u};
        const uint32_t cc[8] = {c0, c0 + 1u, c0, c0 + 1u, c0 + 8u, c0 + 9u, c0 + 8u, c0 + 9u};
        for (uint32_t j = 0u; j < 8u; ++j) {
          if (rr[j] < P.tile_len) out[rr[j] * 128u + cc[j]] = v[j];
        }
      }
}

// Independent FP64 oracle: scalar codeword decode (stq_lane_read + stq_decode_unscaled_f32).
template <uint32_t N>
inline void oracle_tile(const TileProblem& P, std::vector<double>& out) {
  constexpr uint32_t W = N >> 1u;
  std::vector<float> Wd(static_cast<size_t>(P.K) * 128u);
  for (uint32_t tk = 0u; tk < P.K / 16u; ++tk) {
    for (uint32_t warp = 0u; warp < 8u; ++warp) {
      const uint32_t* tw =
          P.tr.data() + (static_cast<size_t>(tk) * P.ot_total + P.n_blk * 8u + warp) * W;
      for (uint32_t g = 0u; g < 32u; ++g) {
        const trellis::U32Pair bits = trellis::stq_lane_read<N>(tw, g);
        const uint32_t cw[8] = {trellis::stq_word_at<trellis::stq_lane_sh(N, 0u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 1u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 2u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 3u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 4u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 5u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 6u)>(bits),
                                trellis::stq_word_at<trellis::stq_lane_sh(N, 7u)>(bits)};
        const uint32_t k0 = tk * 16u + (g & 3u) * 2u, n0 = warp * 16u + (g >> 2u);
        const uint32_t kk[8] = {k0, k0 + 1u, k0 + 8u, k0 + 9u, k0, k0 + 1u, k0 + 8u, k0 + 9u};
        const uint32_t nn[8] = {n0, n0, n0, n0, n0 + 8u, n0 + 8u, n0 + 8u, n0 + 8u};
        for (uint32_t j = 0u; j < 8u; ++j) {
          Wd[static_cast<size_t>(kk[j]) * 128u + nn[j]] =
              trellis::stq_decode_unscaled_f32<N>(cw[j]);
        }
      }
    }
  }
  out.assign(64u * 128u, 0.0);
  for (uint32_t r = 0u; r < P.tile_len; ++r) {
    for (uint32_t k = 0u; k < P.K; ++k) {
      const double a = f16_u16_to_f32_host(P.A[static_cast<size_t>(r) * P.K + k]);
      if (a == 0.0) continue;
      const float* wr = &Wd[static_cast<size_t>(k) * 128u];
      for (uint32_t c = 0u; c < 128u; ++c) out[r * 128u + c] += a * static_cast<double>(wr[c]);
    }
  }
}

enum class Act { Normal, Spike, Small, Tiny, Zero };
inline const char* act_name(Act a) {
  switch (a) {
    case Act::Normal:
      return "normal";
    case Act::Spike:
      return "spike";
    case Act::Small:
      return "small1e-5";
    case Act::Tiny:
      return "tiny1e-7";
    default:
      return "zero";
  }
}

// Rotated-domain row r -> v1 prep row scaling: sc = max(1e-6, ||r|| * 4 sqrt(K) / 32768), A = fp16(r / sc).
inline void make_problem(TileProblem& P, uint32_t N, uint32_t K, uint32_t tile_len, Act act,
                         uint64_t seed) {
  SplitMix64 rng(seed);
  P.K = K;
  P.tile_len = tile_len;
  P.A.assign(64u * K, 0u);
  P.sc.assign(64u, 1e-6f);
  P.svh.resize(128u);
  for (uint32_t c = 0u; c < 128u; ++c) {
    P.svh[c] = f16_u16_to_f32_host(f32_to_f16_u16_host(rng.next_f32(-2.0f, 2.0f)));
  }
  P.tr.resize(static_cast<size_t>(K / 16u) * P.ot_total * (N >> 1u));
  for (auto& w : P.tr) w = static_cast<uint32_t>(rng.next_u64());
  std::vector<float> r(K);
  for (uint32_t row = 0u; row < tile_len; ++row) {
    double n2 = 0.0;
    for (uint32_t k = 0u; k < K; ++k) {
      r[k] = (act == Act::Zero) ? 0.0f : rng.next_f32(-1.0f, 1.0f);
      if (act == Act::Spike && k < 128u)
        r[k] = (rng.next_u64() & 1u) ? 64.0f : -64.0f;  // outlier block
      n2 += static_cast<double>(r[k]) * r[k];
    }
    const double target = (act == Act::Small) ? 1e-5 : (act == Act::Tiny) ? 1e-7 : 0.0;
    if (target > 0.0 && n2 > 0.0) {
      const float f = static_cast<float>(target / std::sqrt(n2));
      for (float& v : r) v *= f;
      n2 = target * target;
    }
    const float sc = std::max(1e-6f, static_cast<float>(std::sqrt(n2)) *
                                         (4.0f * std::sqrt(static_cast<float>(K))) / 32768.0f);
    P.sc[row] = sc;
    for (uint32_t k = 0u; k < K; ++k)
      P.A[static_cast<size_t>(row) * K + k] = f32_to_f16_u16_host(r[k] * (1.0f / sc));
  }
}

// Exact FP64 normalized H128 butterfly matching `stq_h128_warp` / `stq_h128_cpu_sim` indexing.
inline void h128_f64_ref(const double in128[128], double out128[128]) {
  constexpr double INV_SQRT128 = 0.08838834764831844055;  // 1 / sqrt(128)
  double v[4][32];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    v[0][lane] = in128[lane];
    v[1][lane] = in128[lane + 32u];
    v[2][lane] = in128[lane + 64u];
    v[3][lane] = in128[lane + 96u];
  }
  for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
    double nxt[4][32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t peer = lane ^ bit;
      const bool lower = (lane & bit) == 0u;
      for (int k = 0; k < 4; ++k) {
        nxt[k][lane] = lower ? (v[k][lane] + v[k][peer]) : (v[k][peer] - v[k][lane]);
      }
    }
    std::memcpy(v, nxt, sizeof(v));
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const double s0 = v[0][lane] + v[1][lane];
    const double s1 = v[0][lane] - v[1][lane];
    const double s2 = v[2][lane] + v[3][lane];
    const double s3 = v[2][lane] - v[3][lane];
    out128[lane] = (s0 + s2) * INV_SQRT128;
    out128[lane + 32u] = (s1 + s3) * INV_SQRT128;
    out128[lane + 64u] = (s0 - s2) * INV_SQRT128;
    out128[lane + 96u] = (s1 - s3) * INV_SQRT128;
  }
}

struct ErrStat {
  double max_abs = 0.0, rel_l2 = 0.0;  // pre-H128 accumulator-domain error
  double y_abs = 0.0, y_rel_l2 = 0.0;  // post-H128 + svh + 4096*sc output-domain error
};

inline ErrStat err_vs(const std::vector<float>& got, const std::vector<double>& ref,
                      const TileProblem& P) {
  ErrStat e;
  double num = 0.0, den = 0.0, y_num = 0.0, y_den = 0.0;
  for (uint32_t r = 0u; r < P.tile_len; ++r) {
    float h_got[128];
    double h_ref[128];
    trellis::stq_h128_cpu_sim(&got[r * 128u], h_got);
    h128_f64_ref(&ref[r * 128u], h_ref);
    const float fac_f = P.sc[r] * 4096.0f;
    const double fac_d = static_cast<double>(P.sc[r]) * 4096.0;
    for (uint32_t c = 0u; c < 128u; ++c) {
      const double d = static_cast<double>(got[r * 128u + c]) - ref[r * 128u + c];
      e.max_abs = std::max(e.max_abs, std::fabs(d));
      num += d * d;
      den += ref[r * 128u + c] * ref[r * 128u + c];
      const double yg = static_cast<double>(h_got[c] * P.svh[c] * fac_f);
      const double yr = h_ref[c] * static_cast<double>(P.svh[c]) * fac_d;
      const double yd = yg - yr;
      e.y_abs = std::max(e.y_abs, std::fabs(yd));
      y_num += yd * yd;
      y_den += yr * yr;
    }
  }
  e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
  e.y_rel_l2 = (y_den > 0.0) ? std::sqrt(y_num / y_den) : std::sqrt(y_num);
  return e;
}

struct RateReport {
  double f16_rel_normal = 0.0, f16_rel_spike = 0.0, f16_rel_small = 0.0, f16_rel_tiny = 0.0;
  double f16_maxabs = 0.0, f16_vs_f32_rel = 0.0, f32_rel = 0.0, max_h = 0.0, tiny_y_abs = 0.0;
};

template <uint32_t N>
inline bool run_tile_case(uint32_t K, uint32_t tile_len, Act act, uint64_t seed, RateReport& rep) {
  TileProblem P;
  make_problem(P, N, K, tile_len, act, seed);
  std::vector<float> o_v1, o_f32, o_f16;
  std::vector<double> ref;
  float mh = 0.0f, dummy = 0.0f;
  emulate_tile<N>(Mode::V1, P, o_v1, dummy);
  emulate_tile<N>(Mode::V2F32, P, o_f32, dummy);
  emulate_tile<N>(Mode::V2F16, P, o_f16, mh);
  oracle_tile<N>(P, ref);
  // v2 FP32-acc must be bit-identical to v1 (same MMA sequence, only the data path changed).
  for (uint32_t i = 0u; i < tile_len * 128u; ++i) {
    PV2_REQUIRE(std::memcmp(&o_v1[i], &o_f32[i], sizeof(float)) == 0);
    PV2_REQUIRE(std::isfinite(o_f16[i]));
  }
  PV2_REQUIRE(mh < 65504.0f);
  if (act == Act::Zero) {
    for (uint32_t i = 0u; i < tile_len * 128u; ++i)
      PV2_REQUIRE(o_f16[i] == 0.0f && o_f32[i] == 0.0f);
    return true;
  }
  const ErrStat e32 = err_vs(o_f32, ref, P);
  const ErrStat e16 = err_vs(o_f16, ref, P);
  std::vector<double> f32d(o_f32.begin(), o_f32.end());
  const ErrStat e16v32 = err_vs(o_f16, f32d, P);
  PV2_REQUIRE(e32.rel_l2 < 1e-5 && e32.y_rel_l2 < 1e-5);
  rep.f32_rel = std::max(rep.f32_rel, e32.y_rel_l2);
  rep.max_h = std::max(rep.max_h, static_cast<double>(mh));
  if (act == Act::Tiny) {
    // FP16 accumulator hits subnormals (|partial| < 6.1e-5): relative error grows, but the
    // post-H128+svh output-domain error (sc floored at 1e-6) stays far below 1e-6.
    PV2_REQUIRE(e16.rel_l2 < 5e-2 && e16.y_abs < 1e-6);
    rep.f16_rel_tiny = std::max(rep.f16_rel_tiny, e16.y_rel_l2);
    rep.tiny_y_abs = std::max(rep.tiny_y_abs, e16.y_abs);
    return true;
  }
  PV2_REQUIRE(e16.rel_l2 < 2e-3 && e16.y_rel_l2 < 2e-3);
  PV2_REQUIRE(e16v32.rel_l2 < 2e-3 && e16v32.y_rel_l2 < 2e-3);
  double ref_max = 0.0;
  for (uint32_t i = 0u; i < tile_len * 128u; ++i) ref_max = std::max(ref_max, std::fabs(ref[i]));
  PV2_REQUIRE(e16.max_abs <= 1e-2 * ref_max);
  double& slot = (act == Act::Normal)  ? rep.f16_rel_normal
                 : (act == Act::Spike) ? rep.f16_rel_spike
                                       : rep.f16_rel_small;
  slot = std::max(slot, e16.y_rel_l2);
  rep.f16_maxabs = std::max(rep.f16_maxabs, e16.max_abs / std::max(ref_max, 1e-30));
  rep.f16_vs_f32_rel = std::max(rep.f16_vs_f32_rel, e16v32.y_rel_l2);
  return true;
}

template <uint32_t N>
inline bool verify_tile_rate(uint64_t seed, RateReport& rep) {
  for (Act a : {Act::Normal, Act::Spike, Act::Small, Act::Tiny}) {
    if (!run_tile_case<N>(2048u, 64u, a, seed + 11u * static_cast<uint64_t>(a), rep)) return false;
  }
  for (Act a : {Act::Normal, Act::Spike, Act::Small, Act::Tiny, Act::Zero}) {
    if (!run_tile_case<N>(512u, 64u, a, seed + 101u + static_cast<uint64_t>(a), rep)) return false;
  }
  for (uint32_t tl : {1u, 7u, 16u, 17u, 33u, 49u, 64u}) {
    if (!run_tile_case<N>(512u, tl, Act::Normal, seed + 1000u + tl, rep)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// D. FP16-acc overflow proof: sum over one K=32 stage <= 32 * 65504 * max|w| < 65504.
// ---------------------------------------------------------------------------------------------
template <uint32_t N>
inline bool verify_f16acc_overflow_bound() {
  const float wmax = pv2::stq_unscaled_abs_bound(N);
  PV2_REQUIRE(wmax < 0.0009765625f);  // 2^-10
  PV2_REQUIRE(32.0 * 65504.0 * static_cast<double>(wmax) < 2048.0);
  // Worst-case emulation: |A| = 65504 with A sign = sign(w) for column 0 (max |partial|).
  TileProblem P;
  make_problem(P, N, 128u, 16u, Act::Normal, 0xF16ULL + N);
  for (uint32_t r = 0u; r < 16u; ++r) {
    for (uint32_t k = 0u; k < 128u; ++k) {
      const uint32_t tk = k / 16u, kl = k % 16u;
      const uint32_t* tw =
          P.tr.data() + (static_cast<size_t>(tk) * P.ot_total + P.n_blk * 8u) * (N >> 1u);
      uint32_t b[32][4];
      decode_b_frags<N>(tw, false, b);
      // column 0 lives in lane g = tg (gid = 0): k-local 2tg,2tg+1 in b01, 2tg+8,+9 in b23.
      const uint32_t g = (kl & 7u) >> 1u;
      const uint32_t word = (kl < 8u) ? b[g][0] : b[g][1];
      const uint16_t h = static_cast<uint16_t>((kl & 1u) ? (word >> 16u) : (word & 0xFFFFu));
      P.A[r * 128u + k] = static_cast<uint16_t>((h & 0x8000u) | 0x7BFFu);  // +-65504
    }
  }
  std::vector<float> out;
  float mh = 0.0f;
  emulate_tile<N>(Mode::V2F16, P, out, mh);
  PV2_REQUIRE(mh < 2048.0f && std::isfinite(out[0]) && out[0] > 0.0f);
  return true;
}

template <uint32_t N>
inline bool run_rate(uint64_t seed, RateReport& rep) {
  if (!verify_trellis_stage_rate<N>(seed)) return false;
  if (!verify_f16acc_overflow_bound<N>()) return false;
  if (!verify_tile_rate<N>(seed, rep)) return false;
  std::printf(
      "  [pv2 rate %2u] f32acc_rel=%.2e | f16acc rel_l2 normal=%.2e spike=%.2e small=%.2e "
      "tiny=%.2e "
      "max_abs/ref=%.2e f16_vs_f32=%.2e max|acc_h|=%.3g tiny_y_abs=%.1e\n",
      N, rep.f32_rel, rep.f16_rel_normal, rep.f16_rel_spike, rep.f16_rel_small, rep.f16_rel_tiny,
      rep.f16_maxabs, rep.f16_vs_f32_rel, rep.max_h, rep.tiny_y_abs);
  return true;
}

inline bool test_probe_sm80_mma_caching_and_errors() {
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0, std::memory_order_relaxed);
  bool ok = true;
  int func_calls = 0, major_calls = 0;

  // 1. Transient async error from cudaFuncGetAttributes must propagate and NOT poison cache.
  int e = pv2::probe_sm80_mma_impl(
      0, cache,
      [&](int, int* m) {
        ++major_calls;
        *m = 8;
        return 0;
      },
      [&](int*, int*) {
        ++func_calls;
        return 700;
      },
      &ok);
  PV2_REQUIRE(e == 700 && cache[0].load() == 0);
  // Subsequent clean call on dev 0 succeeds and caches 1.
  e = pv2::probe_sm80_mma_impl(
      0, cache,
      [&](int, int* m) {
        ++major_calls;
        *m = 8;
        return 0;
      },
      [&](int* p, int* b) {
        ++func_calls;
        *p = 89;
        *b = 89;
        return 0;
      },
      &ok);
  PV2_REQUIRE(e == 0 && ok && cache[0].load() == 1);
  const int mc_snap = major_calls, fc_snap = func_calls;
  // Cached hit makes zero queries.
  ok = false;
  e = pv2::probe_sm80_mma_impl(
      0, cache,
      [&](int, int* m) {
        ++major_calls;
        *m = 7;
        return 0;
      },
      [&](int* p, int* b) {
        ++func_calls;
        *p = 75;
        *b = 75;
        return 0;
      },
      &ok);
  PV2_REQUIRE(e == 0 && ok && major_calls == mc_snap && func_calls == fc_snap);

  // 2. cudaDeviceGetAttribute error propagates without caching.
  e = pv2::probe_sm80_mma_impl(
      1, cache, [](int, int*) { return 101; }, [](int*, int*) { return 0; }, &ok);
  PV2_REQUIRE(e == 101 && cache[1].load() == 0);

  // 3. sm_75 PTX JIT on SM89 (major=8, ptx=75, bin=89) returns ok=false and caches 2.
  ok = true;
  e = pv2::probe_sm80_mma_impl(
      2, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int* p, int* b) {
        *p = 75;
        *b = 89;
        return 0;
      },
      &ok);
  PV2_REQUIRE(e == 0 && !ok && cache[2].load() == 2);

  // 4. SM75 device (major=7) returns ok=false without invoking func query and caches 2.
  int sm75_func_calls = 0;
  ok = true;
  e = pv2::probe_sm80_mma_impl(
      3, cache,
      [](int, int* m) {
        *m = 7;
        return 0;
      },
      [&](int*, int*) {
        ++sm75_func_calls;
        return 0;
      },
      &ok);
  PV2_REQUIRE(e == 0 && !ok && sm75_func_calls == 0 && cache[3].load() == 2);

  // 5. Device id >= 64 works without cache OOB.
  ok = false;
  e = pv2::probe_sm80_mma_impl(
      64, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int* p, int* b) {
        *p = 80;
        *b = 89;
        return 0;
      },
      &ok);
  PV2_REQUIRE(e == 0 && ok);
  return true;
}

inline bool run_all_prefill_v2_tests() {
  PV2_REQUIRE(pv2::parse_mode_value(nullptr, 2) == 0 && pv2::parse_mode_value("", 2) == 0);
  PV2_REQUIRE(pv2::parse_mode_value("0", 2) == 0 && pv2::parse_mode_value("1", 2) == 1);
  PV2_REQUIRE(pv2::parse_mode_value("2", 2) == 2 && pv2::parse_mode_value("2", 1) == -1);
  PV2_REQUIRE(pv2::parse_mode_value("3", 2) == -1 && pv2::parse_mode_value("on", 2) == -1);
  PV2_REQUIRE(pv2::parse_mode_value("12", 2) == -1 && pv2::parse_mode_value("-1", 2) == -1);
  if (!test_probe_sm80_mma_caching_and_errors()) return false;
  if (!wave2ff_test::run_all_wave2_failfast_tests()) return false;
  if (!test_swizzle_ldmatrix_mapping()) return false;
  RateReport r[9];
  return run_rate<32u>(201ULL, r[0]) && run_rate<42u>(202ULL, r[1]) &&
         run_rate<48u>(203ULL, r[2]) && run_rate<52u>(204ULL, r[3]) &&
         run_rate<56u>(205ULL, r[4]) && run_rate<64u>(206ULL, r[5]) &&
         run_rate<72u>(207ULL, r[6]) && run_rate<80u>(208ULL, r[7]) && run_rate<96u>(209ULL, r[8]);
}

#undef PV2_REQUIRE

}  // namespace pv2_test
