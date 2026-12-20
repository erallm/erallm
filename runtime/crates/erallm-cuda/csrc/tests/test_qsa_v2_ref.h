// Wave 4 QSA v2 CPU mirrors (`src/qsa_v2_kernels.cu`) vs exact oracles: ordered keys, unbounded streaming
// radix top-M + ascending emitter, tiled prefill selection, 16-query union merge + tail, masked
// sentinel-free union softmax, GQA-8 decode split-S / multi-row verify, env parser + workspace gating.
#pragma once

// clang-format off
#include "qsa_prefill_gqa.h"
#include "qsa_v2_kernels.cuh"
#include "test_qsa_gdn_ref.h"
#include "wave6_preflight.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
// clang-format on

namespace qsa_v2_test {
using namespace q4qsa2;
using erallm_test::SplitMix64;

#define V2_CHECK(cond)                                                       \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline float bf16r(float f) {
  return erallm::bf16_round_f32_host(f);
}
inline float sigm(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// ---------------------------------------------------------------------------------------------------
// 1. Ordered keys
// ---------------------------------------------------------------------------------------------------
inline bool test_ordered_keys() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float dmin = std::numeric_limits<float>::denorm_min();
  V2_CHECK(qsa_score_to_ordered_u32(qnan) == 0u && qsa_score_to_ordered_u32(-qnan) == 0u);
  V2_CHECK(qsa_score_to_ordered_u32(-inf) == 0x007FFFFFu);
  V2_CHECK(qsa_score_to_ordered_u32(0.0f) == 0x80000000u &&
           qsa_score_to_ordered_u32(-0.0f) == 0x80000000u);
  V2_CHECK(qsa_score_to_ordered_u32(inf) == 0xFF800000u);
  const float asc[] = {-inf, -FLT_MAX, -1.0f, -1e-38f, -dmin, 0.0f,
                       dmin, 1e-38f,   1.0f,  FLT_MAX, inf};
  uint32_t prev = qsa_score_to_ordered_u32(qnan);
  for (float f : asc) {
    const uint32_t k = qsa_score_to_ordered_u32(f);
    V2_CHECK(k > prev);
    prev = k;
  }
  SplitMix64 rng(4242u);
  for (int i = 0; i < 20000; ++i) {
    const float a = rng.next_f32(-3.0f, 3.0f) * std::pow(10.0f, rng.next_f32(-30.0f, 30.0f));
    const float b =
        (i % 7 == 0) ? a : rng.next_f32(-3.0f, 3.0f) * std::pow(10.0f, rng.next_f32(-30.0f, 30.0f));
    const uint32_t ka = qsa_score_to_ordered_u32(a), kb = qsa_score_to_ordered_u32(b);
    V2_CHECK((a < b) == (ka < kb) && (a == b) == (ka == kb));
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 2. Unbounded radix select: bit-for-bit mirror of `radix_select_ascending` (256 threads, 8 warps)
// ---------------------------------------------------------------------------------------------------
inline bool emu_radix_select(const float* s, uint32_t n, uint32_t pick,
                             std::vector<uint32_t>& out) {
  out.clear();
  if (pick == 0u || n == 0u) return true;
  uint32_t prefix = 0u, mask = 0u, rem = pick, n_gt = 0u;
  for (uint32_t pass = 0u; pass < 4u; ++pass) {
    const uint32_t shift = 24u - pass * 8u;
    uint32_t hist[256] = {};
    for (uint32_t i = 0u; i < n; ++i) {
      const uint32_t k = qsa_score_to_ordered_u32(s[i]);
      if ((k & mask) == prefix) ++hist[(k >> shift) & 0xFFu];
    }
    uint32_t winners = 0u, ge = 0u, np = prefix, nm = mask, nr = rem, ng = n_gt;
    for (uint32_t tid = 0u; tid < 256u; ++tid) {  // thread tid owns bucket 255 - tid (suffix scan)
      const uint32_t c = hist[255u - tid];
      ge += c;
      const uint32_t gt = ge - c;
      if (gt < rem && ge >= rem) {
        ++winners;
        np = prefix | ((255u - tid) << shift);
        nm = mask | (0xFFu << shift);
        nr = rem - gt;
        ng = n_gt + gt;
      }
    }
    V2_CHECK(winners == 1u);
    prefix = np;
    mask = nm;
    rem = nr;
    n_gt = ng;
  }
  const uint32_t thresh = prefix, eq_quota = rem;
  V2_CHECK(n_gt < pick && n_gt + eq_quota == pick && eq_quota >= 1u);
  out.assign(pick, 0xFFFFFFFFu);
  uint32_t out_cnt = 0u, eq_seen = 0u;
  for (uint32_t base = 0u; base < n && out_cnt < pick; base += 256u) {
    uint32_t eq_ball[8] = {}, take_ball[8] = {};
    bool take[256] = {};
    for (uint32_t t = 0u; t < 256u; ++t) {
      const uint32_t idx = base + t;
      const uint32_t k = (idx < n) ? qsa_score_to_ordered_u32(s[idx]) : 0u;
      if (idx < n && k == thresh) eq_ball[t >> 5u] |= 1u << (t & 31u);
    }
    uint32_t eq_tot = 0u, take_tot = 0u;
    for (uint32_t w = 0u; w < 8u; ++w)
      eq_tot += static_cast<uint32_t>(__builtin_popcount(eq_ball[w]));
    for (uint32_t t = 0u; t < 256u; ++t) {
      const uint32_t w = t >> 5u, lane = t & 31u, idx = base + t;
      const uint32_t k = (idx < n) ? qsa_score_to_ordered_u32(s[idx]) : 0u;
      uint32_t eq_before = 0u;
      for (uint32_t v = 0u; v < w; ++v)
        eq_before += static_cast<uint32_t>(__builtin_popcount(eq_ball[v]));
      const uint32_t rank =
          eq_seen + eq_before +
          static_cast<uint32_t>(__builtin_popcount(eq_ball[w] & ((1u << lane) - 1u)));
      take[t] = (idx < n) && (k > thresh || (k == thresh && rank < eq_quota));
      if (take[t]) take_ball[w] |= 1u << lane;
    }
    for (uint32_t w = 0u; w < 8u; ++w)
      take_tot += static_cast<uint32_t>(__builtin_popcount(take_ball[w]));
    for (uint32_t t = 0u; t < 256u; ++t) {
      if (!take[t]) continue;
      const uint32_t w = t >> 5u, lane = t & 31u;
      uint32_t before = 0u;
      for (uint32_t v = 0u; v < w; ++v)
        before += static_cast<uint32_t>(__builtin_popcount(take_ball[v]));
      const uint32_t slot =
          out_cnt + before +
          static_cast<uint32_t>(__builtin_popcount(take_ball[w] & ((1u << lane) - 1u)));
      V2_CHECK(slot < pick && out[slot] == 0xFFFFFFFFu);
      out[slot] = base + t;
    }
    out_cnt += take_tot;
    eq_seen += eq_tot;
  }
  V2_CHECK(out_cnt == pick);
  return true;
}

// Oracle: stable sort by ordered key descending (ties keep ascending index), first `pick`, ascending.
inline std::vector<uint32_t> oracle_topk_ascending(const float* s, uint32_t n, uint32_t pick) {
  std::vector<uint32_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0u);
  std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
    return qsa_score_to_ordered_u32(s[a]) > qsa_score_to_ordered_u32(s[b]);
  });
  idx.resize(pick);
  std::sort(idx.begin(), idx.end());
  return idx;
}

inline bool check_select_case(const std::vector<float>& s, uint32_t pick) {
  std::vector<uint32_t> got;
  V2_CHECK(emu_radix_select(s.data(), static_cast<uint32_t>(s.size()), pick, got));
  V2_CHECK(got == oracle_topk_ascending(s.data(), static_cast<uint32_t>(s.size()), pick));
  for (size_t i = 1u; i < got.size(); ++i) V2_CHECK(got[i - 1u] < got[i]);
  return true;
}

inline bool test_unbounded_radix_select() {
  SplitMix64 rng(9001u);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (uint32_t n : {1u, 255u, 256u, 257u, 4096u, 4097u, 8192u, 32768u}) {
    std::vector<float> s(n);
    for (auto& x : s) x = std::floor(rng.next_f32(0.0f, 64.0f)) * 0.25f;  // heavy ties
    for (uint32_t pick : {0u, 1u, 512u, n / 2u, n}) {
      if (pick <= n && !check_select_case(s, pick)) return false;
    }
  }
  std::vector<float> eq(8192u, 1.5f);  // all equal -> first `pick` indices
  for (uint32_t pick : {1u, 300u, 512u, 8192u})
    if (!check_select_case(eq, pick)) return false;
  std::vector<float> bnd(1024u, 0.0f);  // boundary ties straddling 256-chunks
  for (uint32_t i = 200u; i < 800u; ++i) bnd[i] = 2.0f;
  for (uint32_t i = 0u; i < 1024u; i += 97u) bnd[i] = 3.0f;
  for (uint32_t pick : {11u, 100u, 300u, 600u, 611u, 1024u})
    if (!check_select_case(bnd, pick)) return false;
  std::vector<float> mix(8192u);  // NaN / -0.0f / +0.0f / +-inf / denormal mix
  const float pal[] = {qnan, -0.0f, 0.0f, inf, -inf, 1e-45f, -1e-45f, 7.0f, -7.0f};
  for (auto& x : mix) x = pal[rng.next_u64() % 9u];
  for (uint32_t pick : {1u, 512u, 4000u, 8000u, 8192u})
    if (!check_select_case(mix, pick)) return false;
  // Same selected set as the baseline 4096-capped selector whenever n <= 4096 and keys are NaN/-0 free.
  std::vector<float> r(3000u);
  for (auto& x : r) x = rng.next_f32(0.0f, 4.0f);
  const auto base = erallm_test::cpu_radix_select_topm(r, 512u);
  std::vector<uint32_t> bs(base.begin(), base.end()), got;
  std::sort(bs.begin(), bs.end());
  V2_CHECK(emu_radix_select(r.data(), 3000u, 512u, got) && got == bs);
  return true;
}

// Tiled prefill selection: mirrors `launch_qsa_prefill_select_pools_v2` row/stride/offset arithmetic.
inline float fake_pool_score(uint32_t t, uint32_t p) {
  const uint64_t h = (static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(p) * 0xC2B2AE3D27D4EB4FULL);
  return static_cast<float>((h >> 40u) % 13u);
}

inline bool test_tiled_prefill_select() {
  struct Case {
    uint32_t pos0, T, kpool, budget;
    uint64_t cap;
  };
  const Case cases[] = {{0u, 64u, 4u, 16u, 1u << 20}, {10u, 50u, 1u, 16u, 121u},
                        {0u, 300u, 3u, 48u, 101u},    {2040u, 40u, 4u, 2048u, 1500u},
                        {7u, 200u, 5u, 20u, 41u},     {32700u, 68u, 4u, 2048u, 1u << 20}};
  for (const Case& c : cases) {
    const uint32_t top_m = c.budget / c.kpool;
    std::vector<int32_t> sel(static_cast<size_t>(c.T) * top_m, -1);
    const uint32_t t_first = prefill_first_sparse_row(c.pos0, c.T, c.budget);
    const uint64_t n_pool_max = (static_cast<uint64_t>(c.pos0) + c.T) / c.kpool;
    const uint32_t bt_max = prefill_tile_rows(c.cap, n_pool_max, c.T - t_first);
    V2_CHECK(t_first >= c.T || bt_max >= 1u);
    std::vector<float> scores(static_cast<size_t>(c.cap), std::numeric_limits<float>::quiet_NaN());
    for (uint32_t t0 = t_first; t0 < c.T; t0 += bt_max) {
      const uint32_t bt = std::min(bt_max, c.T - t0);
      V2_CHECK(static_cast<uint64_t>(bt) * n_pool_max <= c.cap);
      for (uint32_t r = 0u; r < bt; ++r) {
        const uint32_t n_pool = (c.pos0 + t0 + r + 1u) / c.kpool;
        for (uint32_t p = 0u; p < n_pool; ++p)
          scores[r * n_pool_max + p] = fake_pool_score(t0 + r, p);
      }
      for (uint32_t r = 0u; r < bt; ++r) {
        const uint32_t q_len = c.pos0 + t0 + r + 1u;
        V2_CHECK(q_len > c.budget);
        const uint32_t n_pool = q_len / c.kpool;
        std::vector<uint32_t> out;
        V2_CHECK(emu_radix_select(&scores[r * n_pool_max], n_pool, std::min(top_m, n_pool), out));
        for (uint32_t j = 0u; j < out.size(); ++j)
          sel[(t0 + r) * top_m + j] = static_cast<int32_t>(out[j]);
      }
    }
    for (uint32_t t = t_first; t < c.T; ++t) {
      const uint32_t n_pool = (c.pos0 + t + 1u) / c.kpool;
      std::vector<float> row(n_pool);
      for (uint32_t p = 0u; p < n_pool; ++p) row[p] = fake_pool_score(t, p);
      const auto want = oracle_topk_ascending(row.data(), n_pool, top_m);
      V2_CHECK(want.size() == top_m);
      for (uint32_t j = 0u; j < top_m; ++j)
        V2_CHECK(sel[t * top_m + j] == static_cast<int32_t>(want[j]));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 3. 16-query union merge + causal tail: mirror of warp-0 fill loop in the union MMA kernel
// ---------------------------------------------------------------------------------------------------
struct UnionTile {
  uint32_t n = 0u;
  uint32_t cell[16] = {};
  uint32_t mask[16] = {};
};

inline std::vector<UnionTile> emu_union_tiles(const std::vector<int32_t>& sel, uint32_t q_start,
                                              uint32_t q_len, uint32_t pos0, uint32_t kpool,
                                              uint32_t top_m) {
  std::vector<UnionTile> tiles;
  uint32_t cur[32] = {}, val[32];
  for (uint32_t l = 0u; l < 32u; ++l) {
    val[l] =
        (l < q_len && top_m > 0u) ? static_cast<uint32_t>(sel[(q_start + l) * top_m]) : 0xFFFFFFFFu;
  }
  const uint32_t qbase = pos0 + q_start, tail_hi = qbase + q_len - 1u;
  uint32_t pools_done = 0u, pend_cell = 0u, pend_left = 0u, pend_mask = 0u,
           tail_next = union_tail_lo(qbase, kpool);
  for (;;) {
    UnionTile tl;
    uint32_t n = 0u;
    while (n < 16u) {
      if (pend_left > 0u) {
        const uint32_t take = std::min(pend_left, 16u - n);
        for (uint32_t l = 0u; l < take; ++l) {
          tl.cell[n + l] = pend_cell + l;
          tl.mask[n + l] = pend_mask;
        }
        n += take;
        pend_cell += take;
        pend_left -= take;
      } else if (pools_done == 0u) {
        uint32_t mn = 0xFFFFFFFFu, hit = 0u;
        for (uint32_t l = 0u; l < 32u; ++l) mn = std::min(mn, val[l]);
        if (mn == 0xFFFFFFFFu) {
          pools_done = 1u;
          continue;
        }
        for (uint32_t l = 0u; l < 32u; ++l) {
          if (val[l] != mn) continue;
          hit |= 1u << l;
          ++cur[l];
          val[l] = (cur[l] < top_m) ? static_cast<uint32_t>(sel[(q_start + l) * top_m + cur[l]])
                                    : 0xFFFFFFFFu;
        }
        pend_cell = mn * kpool;
        pend_left = kpool;
        pend_mask = hit;
      } else {
        if (tail_next > tail_hi) break;
        const uint32_t take = std::min(tail_hi - tail_next + 1u, 16u - n);
        for (uint32_t l = 0u; l < take; ++l) {
          tl.cell[n + l] = tail_next + l;
          tl.mask[n + l] = union_tail_qmask(tail_next + l, qbase, q_len, kpool);
        }
        n += take;
        tail_next += take;
      }
    }
    if (n == 0u) break;
    tl.n = n;
    tiles.push_back(tl);
  }
  return tiles;
}

// Random strictly-ascending selections (pool ids < n_pool(row)); later rows reuse shared pools and
// pick pools covering earlier rows' tails to exercise cross-row overlap.
inline std::vector<int32_t> make_sel_rows(SplitMix64& rng, uint32_t rows, uint32_t pos0,
                                          uint32_t kpool, uint32_t top_m) {
  std::vector<int32_t> sel(static_cast<size_t>(rows) * top_m);
  const uint32_t np0 = (pos0 + 1u) / kpool;
  std::vector<uint32_t> shared;
  for (uint32_t p = 0u; p < np0; ++p)
    if (rng.next_u64() % 3u == 0u) shared.push_back(p);
  for (uint32_t r = 0u; r < rows; ++r) {
    const uint32_t np = (pos0 + r + 1u) / kpool;
    std::vector<uint32_t> cand(np);
    std::iota(cand.begin(), cand.end(), 0u);
    std::vector<uint32_t> pick;
    if (np > np0) pick.push_back(np - 1u);
    for (uint32_t p : shared)
      if (pick.size() < top_m && (rng.next_u64() % 4u) != 0u) pick.push_back(p);
    while (pick.size() < top_m) {
      const uint32_t p = cand[rng.next_u64() % np];
      if (std::find(pick.begin(), pick.end(), p) == pick.end()) pick.push_back(p);
    }
    std::sort(pick.begin(), pick.end());
    for (uint32_t j = 0u; j < top_m; ++j) sel[r * top_m + j] = static_cast<int32_t>(pick[j]);
  }
  return sel;
}

inline bool test_union_merge_and_tail() {
  SplitMix64 rng(321u);
  for (uint32_t kpool : {1u, 3u, 4u, 5u, 8u, 16u, 32u}) {
    for (uint32_t pos0 : {kpool * 6u + 1u, kpool * 9u + kpool - 1u, 97u, 130u}) {
      const uint32_t top_m = std::max(1u, std::min(5u, (pos0 + 1u) / kpool));
      for (uint32_t q_len = 1u; q_len <= 16u; ++q_len) {
        const auto sel = make_sel_rows(rng, q_len, pos0, kpool, top_m);
        const auto tiles = emu_union_tiles(sel, 0u, q_len, pos0, kpool, top_m);
        std::vector<std::vector<uint32_t>> got(q_len);
        for (const auto& tl : tiles) {
          V2_CHECK(tl.n >= 1u && tl.n <= 16u);
          for (uint32_t j = 0u; j < tl.n; ++j) {
            V2_CHECK((tl.mask[j] >> q_len) == 0u);
            for (uint32_t r = 0u; r < q_len; ++r)
              if ((tl.mask[j] >> r) & 1u) got[r].push_back(tl.cell[j]);
          }
        }
        for (uint32_t r = 0u; r < q_len;
             ++r) {  // exact per-query key sequence: pools ascending, then tail
          std::vector<uint32_t> want;
          for (uint32_t j = 0u; j < top_m; ++j) {
            for (uint32_t m = 0u; m < kpool; ++m)
              want.push_back(static_cast<uint32_t>(sel[r * top_m + j]) * kpool + m);
          }
          const uint32_t n_pool_r = (pos0 + r + 1u) / kpool;  // independent of union_tail_lo
          for (uint32_t c = n_pool_r * kpool; c <= pos0 + r; ++c) want.push_back(c);
          V2_CHECK(got[r] == want);
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 4. Union MMA kernel mirror (masked osm_* softmax, two-plane P, unconditional P_hi@V + P_lo@V; the MMA
//    is modeled as sequential FP32 FMA over the tile's 16 keys) vs FP64 oracle and vs a mirror of the
//    scalar `k_qsa_prefill_sdpa_bf16_hd256` (per-key osm_*).
// ---------------------------------------------------------------------------------------------------
struct UnionEmuOpts {
  bool two_plane = true;
};
#include "test_qsa_v2_ref_part2.h"
