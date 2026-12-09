// Wave 6B 0-GPU checks of the GQA-shared QSA prefill plan (real `qsa_prefill_gqa.h` / `qsa_v2_kernels.cuh` code):
// (1) heads-per-CTA choice, smem fit on sm_89 (<= 99 KiB opt-in) and union scratch batching / scratch floor;
// (2) the union build (mirror of `k_qsa_prefill_union_build`: chunked smem bitmap of per-row selections, ascending
//     ballot compaction) decoded by the production `union_stream_cell` reproduces, tile for tile, the warp-0 16-way
//     min-merge stream of the per-head union kernel (`emu_union_tiles`), incl. multi-chunk bitmaps and tail overlap;
// (3) R1 fixes: the dynamic-smem attribute plan never lowers a higher limit and rejects need > device opt-in, the
//     64-bit union selection walk at q_len * top_m = 2^32 (no u32 wrap to 0), the V2 union-scratch contract
//     (null scratch rejected whatever the cap) and the V2-only union scratch floor;
// (4) R2 fixes: the V2 position domain pos0 + T <= INT32_MAX (boundary and the T = 1, pos0 = 0xfffffffe repro), the
//     64-bit union bitmap loop bound / chunk base (terminates where a u32 base wraps) and negative-selection skip,
//     plus the merge-exact union of the last legal block (pos0 + q_len == INT32_MAX).
#pragma once

// clang-format off
#include "qsa_prefill_gqa.h"
#include "test_qsa_v2_ref.h"

#include <climits>
#include <cstring>
#include <cstdint>
#include <vector>
// clang-format on

namespace w6b_test {
using namespace q4qsa2;

inline bool test_gqa_plan() {
  V2_CHECK(gqa_heads_per_cta(8u) == 8u && gqa_heads_per_cta(16u) == 8u &&
           gqa_heads_per_cta(12u) == 6u);
  V2_CHECK(gqa_heads_per_cta(9u) == 3u && gqa_heads_per_cta(1u) == 1u &&
           gqa_heads_per_cta(0u) == 0u);
  V2_CHECK(gqa_pick_hpb(8u, 256u) == 8u && gqa_pick_hpb(8u, 128u) == 4u &&
           gqa_pick_hpb(8u, 64u) == 2u);
  V2_CHECK(gqa_pick_hpb(8u, 1u) == 1u && gqa_pick_hpb(12u, 64u) == 3u &&
           gqa_pick_hpb(16u, 512u) == 8u);
  V2_CHECK(gqa_smem_bytes(8u) == 98560u && gqa_smem_bytes(8u) <= 101376u &&
           gqa_smem_bytes(1u) == 26880u);
  V2_CHECK(union_batch_blocks(1048576u, 1024u, 128u) == 128u &&
           union_batch_blocks(1048576u, 8192u, 128u) == 63u);
  V2_CHECK(union_batch_blocks(2048u, 1024u, 4u) == 0u &&
           union_batch_blocks(2049u, 1024u, 4u) == 1u);
  V2_CHECK(prefill_scores_cap(true, 2000000u, 8000000u) ==
           4000001u);  // v2: one union block always fits
  V2_CHECK(prefill_scores_cap(false, 2000000u, 8000000u) == 2000000u);
  for (uint32_t mp : {1u, 2u, 512u, 2048u, 8192u, 300000u}) {
    V2_CHECK(union_batch_blocks(prefill_scores_cap(true, mp, mp * 4u), mp, 1u) == 1u);
  }
  return true;
}

// Mirror of `k_qsa_prefill_union_build` for one block (chunk = bitmap span) + production stream decode.
inline std::vector<qsa_v2_test::UnionTile> build_union_tiles(const std::vector<int32_t>& sel,
                                                             uint32_t q_len, uint32_t pos0,
                                                             uint32_t kpool, uint32_t top_m,
                                                             uint32_t chunk) {
  const uint64_t n_hi = union_build_n_hi(pos0, 0u, q_len, kpool);
  std::vector<uint32_t> pool, mask;
  for (uint64_t base = 0u; base < n_hi; base += chunk) {
    std::vector<uint32_t> bits(chunk, 0u);
    for (uint64_t e = 0u; e < union_sel_entries(q_len, top_m); ++e) {
      const UnionSelIdx ix = union_sel_index(e, top_m);
      const uint64_t p = union_chunk_slot(sel[union_sel_offset(ix, top_m)], base);
      if (p < chunk) bits[p] |= 1u << ix.r;
    }
    for (uint32_t i = 0u; i < chunk && base + i < n_hi; ++i) {
      if (bits[i] != 0u) {
        pool.push_back(static_cast<uint32_t>(base + i));
        mask.push_back(bits[i]);
      }
    }
  }
  UnionBlk u{pool.data(),
             mask.data(),
             static_cast<uint32_t>(pool.size()) * kpool,
             union_tail_lo(pos0, kpool),
             pos0,
             q_len,
             kpool};
  const uint32_t total = union_stream_total(u);
  std::vector<qsa_v2_test::UnionTile> tiles;
  for (uint32_t t0 = 0u; t0 < total; t0 += 16u) {
    qsa_v2_test::UnionTile tl;
    tl.n = (total - t0 < 16u) ? (total - t0) : 16u;
    for (uint32_t j = 0u; j < tl.n; ++j) tl.cell[j] = union_stream_cell(u, t0 + j, &tl.mask[j]);
    tiles.push_back(tl);
  }
  return tiles;
}

inline bool same_tiles(const std::vector<qsa_v2_test::UnionTile>& got,
                       const std::vector<qsa_v2_test::UnionTile>& want) {
  V2_CHECK(got.size() == want.size());
  for (size_t i = 0u; i < got.size(); ++i) {
    V2_CHECK(got[i].n == want[i].n);
    for (uint32_t j = 0u; j < got[i].n; ++j) {
      V2_CHECK(got[i].cell[j] == want[i].cell[j] && got[i].mask[j] == want[i].mask[j]);
    }
  }
  return true;
}

inline bool test_union_build_matches_merge() {
  qsa_v2_test::SplitMix64 rng(6060u);
  uint32_t cases = 0u;
  for (uint32_t kpool : {1u, 3u, 4u, 5u, 16u}) {
    for (uint32_t pos0 : {kpool * 6u + 1u, 97u, 130u, 611u}) {
      for (uint32_t top_m : {1u, 5u, 23u}) {
        if (top_m > (pos0 + 1u) / kpool) continue;
        for (uint32_t q_len : {1u, 2u, 7u, 15u, 16u}) {
          const auto sel = qsa_v2_test::make_sel_rows(rng, q_len, pos0, kpool, top_m);
          const auto want = qsa_v2_test::emu_union_tiles(sel, 0u, q_len, pos0, kpool, top_m);
          for (uint32_t chunk : {7u, 64u, kUnionChunkPools}) {
            V2_CHECK(same_tiles(build_union_tiles(sel, q_len, pos0, kpool, top_m, chunk), want));
            ++cases;
          }
        }
      }
    }
  }
  V2_CHECK(cases > 500u);
  return true;
}

inline bool test_gqa_smem_attr_plan() {
  const int k8 = static_cast<int>(gqa_smem_bytes(8u)), k1 = static_cast<int>(gqa_smem_bytes(1u));
  const int optin = 101376;  // sm_86 / sm_89 opt-in
  // First 8-head launch on a fresh function (default 48 KiB): raise to the kernel ceiling.
  GqaSmemAttrPlan p = gqa_smem_attr_plan(49152, optin, gqa_smem_bytes(8u));
  V2_CHECK(p.ok && p.set && p.value == k8);
  // A 1-head CTA after it never lowers the 8-head limit (the R1 race), nor does a fresh 1-head CTA set anything.
  p = gqa_smem_attr_plan(k8, optin, gqa_smem_bytes(1u));
  V2_CHECK(p.ok && !p.set && p.value == k8);
  p = gqa_smem_attr_plan(49152, optin, gqa_smem_bytes(1u));
  V2_CHECK(p.ok && !p.set && p.value == 49152 && k1 < 49152);
  // A higher limit set elsewhere is kept; every set value is >= current and >= need.
  p = gqa_smem_attr_plan(optin, optin, gqa_smem_bytes(8u));
  V2_CHECK(p.ok && !p.set && p.value == optin);
  for (int cur : {0, 1024, 49152, k1, k8 - 1, k8, optin}) {
    for (uint32_t h = 1u; h <= kGqaMaxHpb; ++h) {
      p = gqa_smem_attr_plan(cur, optin, gqa_smem_bytes(h));
      V2_CHECK(p.ok && p.value >= cur && static_cast<size_t>(p.value) >= gqa_smem_bytes(h));
      V2_CHECK(!p.set || p.value == k8);
    }
  }
  // Opt-in below the CTA (sm_75: 64 KiB) or invalid: rejected before launch; ceiling clamps to the opt-in.
  V2_CHECK(!gqa_smem_attr_plan(49152, 65536, gqa_smem_bytes(8u)).ok);
  V2_CHECK(!gqa_smem_attr_plan(0, k8 - 1, gqa_smem_bytes(8u)).ok &&
           !gqa_smem_attr_plan(0, 0, 1u).ok);
  p = gqa_smem_attr_plan(49152, 65536, gqa_smem_bytes(4u));
  V2_CHECK(p.ok && p.set && p.value == 65536);
  V2_CHECK(
      !gqa_smem_attr_plan(0, 1 << 20, gqa_smem_bytes(8u) + 1u).ok);  // above the kernel ceiling
  return true;
}

inline bool test_union_sel_walk_64bit() {
  // q_len = 16, top_m = 2^28: 2^32 entries (a u32 product wraps to 0); index math only, no selection matrix.
  const uint32_t top_m = 268435456u;
  V2_CHECK(union_sel_entries(16u, top_m) == 4294967296ull && union_sel_entries(16u, top_m) != 0u);
  V2_CHECK(static_cast<uint32_t>(16u * top_m) == 0u);  // the R1 wrap this replaces
  UnionSelIdx ix = union_sel_index(4294967295ull, top_m);
  V2_CHECK(ix.r == 15u && ix.j == top_m - 1u && union_sel_offset(ix, top_m) == 4294967295ull);
  ix = union_sel_index(3ull * top_m + 5u, top_m);
  V2_CHECK(ix.r == 3u && ix.j == 5u && union_sel_offset(ix, top_m) == 3ull * top_m + 5u);
  // Beyond 2^32 (64-bit division path) and the u32 fast path agree with exact 64-bit math.
  for (uint64_t idx : {0ull, 1ull, 4294967295ull, 4294967296ull, 6442450943ull}) {
    for (uint32_t tm : {1u, 7u, 512u, top_m, 0xFFFFFFFFu}) {
      if (idx >= union_sel_entries(16u, tm)) continue;  // the walk's domain: q_len <= 16 rows
      ix = union_sel_index(idx, tm);
      V2_CHECK(ix.r == idx / tm && ix.j == idx % tm && union_sel_offset(ix, tm) == idx);
    }
  }
  V2_CHECK(union_sel_entries(16u, 0xFFFFFFFFu) == 16ull * 0xFFFFFFFFull);
  return true;
}

inline bool test_union_scratch_contract() {
  alignas(16) static uint32_t scratch[4];
  // Mixed dense / sparse call (T = 17, budget = 16): null scratch rejected even with a huge cap.
  V2_CHECK(!qsa_v2_union_scratch_ok(nullptr, size_t{1} << 30, 17u, 0u, 4u, 16u));
  V2_CHECK(qsa_v2_union_scratch_ok(scratch, 9u, 17u, 0u, 4u, 16u));   // stride 4 -> 9 u32 per block
  V2_CHECK(!qsa_v2_union_scratch_ok(scratch, 8u, 17u, 0u, 4u, 16u));  // too small
  V2_CHECK(qsa_v2_union_scratch_ok(nullptr, 0u, 16u, 0u, 4u, 16u));  // all-dense: no scratch needed
  V2_CHECK(!qsa_v2_union_scratch_ok(scratch, 1u << 20, 17u, 0u, 0u, 16u));  // kpool 0
  // Union floor only under V2 (V2 off never reaches the union launcher).
  V2_CHECK(prefill_scores_cap(false, 2000000u, 8000000u) == 2000000u &&
           prefill_scores_cap(true, 2000000u, 8000000u) == 4000001u);
  return true;
}

// R2: T = 1, pos0 = 0xfffffffe, kpool = 1 gave n_hi = 0xffffffff and a u32 chunk base wrapping 0xfffff000 + 4096
// -> 0 (infinite union-build loop). Host guard rejects it; the kernel bound / base are 64-bit regardless.
inline bool test_union_pos_domain() {
  V2_CHECK(qsa_v2_prefill_pos_ok(1u, 0x7FFFFFFEu) &&
           qsa_v2_prefill_pos_ok(16u, 0x7FFFFFFFu - 16u));  // == MAX
  V2_CHECK(!qsa_v2_prefill_pos_ok(1u, 0x7FFFFFFFu) &&
           !qsa_v2_prefill_pos_ok(17u, 0x7FFFFFFFu - 16u));  // MAX + 1
  V2_CHECK(!qsa_v2_prefill_pos_ok(1u, 0xFFFFFFFEu) &&
           !qsa_v2_prefill_pos_ok(0xFFFFFFFFu, 0xFFFFFFFFu));
  // The scratch contract applies the domain first: a cap that fits the repro's union no longer accepts it.
  alignas(16) static uint32_t scratch[4];
  const size_t huge = size_t{1} << 40;  // pointer never dereferenced
  V2_CHECK(union_batch_blocks(huge, 0xFFFFFFFFull, 1u) == 1u);
  V2_CHECK(!qsa_v2_union_scratch_ok(scratch, huge, 1u, 0xFFFFFFFEu, 1u, 1u));
  V2_CHECK(qsa_v2_union_scratch_ok(scratch, huge, 1u, 0x7FFFFFFEu, 1u, 1u));  // end == INT32_MAX
  V2_CHECK(
      !qsa_v2_union_scratch_ok(scratch, huge, 1u, 0x7FFFFFFFu, 1u, 1u));  // end == INT32_MAX + 1
  V2_CHECK(
      qsa_v2_union_scratch_ok(nullptr, 0u, 1u, 0x7FFFFFFEu, 4u, 0xFFFFFFFFu));  // all-dense, at MAX
  V2_CHECK(!qsa_v2_union_scratch_ok(nullptr, 0u, 1u, 0x7FFFFFFFu, 4u,
                                    0xFFFFFFFFu));  // all-dense, MAX + 1
  // Kernel bound: pos0 + q_start + q_len summed in 64 bits; the u64 chunk base terminates after ceil(n_hi / 4096).
  const uint64_t n_hi = union_build_n_hi(0xFFFFFFFEu, 0u, 1u, 1u);
  V2_CHECK(n_hi == 0xFFFFFFFFull && union_build_n_hi(0xFFFFFFFEu, 0u, 2u, 1u) == 0x100000000ull);
  V2_CHECK(union_build_n_hi(0u, 0xFFFFFFF0u, 16u, 1u) == 0x100000000ull &&
           union_build_n_hi(7u, 16u, 9u, 4u) == 8u);
  V2_CHECK(static_cast<uint32_t>(0xFFFFF000u + kUnionChunkPools) ==
           0u);  // the u32 base wrap this replaces
  uint64_t passes = 0u;
  for (uint64_t base = 0u; base < n_hi; base += kUnionChunkPools) ++passes;
  V2_CHECK(passes == 1048576u);
  // Selection slots: negative entries never alias (a u32 cast of -1 at base 0xfffff000 was slot 4095).
  V2_CHECK(union_chunk_slot(-1, 0xFFFFF000ull) >= kUnionChunkPools &&
           union_chunk_slot(-1, 0u) >= kUnionChunkPools);
  V2_CHECK(union_chunk_slot(INT32_MIN, 0x7FFFF000ull) >= kUnionChunkPools);
  V2_CHECK(union_chunk_slot(5, 0u) == 5u && union_chunk_slot(4100, 4096u) == 4u);
  V2_CHECK(union_chunk_slot(3, 4096u) >= kUnionChunkPools &&
           union_chunk_slot(0x7FFFFFFF, 0x7FFFF000ull) == 0xFFFu);
  // Last legal block (pos0 + q_len == INT32_MAX, multi-chunk bitmap): merge-exact union.
  qsa_v2_test::SplitMix64 rng(6161u);
  const uint32_t kpool = 65536u, q_len = 16u, pos0 = 0x7FFFFFFFu - q_len, top_m = 5u;
  const auto sel = qsa_v2_test::make_sel_rows(rng, q_len, pos0, kpool, top_m);
  const auto want = qsa_v2_test::emu_union_tiles(sel, 0u, q_len, pos0, kpool, top_m);
  V2_CHECK(!want.empty() &&
           same_tiles(build_union_tiles(sel, q_len, pos0, kpool, top_m, kUnionChunkPools), want));
  return true;
}

// R3 Major: an all-dense call (budget = UINT32_MAX) with pos0 + T > INT32_MAX used to route to dense MMA (V2: require,
// legacy: probe) where the kernel's u32 `qbase + q_len` tile count wraps to 0. Both modes now reject it before any
// capability request; pos0 + T == INT32_MAX still routes.
inline bool test_prefill_route_pos_domain() {
  using K = QsaPrefillKernel;
  for (bool v2 : {true, false}) {
    const QsaPrefillRoute x =
        qsa_prefill_route(v2, false, 256u, true, true, true, 16u, 0xFFFFFFEFu, 0xFFFFFFFFu, 8u);
    V2_CHECK(x.kernel == K::kReject && !x.require_mma && !x.probe_mma && x.reject != nullptr);
    V2_CHECK(std::strstr(x.reject, "INT32_MAX") != nullptr);
    const QsaPrefillRoute ns =
        qsa_prefill_route(v2, false, 256u, true, true, false, 16u, 0xFFFFFFEFu, 0xFFFFFFFFu, 8u);
    V2_CHECK(ns.kernel == K::kReject && !ns.require_mma &&
             !ns.probe_mma);  // no sel: still rejected
    V2_CHECK(qsa_prefill_route(v2, false, 128u, true, true, true, 16u, 0xFFFFFFEFu, 0xFFFFFFFFu, 8u)
                 .kernel == K::kReject);  // generic hd route too
    const QsaPrefillRoute ok =
        qsa_prefill_route(v2, false, 256u, true, true, true, 16u, 0x7FFFFFEFu, 0xFFFFFFFFu, 8u);
    V2_CHECK(ok.kernel == K::kDenseMma && ok.reject == nullptr);
    V2_CHECK(v2 ? (ok.require_mma && !ok.probe_mma) : (ok.probe_mma && !ok.require_mma));
    const QsaPrefillRoute ov =
        qsa_prefill_route(v2, false, 256u, true, true, true, 17u, 0x7FFFFFEFu, 0xFFFFFFFFu, 8u);
    V2_CHECK(ov.kernel == K::kReject && !ov.require_mma && !ov.probe_mma);  // INT32_MAX + 1
  }
  return true;
}

// R3 Minor: union_chunk_slot never relies on u64 subtraction wrap (raw = 3, base = 4096 was 2^64 - 4093).
inline bool test_union_chunk_slot_no_wrap() {
  V2_CHECK(union_chunk_slot(3, 4096u) == kUnionChunkPools);
  V2_CHECK(union_chunk_slot(4095, 4096u) == kUnionChunkPools);
  V2_CHECK(union_chunk_slot(4096, 4096u) == 0u);
  V2_CHECK(union_chunk_slot(8191, 4096u) == 4095u);
  V2_CHECK(union_chunk_slot(8192, 4096u) == 4096u);
  V2_CHECK(union_chunk_slot(-1, 4096u) == kUnionChunkPools);
  V2_CHECK(union_chunk_slot(0, 0x7FFFF000ull) == kUnionChunkPools);
  return true;
}

inline bool run_all_wave6b_tests() {
  return test_gqa_plan() && test_union_build_matches_merge() && test_gqa_smem_attr_plan() &&
         test_union_sel_walk_64bit() && test_union_scratch_contract() && test_union_pos_domain() &&
         test_prefill_route_pos_domain() && test_union_chunk_slot_no_wrap();
}

}  // namespace w6b_test
