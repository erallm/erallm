// 0-GPU CPU tests for small-M v2 boundary regressions, included by `test_smallm_v2_mtp_ref.h` after r6:
//   M1  `smallm_check::moe_rows_ok`: 1 <= M <= m_stride <= 8 (m_stride = 9 rejected; dedup smem rows are [8]).
//   M2  `smallm_check::batched_desc_ok` on a `BatchedDenseDesc` layout mirror: n_cols = 1 with offsets
//       {0, 1}, non-cumulative offsets, null / misaligned pointers and bad shapes are rejected.
//   M3  `mtpc::capture_keep` / `capture_cleanup`: both destroys always run; a recoverable last error
//       followed by a fatal exec or graph destroy is Fatal, never FallbackEager.
//   m1  `smv2::smallm_path_probe`: a clean v1 "unsupported" is final before v2 is queried (a v2 query
//       error cannot mask it); an SM75 device never reaches the kernel-image query.
//   m2  32-lane smem bank maps of the activation LDS / STS and the (v, e) output scatter / read.
//   m3/m4 operand facts behind the header wording: a 2^-30 mode 2 operand rounds to 0, and
//       op = 2^-3 + 2^-26 lifts to an FP16-subnormal lo whose flush loses 2^-23 relative (<= 2^-22).
// The linked launcher checks (`cudaErrorInvalidValue` before any CUDA call) are exercised by the
// ERALLM_TEST_LINK_CABI build through `trellis::smallm_reject_selftest_0gpu`.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "trellis_smallm_check.h"
#include "trellis_smallm_mma_v2.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
// clang-format on

#if defined(ERALLM_TEST_LINK_CABI)
namespace trellis {
int smallm_reject_selftest_0gpu();  // trellis_smallm_mma_v2.cu: number of launcher checks that did not reject
}
#endif

namespace smv2_test {

// `BatchedDenseDesc` layout mirror (the real type needs the CUDA runtime headers).
struct DescMirror {
  uint32_t n_projs;
  uint32_t blk_offsets[5];
  uint32_t n_cols[4];
  const uint32_t* trellis_p[4];
  const uint16_t* suh_p[4];
  const uint16_t* svh_p[4];
  float* y_out_p[4];
};

inline bool test_r8_moe_rows() {
  namespace sc = trellis::smallm_check;
  SMV2_REQUIRE(!sc::moe_rows_ok(1u, 9u));  // R8-M1 repro: s_wt[e][8] out of bounds
  SMV2_REQUIRE(!sc::moe_rows_ok(9u, 9u) && !sc::moe_rows_ok(0u, 1u) && !sc::moe_rows_ok(2u, 1u));
  SMV2_REQUIRE(!sc::moe_rows_ok(1u, 0xFFFFFFFFu));
  for (uint32_t s = 1u; s <= 8u; ++s) {
    for (uint32_t m = 1u; m <= s; ++m) SMV2_REQUIRE(sc::moe_rows_ok(m, s));
  }
  return true;
}

inline bool test_r8_batched_desc() {
  namespace sc = trellis::smallm_check;
  alignas(16) static uint32_t tr[64];
  alignas(16) static uint16_t sv[64];
  alignas(16) static float xy[64];
  auto good = [&]() {
    DescMirror d{};
    d.n_projs = 2u;
    d.blk_offsets[0] = 0u;
    d.blk_offsets[1] = 2u;
    d.blk_offsets[2] = 3u;
    d.n_cols[0] = 256u;
    d.n_cols[1] = 128u;
    for (uint32_t p = 0u; p < 2u; ++p) {
      d.trellis_p[p] = tr;
      d.suh_p[p] = sv;
      d.svh_p[p] = sv;
      d.y_out_p[p] = xy;
    }
    return d;
  };
  const float* x = xy;
  SMV2_REQUIRE(sc::batched_desc_ok(x, good(), 8u, 1024u));
  SMV2_REQUIRE(sc::batched_desc_ok(x, good(), 1u, 128u));
  DescMirror d = good();
  d.n_projs = 1u;  // R8-M2 repro: n_cols = 1, offsets {0, 1}
  d.n_cols[0] = 1u;
  d.blk_offsets[1] = 1u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.blk_offsets[2] = 4u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));  // not cumulative
  d = good();
  d.blk_offsets[1] = 1u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.blk_offsets[0] = 1u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.n_cols[1] = 0u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.n_cols[1] = 192u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.n_projs = 0u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.n_projs = 5u;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.trellis_p[1] = nullptr;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.suh_p[0] = nullptr;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.svh_p[1] = nullptr;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.y_out_p[0] = nullptr;
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  const unsigned char* tb = reinterpret_cast<const unsigned char*>(tr);
  const unsigned char* sb = reinterpret_cast<const unsigned char*>(sv);
  unsigned char* yb = reinterpret_cast<unsigned char*>(xy);
  d = good();
  d.trellis_p[0] = reinterpret_cast<const uint32_t*>(tb + 2);  // misaligned (2 mod 4)
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.suh_p[1] = reinterpret_cast<const uint16_t*>(sb + 1);
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.svh_p[0] = reinterpret_cast<const uint16_t*>(sb + 3);
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  d = good();
  d.y_out_p[1] = reinterpret_cast<float*>(yb + 2);
  SMV2_REQUIRE(!sc::batched_desc_ok(x, d, 1u, 128u));
  SMV2_REQUIRE(!sc::batched_desc_ok(reinterpret_cast<const float*>(yb + 1), good(), 1u, 128u));
  SMV2_REQUIRE(!sc::batched_desc_ok(nullptr, good(), 1u, 128u));
  SMV2_REQUIRE(!sc::batched_desc_ok(x, good(), 0u, 128u) &&
               !sc::batched_desc_ok(x, good(), 9u, 128u));
  SMV2_REQUIRE(!sc::batched_desc_ok(x, good(), 1u, 0u) &&
               !sc::batched_desc_ok(x, good(), 1u, 200u));
  // Dense single-projection checks used by both dense launchers.
  SMV2_REQUIRE(sc::proj_ok(128u, tr, sv, sv, xy) && !sc::proj_ok(1u, tr, sv, sv, xy));
  SMV2_REQUIRE(!sc::proj_ok(128u, reinterpret_cast<const uint32_t*>(tb + 1), sv, sv, xy));
  return true;
}

inline bool test_r8_capture_cleanup() {
  namespace mc = erallm::mtpc;
  struct Case {
    int last, de, dg;
    mc::CaptureAction want;
  };
  const Case cases[] = {
      {901, 0, 0, mc::CaptureAction::FallbackEager},
      {901, mc::CUDA_ERR_ILLEGAL_ADDRESS, 0,
       mc::CaptureAction::Fatal},  // R8-M3: fatal DESTROY_EXEC
      {901, 0, mc::CUDA_ERR_ILLEGAL_ADDRESS,
       mc::CaptureAction::Fatal},               // R8-M3: fatal DESTROY_GRAPH
      {901, 709, 0, mc::CaptureAction::Fatal},  // context destroyed
      {901, 901, 0, mc::CaptureAction::FallbackEager},
      {901, 4, 4, mc::CaptureAction::Fatal},  // cudaErrorCudartUnloading
  };
  for (const Case& c : cases) {
    int errs[mc::CAP_N_ERR] = {0, 0, 0, 0, 0, 0, 0};
    errs[mc::CAP_LAST] = c.last;  // stages clean, recoverable sticky last error
    SMV2_REQUIRE(!mc::capture_keep(errs));
    int n_exec = 0, n_graph = 0;
    const mc::CaptureAction a = mc::capture_cleanup(
        errs, true, true,
        [&] {
          ++n_exec;
          return c.de;
        },
        [&] {
          ++n_graph;
          return c.dg;
        });
    SMV2_REQUIRE(a == c.want);
    SMV2_REQUIRE(n_exec == 1 &&
                 n_graph == 1);  // a failed exec destroy never skips the graph destroy
    SMV2_REQUIRE(errs[mc::CAP_DESTROY_EXEC] == c.de && errs[mc::CAP_DESTROY_GRAPH] == c.dg);
  }
  // Recoverable body / end with a fatal graph destroy (exec never instantiated): Fatal, exec untouched.
  int errs[mc::CAP_N_ERR] = {0, 900, 901, 0, 0, 0, 0};
  int n_exec = 0;
  SMV2_REQUIRE(mc::capture_cleanup(
                   errs, false, true,
                   [&] {
                     ++n_exec;
                     return 0;
                   },
                   [] { return mc::CUDA_ERR_ILLEGAL_ADDRESS; }) == mc::CaptureAction::Fatal);
  SMV2_REQUIRE(n_exec == 0 && errs[mc::CAP_DESTROY_EXEC] == 0);
  const int clean[mc::CAP_N_ERR] = {0, 0, 0, 0, 0, 0, 0};
  SMV2_REQUIRE(mc::capture_keep(clean));
  const int fatal_last[mc::CAP_N_ERR] = {0, 0, 0, 0, mc::CUDA_ERR_ILLEGAL_ADDRESS, 0, 0};
  SMV2_REQUIRE(!mc::capture_keep(fatal_last));
  // R9-M3: provisional fallback drains cudaGetLastError(); fatal drained code promotes to Fatal.
  SMV2_REQUIRE(mc::capture_confirm_fallback(0) == mc::CaptureAction::FallbackEager);
  SMV2_REQUIRE(mc::capture_confirm_fallback(901) == mc::CaptureAction::FallbackEager);
  SMV2_REQUIRE(mc::capture_confirm_fallback(mc::CUDA_ERR_ILLEGAL_ADDRESS) ==
               mc::CaptureAction::Fatal);
  SMV2_REQUIRE(mc::capture_confirm_fallback(709) == mc::CaptureAction::Fatal);
  SMV2_REQUIRE(mc::capture_confirm_fallback(4) == mc::CaptureAction::Fatal);
  // R9-M1/M2/m1: host predicates for split-K scratch and MoE dedup / top-level args.
  alignas(16) static float fbuf[16];
  alignas(16) static uint32_t ubuf[16];
  alignas(16) static int32_t ibuf[16];
  alignas(16) static int64_t pbuf[16];
  auto* bad_f = reinterpret_cast<float*>(reinterpret_cast<char*>(fbuf) + 1);
  auto* bad_u = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(ubuf) + 1);
  auto* bad_p = reinterpret_cast<const int64_t*>(reinterpret_cast<const char*>(pbuf) + 4);
  SMV2_REQUIRE(trellis::smallm_check::split_ws_ok(1u, nullptr, nullptr));
  SMV2_REQUIRE(trellis::smallm_check::split_ws_ok(2u, fbuf, ubuf));
  SMV2_REQUIRE(!trellis::smallm_check::split_ws_ok(2u, bad_f, ubuf));
  SMV2_REQUIRE(!trellis::smallm_check::split_ws_ok(2u, fbuf, bad_u));
  SMV2_REQUIRE(trellis::smallm_check::moe_args_ok(fbuf, ibuf, fbuf, ibuf, pbuf, pbuf, pbuf, ibuf,
                                                  pbuf, pbuf, pbuf, ibuf, pbuf, pbuf, pbuf, ubuf,
                                                  ibuf, ubuf, fbuf, ibuf, fbuf, fbuf, fbuf, fbuf,
                                                  fbuf, 1u, 128u, 128u, 256u, 1u, 1u, 1u));
  SMV2_REQUIRE(!trellis::smallm_check::moe_args_ok(fbuf, nullptr, fbuf, ibuf, pbuf, pbuf, pbuf,
                                                   ibuf, pbuf, pbuf, pbuf, ibuf, pbuf, pbuf, pbuf,
                                                   ubuf, ibuf, ubuf, fbuf, ibuf, fbuf, fbuf, fbuf,
                                                   fbuf, fbuf, 1u, 128u, 128u, 256u, 1u, 1u, 1u));
  SMV2_REQUIRE(!trellis::smallm_check::moe_args_ok(fbuf, ibuf, fbuf, ibuf, bad_p, pbuf, pbuf, ibuf,
                                                   pbuf, pbuf, pbuf, ibuf, pbuf, pbuf, pbuf, ubuf,
                                                   ibuf, ubuf, fbuf, ibuf, fbuf, fbuf, fbuf, fbuf,
                                                   fbuf, 1u, 128u, 128u, 256u, 1u, 1u, 1u));
  SMV2_REQUIRE(!trellis::smallm_check::moe_args_ok(fbuf, ibuf, fbuf, ibuf, pbuf, pbuf, pbuf, ibuf,
                                                   pbuf, pbuf, pbuf, ibuf, pbuf, pbuf, pbuf, ubuf,
                                                   ibuf, ubuf, fbuf, ibuf, fbuf, fbuf, fbuf, fbuf,
                                                   fbuf, 1u, 128u, 128u, 256u, 1u, 1u, 65536u));
  return true;
}

inline bool test_r8_path_probe() {
  for (int env = 0; env <= 2; ++env) {
    // v1 unsupported + v2 query error: the v1 verdict is final, v2 is never queried.
    bool v1 = true, v2 = true, probed = true;
    int path = -77, v2_calls = 0;
    int rc = smv2::smallm_path_probe(
        env,
        [](bool* ok) {
          *ok = false;
          return 0;
        },
        [&](bool* ok) {
          ++v2_calls;
          *ok = true;
          return 999;
        },
        v1, v2, probed, path);
    SMV2_REQUIRE(rc == smv2::PATH_UNSUPPORTED && v2_calls == 0 && !probed && !v1 && path == -77);
    // v1 query error propagates before v2.
    rc = smv2::smallm_path_probe(
        env, [](bool*) { return 3; },
        [&](bool* ok) {
          ++v2_calls;
          *ok = true;
          return 0;
        },
        v1, v2, probed, path);
    SMV2_REQUIRE(rc == 3 && v2_calls == 0 && path == -77);
    // v1 ok: v2 queried only for env 1 | 2; its error propagates, its "unsupported" fails fast.
    rc = smv2::smallm_path_probe(
        env,
        [](bool* ok) {
          *ok = true;
          return 0;
        },
        [&](bool* ok) {
          ++v2_calls;
          *ok = true;
          return 999;
        },
        v1, v2, probed, path);
    SMV2_REQUIRE(env == 0 ? (rc == 0 && path == 0 && !probed)
                          : (rc == 999 && probed && path == -77));
    path = -77;
    rc = smv2::smallm_path_probe(
        env,
        [](bool* ok) {
          *ok = true;
          return 0;
        },
        [](bool* ok) {
          *ok = false;
          return 0;
        },
        v1, v2, probed, path);
    SMV2_REQUIRE(env == 0 ? (rc == 0 && path == 0) : (rc == smv2::PATH_UNSUPPORTED && path == -77));
    rc = smv2::smallm_path_probe(
        env,
        [](bool* ok) {
          *ok = true;
          return 0;
        },
        [](bool* ok) {
          *ok = true;
          return 0;
        },
        v1, v2, probed, path);
    SMV2_REQUIRE(rc == 0 && path == env);
  }
  // SM75 device: the image query (here failing with 999, as a missing sm80 image could) is never made.
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  bool ok = true;
  int calls = 0;
  const int e = trellis::pv2::probe_sm80_mma_impl(
      0, cache,
      [](int, int* m) {
        *m = 7;
        return 0;
      },
      [&](int*, int*) {
        ++calls;
        return 999;
      },
      &ok);
  SMV2_REQUIRE(e == 0 && !ok && calls == 0 && cache[0].load() == 2);
  return true;
}

// Max number of DISTINCT 32-bit words that one warp-wide access puts on a single bank (1 = conflict-free;
// same-word lanes broadcast / merge).
inline uint32_t bank_ways(const uint32_t (&words)[32]) {
  uint32_t worst = 0u;
  for (uint32_t b = 0u; b < 32u; ++b) {
    uint32_t seen[32];
    uint32_t n = 0u;
    for (uint32_t l = 0u; l < 32u; ++l) {
      if (words[l] % 32u != b) continue;
      bool dup = false;
      for (uint32_t i = 0u; i < n; ++i) dup = dup || (seen[i] == words[l]);
      if (!dup) seen[n++] = words[l];
    }
    worst = (n > worst) ? n : worst;
  }
  return worst;
}

inline bool test_r8_bank_maps(uint32_t& accesses, uint32_t& old_x_ways, uint32_t& old_out_ways) {
  uint32_t w[32];
  const uint32_t plane_words = smv2::M_TILE * smv2::STRIDE_U16 / 2u;  // mode 1 lo plane base
  // B-fragment LDS.32 (`mma_chunk_v2`): every K-tile of a chunk, both k halves, both planes.
  for (uint32_t tkl = 0u; tkl < smv2::CHUNK_TILES; ++tkl) {
    for (uint32_t half = 0u; half < 2u; ++half) {
      for (uint32_t pl = 0u; pl < 2u; ++pl) {
        for (uint32_t l = 0u; l < 32u; ++l)
          w[l] = pl * plane_words + smv2::x_lds_word(l, tkl, half);
        SMV2_REQUIRE(bank_ways(w) == 1u);
        ++accesses;
      }
      for (uint32_t l = 0u; l < 32u; ++l)
        w[l] = ((l >> 2u) * 516u + tkl * 16u + (l & 3u) * 2u + half * 8u) >> 1u;
      old_x_ways = (bank_ways(w) > old_x_ways) ? bank_ways(w) : old_x_ways;  // former 516 stride
    }
  }
  // Activation STS.16 (`load_x_xf` / zero fill): row = warp, col = hbi * 128 + 32 q + lane.
  for (uint32_t row = 0u; row < smv2::M_TILE; ++row) {
    for (uint32_t c = 0u; c < smv2::CHUNK_K; c += 32u) {
      for (uint32_t l = 0u; l < 32u; ++l) w[l] = (row * smv2::STRIDE_U16 + c + l) >> 1u;
      SMV2_REQUIRE(bank_ways(w) == 1u);
      ++accesses;
    }
  }
  // (v, e) C-fragment scatter (`finish_split_v2`) and output row read (`out_row_h128_svh`).
  for (uint32_t warp = 0u; warp < 8u; ++warp) {
    for (uint32_t j = 0u; j < 4u; ++j) {
      for (uint32_t l = 0u; l < 32u; ++l) {
        w[l] = smv2::out_word((l & 3u) * 2u + (j & 1u), warp * 16u + (l >> 2u) + ((j & 2u) << 2u));
      }
      SMV2_REQUIRE(bank_ways(w) == 1u);
      ++accesses;
      for (uint32_t l = 0u; l < 32u; ++l) {
        w[l] =
            ((l & 3u) * 2u + (j & 1u)) * smv2::BLK_COLS + warp * 16u + (l >> 2u) + ((j & 2u) << 2u);
      }
      old_out_ways =
          (bank_ways(w) > old_out_ways) ? bank_ways(w) : old_out_ways;  // former 128 stride
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
      for (uint32_t l = 0u; l < 32u; ++l) w[l] = smv2::out_word(warp, l + 32u * q);
      SMV2_REQUIRE(bank_ways(w) == 1u);
      ++accesses;
    }
  }
  // `sc` read in `mma_chunk_v2`: sc[tkl][k0 (+1)], 4 distinct words per access.
  for (uint32_t tkl = 0u; tkl < smv2::CHUNK_TILES; ++tkl) {
    for (uint32_t l = 0u; l < 32u; ++l) w[l] = tkl * smv2::SC_STRIDE + (l & 3u) * 2u;
    SMV2_REQUIRE(bank_ways(w) == 1u);
    ++accesses;
  }
  SMV2_REQUIRE(accesses ==
               352u);  // R9-m4: 128 x-LDS + 128 x-STS + 32 out-scatter + 32 out-read + 32 sc-read
  SMV2_REQUIRE(old_x_ways == 2u &&
               old_out_ways == 4u);  // the R8-m2 conflicts the new strides remove
  SMV2_REQUIRE(smv2::smem_bytes(smv2::MODE_HILO) == 17796u &&
               smv2::smem_bytes(smv2::MODE_SINGLE) == 9604u);
  return true;
}

inline bool test_r8_operand_facts(double& flushed_rel) {
  // R8-m3: a mode 2 operand 44 binades below the 2^14 tile level underflows FP16 to zero.
  SMV2_REQUIRE(trellis::f32_to_f16_u16_host(std::ldexp(1.0f, -30)) == 0u);
  // R8-m4: op = 2^-3 + 2^-26 (in the 17-binade window) -> hi = 2^-3, lifted residual 2^-15 is subnormal.
  const float op = std::ldexp(1.0f, -3) + std::ldexp(1.0f, -26);
  uint16_t hi = 0u, lo = 0u;
  smv2::split_hilo_lift(op, hi, lo);
  SMV2_REQUIRE(trellis::f16_u16_to_f32_host(hi) == std::ldexp(1.0f, -3));
  SMV2_REQUIRE((lo & 0x7C00u) == 0u && lo != 0u);  // FP16 subnormal
  const double honored = static_cast<double>(trellis::f16_u16_to_f32_host(hi)) +
                         static_cast<double>(trellis::f16_u16_to_f32_host(lo)) / 2048.0;
  SMV2_REQUIRE(honored == static_cast<double>(op));  // exact when subnormals are honored
  flushed_rel = std::fabs(static_cast<double>(op) - std::ldexp(1.0, -3)) / static_cast<double>(op);
  SMV2_REQUIRE(std::isfinite(flushed_rel) && flushed_rel <= std::ldexp(1.0, -22));
  return true;
}

inline bool run_all_smallm_v2_r8_tests() {
  uint32_t acc = 0u, old_x = 0u, old_out = 0u;
  double flushed = 0.0;
  if (!test_r8_moe_rows() || !test_r8_batched_desc() || !test_r8_capture_cleanup() ||
      !test_r8_path_probe() || !test_r8_bank_maps(acc, old_x, old_out) ||
      !test_r8_operand_facts(flushed)) {
    return false;
  }
#if defined(ERALLM_TEST_LINK_CABI)
  const int missed = trellis::smallm_reject_selftest_0gpu();
  SMV2_REQUIRE(missed == 0);
  std::printf(
      "      R8 linked launchers: m_stride 9 / bad desc / null / misaligned -> "
      "cudaErrorInvalidValue (0 missed)\n");
#endif
  std::printf(
      "      R8 checks: moe 1<=M<=m_stride<=8, desc offsets / pointers / alignment, capture 7-code "
      "cleanup, "
      "v1-first probe\n");
  std::printf(
      "      R8 bank map: %u warp accesses conflict-free (x stride 520, out stride 132); old 516 / "
      "128 "
      "strides %u-way / %u-way; smem %u / %u B; FTZ lo loss %.2e rel\n",
      acc, old_x, old_out, smv2::smem_bytes(smv2::MODE_HILO), smv2::smem_bytes(smv2::MODE_SINGLE),
      flushed);
  return true;
}

}  // namespace smv2_test
