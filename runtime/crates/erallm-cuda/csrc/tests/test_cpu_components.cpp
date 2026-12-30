// Exhaustive 0-GPU Pure CPU Unit Test Suite for `erallm-cuda-native`.
// Compiles cleanly with:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread -Iinclude -Isrc
//       tests/test_cpu_components.cpp -o test_cpu
// Optional link-verification mode (`-DERALLM_TEST_LINK_CABI=1`, linked against `liberallm_cuda.a`
// with ONLY `-lcudart -lcublas -lpthread -ldl -lm`, strictly 0-GPU, zero device init).

// clang-format off
#include "erallm_cuda.h"
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"

#if defined(_MSC_VER)
#include <cstdlib>
// Test-only adapter for the POSIX environment operations used by the reference headers.
inline int setenv(const char* key, const char* value, int overwrite) {
  if (!overwrite && std::getenv(key) != nullptr) return 0;
  return _putenv_s(key, value);
}
inline int unsetenv(const char* key) { return _putenv_s(key, ""); }
#endif

#include "test_qsa_gdn_ref.h"
#include "test_mma_spec_ref.h"
#include "test_mtp_dc_ref.h"
#include "test_frt1_ref.h"
#include "test_trellis_prefill_v2_ref.h"
#include "test_gdn_chunk_ref.h"
#include "test_qsa_v2_edge_ref.h"
#include "test_smallm_v2_mtp_ref.h"
#include "test_wave5a_hc_prefill_ref.h"
#include "test_wave5b_decode_ref.h"
#include "test_wave6_ref.h"
#include "test_wave6_r14_ref.h"  // includes r1 .. r13
#include "test_ple_affine8_ref.h"
#include "test_recipe_b_ref.h"
#include "test_moe_slab_plan_ref.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
// clang-format on

namespace {

static int g_tests_passed = 0;

#define CHECK(cond)                                                                            \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

using namespace erallm_test;

// =============================================================================
// Test 1: GDN Stateful Prefill (Full == Chunked == T=1 == Independent FP64 Ref)
// =============================================================================
static void test_gdn_prefill_stateful() {
  SplitMix64 rng(777ULL);
  for (uint32_t dk : {64u, 128u}) {
    const uint32_t T = 37u;
    const uint32_t HK = 2u;
    const uint32_t HV = 4u;
    const uint32_t DV = dk;

    std::vector<float> Q(T * HK * dk), K(T * HK * dk), V(T * HV * DV), G(T * HV), B(T * HV);
    for (auto& x : Q) x = rng.next_f32(-0.25f, 0.25f);
    for (auto& x : K) x = rng.next_f32(-0.25f, 0.25f);
    for (auto& x : V) x = rng.next_f32(-0.5f, 0.5f);
    for (auto& x : G) x = rng.next_f32(0.5f, 0.98f);
    for (auto& x : B) x = rng.next_f32(0.05f, 0.8f);

    std::vector<float> st_init(HV * dk * DV);
    for (auto& x : st_init) x = rng.next_f32(-0.1f, 0.1f);

    std::vector<float> st_full = st_init;
    std::vector<float> Y_full(T * HV * DV, 0.0f);
    cpu_ref_gdn_prefill_stateful_fp32(Q.data(), K.data(), V.data(), G.data(), B.data(),
                                      st_full.data(), Y_full.data(), T, HK, HV, dk, DV);

    const uint32_t T1 = 13u, T2 = T - T1;
    std::vector<float> st_chk = st_init;
    std::vector<float> Y_chk(T * HV * DV, 0.0f);
    cpu_ref_gdn_prefill_stateful_fp32(Q.data(), K.data(), V.data(), G.data(), B.data(),
                                      st_chk.data(), Y_chk.data(), T1, HK, HV, dk, DV);
    cpu_ref_gdn_prefill_stateful_fp32(Q.data() + T1 * HK * dk, K.data() + T1 * HK * dk,
                                      V.data() + T1 * HV * DV, G.data() + T1 * HV,
                                      B.data() + T1 * HV, st_chk.data(),
                                      Y_chk.data() + T1 * HV * DV, T2, HK, HV, dk, DV);

    std::vector<float> st_inc = st_init;
    std::vector<float> Y_inc(T * HV * DV, 0.0f);
    for (uint32_t ti = 0u; ti < T; ++ti) {
      cpu_ref_gdn_prefill_stateful_fp32(Q.data() + ti * HK * dk, K.data() + ti * HK * dk,
                                        V.data() + ti * HV * DV, G.data() + ti * HV,
                                        B.data() + ti * HV, st_inc.data(),
                                        Y_inc.data() + ti * HV * DV, 1u, HK, HV, dk, DV);
    }

    std::vector<double> st64(st_init.begin(), st_init.end());
    std::vector<double> Y64(T * HV * DV, 0.0);
    const uint32_t ratio = HV / HK;
    for (uint32_t ti = 0u; ti < T; ++ti) {
      for (uint32_t hv = 0u; hv < HV; ++hv) {
        const uint32_t hk = hv / ratio;
        double* st = st64.data() + static_cast<size_t>(hv) * dk * DV;
        for (uint32_t v = 0u; v < DV; ++v) {
          double kv = 0.0;
          for (uint32_t k = 0u; k < dk; ++k) {
            st[k * DV + v] *= static_cast<double>(G[ti * HV + hv]);
            kv += st[k * DV + v] * static_cast<double>(K[(ti * HK + hk) * dk + k]);
          }
          const double delta = (static_cast<double>(V[(ti * HV + hv) * DV + v]) - kv) *
                               static_cast<double>(B[ti * HV + hv]);
          double yv = 0.0;
          for (uint32_t k = 0u; k < dk; ++k) {
            st[k * DV + v] += static_cast<double>(K[(ti * HK + hk) * dk + k]) * delta;
            yv += st[k * DV + v] * static_cast<double>(Q[(ti * HK + hk) * dk + k]);
          }
          Y64[(ti * HV + hv) * DV + v] = yv;
        }
      }
    }

    for (size_t i = 0; i < Y_full.size(); ++i) {
      CHECK(Y_full[i] == Y_chk[i]);
      CHECK(Y_full[i] == Y_inc[i]);
      CHECK(std::fabs(static_cast<double>(Y_full[i]) - Y64[i]) < 1e-5);
    }
    for (size_t i = 0; i < st_full.size(); ++i) {
      CHECK(st_full[i] == st_chk[i] && st_full[i] == st_inc[i]);
      CHECK(std::fabs(static_cast<double>(st_full[i]) - st64[i]) < 1e-5);
    }
  }

  ++g_tests_passed;
  std::printf(
      "[PASS] 01 gdn_prefill_stateful_fp32 (DK=64/128: full == chunked == T=1 == FP64 ref)\n");
}

// =============================================================================
// Test 2: QSA Prefill Online-Softmax SDPA + Radix-Select + BF16 Round-Before-Gate (MAJOR 1)
// =============================================================================
static void verify_qsa_case(uint32_t pos0, uint32_t T, uint32_t budget) {
  const uint32_t nq = 4u;
  const uint32_t nkv = 2u;
  const uint32_t gqa = nq / nkv;
  const uint32_t hd = 32u;
  const uint32_t idx_nh = 2u;
  const uint32_t idx_hd = 16u;
  const uint32_t kpool = 4u;
  const uint32_t seq_tot = pos0 + T;
  const uint32_t n_pools_all = seq_tot / kpool;
  const uint32_t top_m = budget / kpool;

  SplitMix64 rng(100000ULL + static_cast<uint64_t>(seq_tot) * 31ULL + pos0);
  std::vector<uint16_t> q_bf(T * nq * hd);
  std::vector<uint16_t> k_bf(seq_tot * nkv * hd);
  std::vector<uint16_t> v_bf(seq_tot * nkv * hd);
  std::vector<float> qp_gate(T * nq * 2u * hd);
  for (auto& x : q_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-1.0f, 1.0f));
  for (auto& x : k_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-1.0f, 1.0f));
  for (auto& x : v_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-1.0f, 1.0f));
  for (auto& x : qp_gate) x = rng.next_f32(-2.0f, 2.0f);

  std::vector<float> idx_q(T * idx_nh * idx_hd);
  std::vector<float> idx_kp(std::max(1u, n_pools_all) * idx_hd);
  for (auto& x : idx_q) x = rng.next_f32(-1.0f, 1.0f);
  for (auto& x : idx_kp) x = rng.next_f32(-1.0f, 1.0f);

  std::vector<int32_t> sel_pools;
  const int32_t* sp_ptr = nullptr;
  if (seq_tot > budget) {
    sel_pools.resize(T * top_m);
    cpu_ref_qsa_prefill_select_pools(idx_q.data(), idx_kp.data(), sel_pools.data(), T, pos0, idx_nh,
                                     idx_hd, kpool, budget);
    sp_ptr = sel_pools.data();
  }

  std::vector<float> o_online(T * nq * hd, 0.0f);
  cpu_ref_qsa_prefill_sdpa_online_bf16(q_bf.data(), k_bf.data(), v_bf.data(), qp_gate.data(),
                                       sp_ptr, o_online.data(), T, pos0, nq, nkv, hd, kpool,
                                       budget);

  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  const double inv_sq_idx = 1.0 / std::sqrt(static_cast<double>(idx_hd));
  std::vector<uint32_t> check_ts;
  for (uint32_t cand : {0u, 1u, T / 2u, T > 0u ? T - 1u : 0u}) {
    if (cand < T) check_ts.push_back(cand);
  }
  if (budget > pos0 && (budget - pos0) < T) {
    const uint32_t bt = budget - pos0;
    if (bt > 0u) check_ts.push_back(bt - 1u);
    check_ts.push_back(bt);
    if (bt + 1u < T) check_ts.push_back(bt + 1u);
  }
  std::sort(check_ts.begin(), check_ts.end());
  check_ts.erase(std::unique(check_ts.begin(), check_ts.end()), check_ts.end());

  for (uint32_t t : check_ts) {
    const uint32_t q_pos = pos0 + t;
    const uint32_t q_len = q_pos + 1u;
    std::vector<uint8_t> mask(seq_tot, 0u);
    if (seq_tot <= budget || q_len <= budget) {
      for (uint32_t k = 0u; k <= q_pos; ++k) mask[k] = 1u;
    } else {
      const uint32_t n_valid = q_len / kpool;
      std::vector<float> pscores(n_valid, 0.0f);
      for (uint32_t p = 0u; p < n_valid; ++p) {
        float s = 0.0f;
        for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
          float dot = 0.0f;
          for (uint32_t d = 0u; d < idx_hd; ++d) {
            dot = std::fma(idx_q[(t * idx_nh + ih) * idx_hd + d], idx_kp[p * idx_hd + d], dot);
          }
          if (dot > 0.0f) s += dot * static_cast<float>(inv_sq_idx);
        }
        pscores[p] = s;
      }
      const auto top_p = cpu_radix_select_topm(pscores, top_m);
      CHECK(top_p.size() == top_m);
      for (int32_t p : top_p) {
        for (uint32_t m = 0u; m < kpool; ++m) mask[static_cast<uint32_t>(p) * kpool + m] = 1u;
      }
      const uint32_t tail_lo = n_valid * kpool;
      for (uint32_t k = tail_lo; k <= q_pos; ++k) mask[k] = 1u;
      uint32_t active_cnt = 0u;
      for (uint32_t k = 0u; k < seq_tot; ++k) {
        if (k > q_pos) CHECK(mask[k] == 0u);
        active_cnt += mask[k];
      }
      CHECK(active_cnt == top_m * kpool + (q_len - tail_lo));
    }

    for (uint32_t h = 0u; h < nq; ++h) {
      const uint32_t kh = h / gqa;
      std::vector<double> scores(seq_tot, -1e300);
      double mx = -1e300;
      for (uint32_t k = 0u; k < seq_tot; ++k) {
        if (!mask[k]) continue;
        double dot = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) {
          dot += static_cast<double>(erallm::bf16_u16_to_f32(q_bf[(t * nq + h) * hd + d])) *
                 static_cast<double>(erallm::bf16_u16_to_f32(k_bf[(k * nkv + kh) * hd + d]));
        }
        scores[k] = dot * scale;
        if (scores[k] > mx) mx = scores[k];
      }
      double lsum = 0.0;
      std::vector<double> out_d(hd, 0.0);
      for (uint32_t k = 0u; k < seq_tot; ++k) {
        if (!mask[k]) continue;
        const double p = std::exp(scores[k] - mx);
        lsum += p;
        for (uint32_t d = 0u; d < hd; ++d) {
          out_d[d] +=
              p * static_cast<double>(erallm::bf16_u16_to_f32(v_bf[(k * nkv + kh) * hd + d]));
        }
      }
      for (uint32_t d = 0u; d < hd; ++d) {
        const float gate_v = qp_gate[((t * nq + h) * 2u + 1u) * hd + d];
        const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(gate_v)));
        const float attn_bf16 = erallm::bf16_round_f32_host(static_cast<float>(out_d[d] / lsum));
        const float ref_v =
            erallm::bf16_round_f32_host(static_cast<float>(static_cast<double>(attn_bf16) * sig));
        const float got_v = o_online[(t * nq + h) * hd + d];
        const float tol = std::fmax(1e-4f, 0.01f * std::fabs(ref_v));
        CHECK(std::fabs(got_v - ref_v) <= tol);
      }
    }
  }
}

static void test_qsa_prefill_sdpa_boundaries_and_bf16_gate() {
  constexpr uint32_t BUDGET = 2048u;
  verify_qsa_case(/*pos0=*/0u, /*T=*/1u, BUDGET);
  verify_qsa_case(/*pos0=*/0u, /*T=*/16u, BUDGET);
  verify_qsa_case(/*pos0=*/0u, /*T=*/64u, BUDGET);
  verify_qsa_case(/*pos0=*/2040u, /*T=*/8u, BUDGET);
  verify_qsa_case(/*pos0=*/2040u, /*T=*/9u, BUDGET);
  verify_qsa_case(/*pos0=*/2000u, /*T=*/100u, BUDGET);
  verify_qsa_case(/*pos0=*/2480u, /*T=*/20u, BUDGET);
  verify_qsa_case(/*pos0=*/0u, /*T=*/2048u, BUDGET);
  verify_qsa_case(/*pos0=*/0u, /*T=*/2049u, BUDGET);

  // Astra MAJOR 1 exact counterexample:
  // Equal softmax weights on v0=1.0, v1=1.0078125 -> avg=1.00390625 -> BF16 RNE rounds to 1.0;
  // 1.0 * sigmoid(0.125) -> BF16 0.53125 (without inner BF16 rounding it drifted to 0.53515625!).
  const std::vector<uint16_t> q_zero = {0u, 0u};
  const std::vector<uint16_t> k_zero = {0u, 0u};
  const std::vector<uint16_t> v_pair = {
      erallm::f32_to_bf16_u16_rne(1.0f),
      erallm::f32_to_bf16_u16_rne(1.0078125f),
  };
  const std::vector<float> qp_gate = {0.0f, 0.125f, 0.0f, 0.125f};
  std::vector<float> out_pair(2u, 0.0f);
  cpu_ref_qsa_prefill_sdpa_online_bf16(
      q_zero.data(), k_zero.data(), v_pair.data(), qp_gate.data(), nullptr, out_pair.data(),
      /*T=*/2u, /*pos0=*/0u, /*nq=*/1u, /*nkv=*/1u, /*hd=*/1u, /*kpool=*/4u, /*budget=*/2048u);
  CHECK(out_pair[1] == 0.53125f);
  CHECK(out_pair[1] != 0.53515625f);

  // Radix-select tie-breaking check
  std::vector<float> tied_scores(625u, 1.25f);
  tied_scores[10] = 5.0f;
  tied_scores[400] = 5.0f;
  tied_scores[624] = -0.0f;
  tied_scores[0] = -2.5f;
  tied_scores[3] = 3.0f;
  const auto rx = cpu_radix_select_topm(tied_scores, 512u);
  CHECK(rx.size() == 512u);
  std::vector<int32_t> sorted_rx = rx;
  std::sort(sorted_rx.begin(), sorted_rx.end());
  std::vector<int32_t> expected_set = {3, 10, 400};
  for (int32_t i = 0; i < 625 && expected_set.size() < 512u; ++i) {
    if (tied_scores[static_cast<size_t>(i)] == 1.25f) expected_set.push_back(i);
  }
  std::sort(expected_set.begin(), expected_set.end());
  CHECK(sorted_rx == expected_set);

  ++g_tests_passed;
  std::printf(
      "[PASS] 02 qsa_prefill_sdpa (boundaries + radix ties + MAJOR-1 BF16 0.53125 vs "
      "0.53515625)\n");
}

// =============================================================================
// Test 3: Argmax Finite-Only Filter Parity (MINOR 1)
// =============================================================================
static void test_argmax_finite_only() {
  const float pos_inf = std::numeric_limits<float>::infinity();
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  CHECK(cpu_ref_argmax_f32({1.0f, pos_inf}) == 0u);
  CHECK(cpu_ref_argmax_f32({pos_inf, neg_inf, qnan, -5.0f}) == 3u);
  CHECK(cpu_ref_argmax_f32({pos_inf, qnan}) == 0u);
  CHECK(cpu_ref_argmax_f32({2.0f, 3.5f, 3.5f, 1.0f}) == 1u);
  ++g_tests_passed;
  std::printf(
      "[PASS] 03 argmax_finite_only ([1.0, +inf] -> 0, non-finite ignored, lowest-idx tie)\n");
}
#include "test_cpu_components_part2.h"
