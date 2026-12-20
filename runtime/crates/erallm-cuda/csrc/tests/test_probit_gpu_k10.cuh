// Textual continuation of test_probit_gpu.cu (split to satisfy the 800-line source limit).
// Included exactly once by test_probit_gpu.cu; not a standalone header.

namespace {

constexpr uint32_t TOPK_K10 = K + 2u;

// (f) Multi-boundary Top-(K+2) probit (`FLAG_K10`), optional C1 taper, decode == prefill, stats (0/1/2),
//     and launcher parameter rejection (`FLAG_CHEAP | FLAG_K10`, `topk != 10`).
void check_k10_taper_and_stats() {
  // 4 rows with sigma = 1.0, tau = 2.0, taper_lo = 1.0:
  //   row 0: out-of-band (d9=2.5, d10=3.0) -> 0 extra
  //   row 1: single-boundary k9 (d9=0.5, d10=2.5) -> 1 extra
  //   row 2: double-boundary untapered (d9=0.25, d10=0.5 <= taper_lo) -> 2 extra
  //   row 3: double-boundary tapered (d9=0.5, d10=1.5 in (taper_lo, tau)) -> 2 extra
  constexpr uint32_t M = 4u;
  const float d9s[M] = {2.5f, 0.5f, 0.25f, 0.5f};
  const float d10s[M] = {3.0f, 2.5f, 0.5f, 1.5f};
  std::vector<float> lg(static_cast<size_t>(M) * NE, -20.0f), sh(M, 0.25f);
  std::vector<uint16_t> lgb(lg.size(), f32_to_bf16_h(-20.0f)), shb(M, f32_to_bf16_h(0.25f));
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t e = 0u; e < K; ++e) {
      const float v = (e < 6u) ? 2.5f : ((e == 6u) ? 1.5f : 1.0f);
      lg[static_cast<size_t>(m) * NE + e] = v;
      lgb[static_cast<size_t>(m) * NE + e] = f32_to_bf16_h(v);
    }
    const float v8 = 1.0f - d9s[m];
    const float v9 = 1.0f - d10s[m];
    lg[static_cast<size_t>(m) * NE + 8u] = v8;
    lgb[static_cast<size_t>(m) * NE + 8u] = f32_to_bf16_h(v8);
    lg[static_cast<size_t>(m) * NE + 9u] = v9;
    lgb[static_cast<size_t>(m) * NE + 9u] = f32_to_bf16_h(v9);
  }
  const float sigma = 1.0f, tau = 2.0f, taper_lo = 1.0f;
  const uint32_t flags = probit::FLAG_K10 | probit::FLAG_TAPER;
  Dev<float> d_lg(lg), d_sh(sh);
  Dev<uint16_t> d_lgb(lgb), d_shb(shb);
  Dev<int32_t> d_ids(static_cast<size_t>(M) * (TOPK_K10 + 1u));
  Dev<float> d_wts(static_cast<size_t>(M) * (TOPK_K10 + 1u));
  Dev<int32_t> p_ids(static_cast<size_t>(M) * TOPK_K10);
  Dev<float> p_wts(static_cast<size_t>(M) * TOPK_K10), p_g(M);
  Dev<unsigned long long> d_stats(std::vector<unsigned long long>{0ULL, 0ULL});
  d_ids.poison();
  d_wts.poison();
  p_ids.poison();
  p_wts.poison();

  // Launcher guards: CHEAP|K10 and K10 with topk=9 must be rejected before launch.
  bool ok = (q4dec::launch_router_topk_plus_shared_probit_m(
                 d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE, TOPK_K10, sigma, tau,
                 probit::FLAG_CHEAP | probit::FLAG_K10, 0.0f, nullptr, 0) == cudaErrorInvalidValue);
  ok = ok && (q4dec::launch_router_topk_plus_shared_probit_m(
                  d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE, TOPK_P, sigma, tau, probit::FLAG_K10,
                  0.0f, nullptr, 0) == cudaErrorInvalidValue);

  CK(q4dec::launch_router_topk_plus_shared_probit_m(d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE,
                                                    TOPK_K10, sigma, tau, flags, taper_lo,
                                                    d_stats.p, 0));
  CK(q4pre::launch_moe_prefill_router_topk_probit(d_lgb.p, d_shb.p, p_ids.p, p_wts.p, p_g.p, M, NE,
                                                  TOPK_K10, sigma, tau, flags, taper_lo, d_stats.p,
                                                  0));
  CK(cudaDeviceSynchronize());
  const auto dec_ids = d_ids.down(), pre_ids = p_ids.down();
  const auto dec_wts = d_wts.down(), pre_wts = p_wts.down();
  const auto st = d_stats.down();
  ok = ok && (st[0] == 10ULL && st[1] == 8ULL);

  // Compare against hard top-8 (row 0) and Ref k9+taper (row 1).
  const DecodeOut hard = run_decode_hard(lg, sh, M);
  const DecodeOut ref9 = run_decode_probit(lg, sh, M, sigma, tau, probit::FLAG_TAPER, taper_lo);
  for (uint32_t m = 0u; m < M && ok; ++m) {
    const size_t db = static_cast<size_t>(m) * (TOPK_K10 + 1u);
    const size_t pb = static_cast<size_t>(m) * TOPK_K10;
    ok = ok && (dec_ids[db + TOPK_K10] == static_cast<int32_t>(NE));
    float wsum = 0.0f;
    for (uint32_t k = 0u; k < TOPK_K10; ++k) {
      ok = ok && (pre_ids[pb + k] == dec_ids[db + k]) &&
           (fbits(pre_wts[pb + k]) == fbits(dec_wts[db + k]));
      wsum += dec_wts[db + k];
    }
    ok = ok && (std::fabs(wsum - 1.0f) < 0.02f);
    if (m == 0u) {
      for (uint32_t k = 0u; k < K; ++k) {
        ok = ok && (dec_ids[db + k] == hard.ids[k]) &&
             (fbits(dec_wts[db + k]) == fbits(hard.wts[k]));
      }
      ok = ok && (dec_ids[db + 8u] == probit::SENTINEL_EID) && (fbits(dec_wts[db + 8u]) == 0u) &&
           (dec_ids[db + 9u] == probit::SENTINEL_EID) && (fbits(dec_wts[db + 9u]) == 0u);
    } else if (m == 1u) {
      const size_t rb = static_cast<size_t>(m) * (TOPK_P + 1u);
      for (uint32_t k = 0u; k < TOPK_P; ++k) {
        ok = ok && (dec_ids[db + k] == ref9.ids[rb + k]) &&
             (fbits(dec_wts[db + k]) == fbits(ref9.wts[rb + k]));
      }
      ok = ok && (dec_ids[db + 9u] == probit::SENTINEL_EID) && (fbits(dec_wts[db + 9u]) == 0u);
    } else {
      ok = ok && (dec_ids[db + 8u] == 8) && (dec_wts[db + 8u] > 0.0f) &&
           (dec_ids[db + 9u] == 9) && (dec_wts[db + 9u] > 0.0f);
    }
  }
  // sigma == 0 under FLAG_K10 matches hard top-8 bit-exact with sentinels in slots 8 & 9.
  CK(q4dec::launch_router_topk_plus_shared_probit_m(d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE,
                                                    TOPK_K10, 0.0f, tau, flags, taper_lo, nullptr,
                                                    0));
  CK(cudaDeviceSynchronize());
  const auto z_ids = d_ids.down();
  const auto z_wts = d_wts.down();
  for (uint32_t m = 0u; m < M && ok; ++m) {
    const size_t db = static_cast<size_t>(m) * (TOPK_K10 + 1u);
    const size_t hb = static_cast<size_t>(m) * (K + 1u);
    for (uint32_t k = 0u; k < K; ++k) {
      ok = ok && (z_ids[db + k] == hard.ids[hb + k]) &&
           (fbits(z_wts[db + k]) == fbits(hard.wts[hb + k]));
    }
    ok = ok && (z_ids[db + 8u] == probit::SENTINEL_EID) && (fbits(z_wts[db + 8u]) == 0u) &&
         (z_ids[db + 9u] == probit::SENTINEL_EID) && (fbits(z_wts[db + 9u]) == 0u);
  }
  report(ok, "(f) K10 multi-boundary QMC + C1 taper + stats (0/1/2) + guards (decode == prefill)");
}

}  // namespace
