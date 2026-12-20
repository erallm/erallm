// Textual continuation of test_probit_gpu.cu (split to satisfy the 800-line source limit).
// Included exactly once by test_probit_gpu.cu; not a standalone header.

namespace {

constexpr uint32_t TOPK_K10 = K + 2u;

// Independent FP64 host golden for double-boundary K10 (exact 32-pt antithetic QMC average of
// top-8 softmax weights over the 4 boundary logits, plus optional C1 Hermite taper to Ref k9).
std::vector<float> k10_host_golden_f64_bf16(const float* row_lg, float sigma, float tau,
                                            bool taper_on, float taper_lo) {
  static constexpr double kQmcHalf[16][4] = {
      {-0.232906401, -0.712804854, -1.100437403, -1.278355479},
      {-0.748881221,  0.386901706, -0.388793945, -0.622937977},
      { 0.581886351, -1.477847576,  0.291923821, -0.287849098},
      {-1.182724714, -0.261540025,  0.883507788,  0.165167317},
      { 0.300042003,  0.986863375, -1.965705276,  0.598059714},
      {-0.476831436, -0.936134219, -0.841788888,  0.982689679},
      { 1.138751626,  0.091369152, -0.193347573, -2.134204388},
      {-1.538500905,  1.271099687,  0.262566328, -0.981409311},
      {-0.009501562, -2.263042450,  1.063658714, -0.692525804},
      {-0.761382222, -0.573919296, -1.750908256, -0.323454112},
      { 1.007992029,  0.791809142, -0.552478254,  0.335286796},
      {-1.099966884, -1.380220890, -0.168532684,  0.481663793},
      { 0.665305197,  0.157291681,  0.687599778,  1.323871851},
      {-0.020299850,  0.992438495,  1.308547139, -1.691880226},
      { 1.403579593, -0.789222300, -1.334086299, -1.048858166},
      {-2.108914614, -0.015090885, -0.773033559, -0.618417919},
  };
  double ex[TOPK_K10];
  double mx = static_cast<double>(row_lg[0]);
  for (uint32_t k = 1u; k < TOPK_K10; ++k) mx = std::max(mx, static_cast<double>(row_lg[k]));
  for (uint32_t k = 0u; k < TOPK_K10; ++k) ex[k] = std::exp(static_cast<double>(row_lg[k]) - mx);
  double s_safe = 0.0;
  for (uint32_t k = 0u; k < K - 2u; ++k) s_safe += ex[k];

  // Direct 32-draw average (independent of the 6-pair device factorization).
  std::vector<double> w_k10(TOPK_K10, 0.0);
  for (int m = 0; m < 32; ++m) {
    const double sgn = (m < 16) ? 1.0 : -1.0;
    const int r = (m < 16) ? m : (m - 16);
    double v[4];
    for (int j = 0; j < 4; ++j) v[j] = static_cast<double>(row_lg[6 + j]) + sgn * sigma * kQmcHalf[r][j];
    int i1 = 0;
    for (int j = 1; j < 4; ++j) if (v[j] > v[i1]) i1 = j;
    int i2 = (i1 == 0) ? 1 : 0;
    for (int j = 0; j < 4; ++j) if (j != i1 && v[j] > v[i2]) i2 = j;
    const double z = s_safe + ex[6 + i1] + ex[6 + i2];
    for (uint32_t k = 0u; k < K - 2u; ++k) w_k10[k] += (ex[k] / z) / 32.0;
    w_k10[6 + i1] += (ex[6 + i1] / z) / 32.0;
    w_k10[6 + i2] += (ex[6 + i2] / z) / 32.0;
  }
  const double d9 = std::max(0.0, static_cast<double>(row_lg[7]) - static_cast<double>(row_lg[8]));
  const double d10 = std::max(0.0, static_cast<double>(row_lg[7]) - static_cast<double>(row_lg[9]));
  std::vector<double> w_out = w_k10;
  if (taper_on && d10 / sigma > taper_lo) {
    const double t10 = std::min(1.0, (d10 / sigma - taper_lo) / (tau - taper_lo));
    const double h10 = t10 * t10 * (3.0 - 2.0 * t10);
    double q9 = 0.5 * (1.0 + std::erf(d9 / (2.0 * sigma)));
    if (d9 / sigma > taper_lo) {
      const double t9 = std::min(1.0, (d9 / sigma - taper_lo) / (tau - taper_lo));
      const double h9 = t9 * t9 * (3.0 - 2.0 * t9);
      q9 = std::min(1.0, q9 + h9 * (1.0 - q9));
    }
    const double smk = s_safe + ex[6] + ex[7];
    const double sm1 = s_safe + ex[6] + ex[8];
    std::vector<double> w_k9(TOPK_K10, 0.0);
    for (uint32_t k = 0u; k < K - 1u; ++k) w_k9[k] = ex[k] * (q9 / smk + (1.0 - q9) / sm1);
    w_k9[7] = q9 * ex[7] / smk;
    w_k9[8] = (1.0 - q9) * ex[8] / sm1;
    for (uint32_t k = 0u; k < TOPK_K10; ++k) w_out[k] = (1.0 - h10) * w_k10[k] + h10 * w_k9[k];
  }
  std::vector<float> out(TOPK_K10, 0.0f);
  for (uint32_t k = 0u; k < TOPK_K10; ++k) out[k] = bf16_to_f32_h(f32_to_bf16_h(static_cast<float>(w_out[k])));
  return out;
}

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
      const auto gold = k10_host_golden_f64_bf16(&lg[static_cast<size_t>(m) * NE], sigma, tau,
                                                 true, taper_lo);
      for (uint32_t k = 0u; k < TOPK_K10; ++k) {
        const uint16_t got_b = f32_to_bf16_h(dec_wts[db + k]);
        const uint16_t exp_b = f32_to_bf16_h(gold[k]);
        const int diff_ulp = std::abs(static_cast<int>(got_b) - static_cast<int>(exp_b));
        ok = ok && (dec_ids[db + k] == static_cast<int32_t>(k)) && (diff_ulp <= 1);
      }
      if (m == 3u) {
        const auto untapered = k10_host_golden_f64_bf16(&lg[static_cast<size_t>(m) * NE], sigma,
                                                        tau, false, 0.0f);
        ok = ok && (dec_wts[db + 9u] > 0.0f) && (dec_wts[db + 9u] < untapered[9u] * 0.75f);
      } else {
        ok = ok && (dec_wts[db + 8u] > 0.0f) && (dec_wts[db + 9u] > 0.0f);
      }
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
