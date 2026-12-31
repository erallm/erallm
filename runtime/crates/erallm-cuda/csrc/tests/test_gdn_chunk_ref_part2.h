// Textual continuation of test_gdn_chunk_ref.h (split to satisfy the 800-line source limit).
// Included exactly once by test_gdn_chunk_ref.h; not a standalone header.

inline bool test_compare_rejects_nan() {
  const std::vector<float> z{0.0f}, n{std::numeric_limits<float>::quiet_NaN()},
      f{std::numeric_limits<float>::infinity()};
  const bool ok = compare_finite(z, z, 0.0f, "nan-unit", nullptr, true) &&
                  !compare_finite(n, z, 1.0f, "nan-unit", nullptr, true) &&
                  !compare_finite(z, n, 1.0f, "nan-unit", nullptr, true) &&
                  !compare_finite(n, n, 1.0f, "nan-unit", nullptr, true) &&
                  !compare_finite(f, f, 1.0f, "nan-unit", nullptr, true);
  if (!ok) std::fprintf(stderr, "[FAIL] compare_finite accepted a non-finite 1-element vector\n");
  return ok;
}

struct Case {
  uint32_t T, DK, DV;
  float g_lo, g_hi;
  const char* name;
};

inline void l2norm_rows(std::vector<float>& x, uint32_t dim, float scale) {
  for (size_t r = 0u; r < x.size() / dim; ++r) {
    double ss = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) ss += static_cast<double>(x[r * dim + d]) * x[r * dim + d];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6)) * scale;
    for (uint32_t d = 0u; d < dim; ++d) x[r * dim + d] *= inv;
  }
}

struct Inputs {
  uint32_t T, HK, HV, DK, DV;
  std::vector<float> Q, K, V, G, B, S0;
  Inputs(uint32_t t, uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv)
      : T(t),
        HK(hk),
        HV(hv),
        DK(dk),
        DV(dv),
        Q(static_cast<size_t>(t) * hk * dk),
        K(Q.size()),
        V(static_cast<size_t>(t) * hv * dv),
        G(static_cast<size_t>(t) * hv),
        B(G.size()),
        S0(static_cast<size_t>(hv) * dk * dv) {}
  void randomize(SplitMix64& rng, float g_lo, float g_hi) {
    for (auto& x : Q) x = rng.next_f32(-1.0f, 1.0f);
    for (auto& x : K) x = rng.next_f32(-1.0f, 1.0f);
    l2norm_rows(Q, DK, 1.0f / std::sqrt(float(DK)));
    l2norm_rows(K, DK, 1.0f);
    for (auto& x : V) x = rng.next_f32(-1.0f, 1.0f);
    for (auto& x : G) x = rng.next_f32(g_lo, g_hi);
    for (auto& x : B) x = rng.next_f32(0.05f, 0.95f);
    for (auto& x : S0) x = rng.next_f32(-0.5f, 0.5f);
  }
  void reference(std::vector<float>& s, std::vector<float>& y) const {
    s = S0;
    y.assign(V.size(), 0.0f);
    cpu_ref_gdn_prefill_prod_fp32(Q.data(), K.data(), V.data(), G.data(), B.data(), s.data(),
                                  y.data(), T, HK, HV, DK, DV);
  }
  uint32_t chunked(std::vector<float>& s, std::vector<float>& y, MmaQuant m, bool guard = true,
                   uint32_t* tiles = nullptr, bool use_padded_endpoint = false,
                   float* max_key_decay_out = nullptr, int legacy_scan = 0,
                   uint32_t probe_chunk = ~0u, uint32_t* kf_obs_out = nullptr) const {
    s = S0;
    y.assign(V.size(), 0.0f);
    return cpu_chunk_wy_gdn_prefill(
        Q.data(), K.data(), V.data(), G.data(), B.data(), s.data(), y.data(), T, HK, HV, DK, DV, m,
        guard, tiles, use_padded_endpoint, max_key_decay_out, legacy_scan, probe_chunk, kf_obs_out);
  }
};

inline bool run_case(const Case& cs, uint64_t seed, float worst[4], uint32_t& fb, uint32_t& tiles) {
  SplitMix64 rng(seed);
  Inputs in(cs.T, 2u, 4u, cs.DK, cs.DV);
  in.randomize(rng, cs.g_lo, cs.g_hi);
  std::vector<float> s_ref, y_ref, s, y;
  in.reference(s_ref, y_ref);
  const MmaQuant modes[4] = {MmaQuant::kFp32, MmaQuant::kOzaki2, MmaQuant::kFp16Raw,
                             MmaQuant::kBf16};
  const float tol[4] = {1e-4f, 1e-4f, 2e-3f, 2e-2f};
  bool ok = true;
  for (uint32_t mi = 0u; mi < 4u; ++mi) {
    const uint32_t n_fb = in.chunked(s, y, modes[mi], true, mi == 1u ? &tiles : nullptr);
    if (mi == 1u) fb += n_fb;
    float ey = 0.0f, es = 0.0f;
    const bool pass = compare_finite(y, y_ref, tol[mi], cs.name, &ey) &&
                      compare_finite(s, s_ref, tol[mi], cs.name, &es);
    worst[mi] = std::max(worst[mi], std::max(ey, es));
    if (!pass) {
      std::fprintf(stderr, "[FAIL] gdn_chunk %s mode=%u: max_abs Y=%.3e S=%.3e (tol %.1e)\n",
                   cs.name, mi, ey, es, tol[mi]);
      ok = false;
    }
  }
  return ok;
}

inline bool run_exact_regression(const Inputs& in, const char* name) {
  std::vector<float> s_ref, y_ref, s, y, s_bad, y_bad;
  in.reference(s_ref, y_ref);
  const uint32_t fb = in.chunked(s, y, MmaQuant::kOzaki2, true);
  in.chunked(s_bad, y_bad, MmaQuant::kFp16Raw, false);
  const bool exact = compare_finite(y, y_ref, 0.0f, name) && compare_finite(s, s_ref, 0.0f, name);
  bool zero = true;
  for (const float x : s) zero = zero && (x == 0.0f);
  const bool unguarded_fails = !(compare_finite(y_bad, y_ref, 0.0f, name, nullptr, true) &&
                                 compare_finite(s_bad, s_ref, 0.0f, name, nullptr, true));
  float bad_s = 0.0f;
  for (const float x : s_bad) bad_s = std::isfinite(x) ? std::max(bad_s, std::fabs(x)) : x;
  std::printf(
      "      %s: fallback tiles=%u, guarded exact=%d S_final==0 %d | raw-fp16 unguarded "
      "max|S|=%.6g fails=%d\n",
      name, fb, exact ? 1 : 0, zero ? 1 : 0, bad_s, unguarded_fails ? 1 : 0);
  return exact && zero && unguarded_fails && fb > 0u;
}

inline bool gdn_chunk_edge_regressions() {
  SplitMix64 rng(9001ULL);
  bool ok = true;
  {  // S=0, K=0, beta=0.5, V=131072 on the last token -> FP16 U overflow (inf * 0 = NaN) unguarded
    Inputs in(70u, 1u, 1u, 64u, 64u);
    in.randomize(rng, 0.3f, 0.999f);
    std::fill(in.K.begin(), in.K.end(), 0.0f);
    std::fill(in.B.begin(), in.B.end(), 0.5f);
    std::fill(in.S0.begin(), in.S0.end(), 0.0f);
    std::fill(in.V.end() - in.DV, in.V.end(), 131072.0f);
    ok = run_exact_regression(in, "fp16-u-overflow V=131072 last token") && ok;
  }
  {  // S[0,0]=32776 (> kMaxOp=64) -> fallback exact 0 (raw FP16 leaves residual 8)
    Inputs in(128u, 1u, 1u, 64u, 64u);
    in.randomize(rng, 0.3f, 0.999f);
    std::fill(in.K.begin(), in.K.end(), 0.0f);
    std::fill(in.G.begin(), in.G.end(), 1.0f);
    std::fill(in.S0.begin(), in.S0.end(), 0.0f);
    std::fill(in.V.begin(), in.V.begin() + in.DV, 0.0f);
    in.S0[0] = 32776.0f;
    in.K[0] = 1.0f;
    in.B[0] = 1.0f;
    ok = run_exact_regression(in, "large-state S=32776 e0 erase") && ok;
  }
  {  // exact g=0 reset lost through log(1e-30) floor unguarded
    Inputs in(96u, 1u, 1u, 64u, 64u);
    in.randomize(rng, 0.3f, 0.999f);
    std::fill(in.K.begin(), in.K.end(), 0.0f);
    std::fill(in.G.begin(), in.G.end(), 1.0f);
    std::fill(in.S0.begin(), in.S0.end(), 1.0f);
    in.G[0] = 0.0f;
    ok = run_exact_regression(in, "exact-zero g=0 reset") && ok;
  }
  {  // 6- and 8-token tails; assert positive target-tail obs and kf <= 1.
    const float tail8[8] = {
        std::exp(-16.0f), 1.0f, 1.0f - 0x1p-21f, 1.0f, 1.0f - 0x1p-21f, 1.0f, 1.0f, 1.0f};
    for (uint32_t tlen : {6u, 8u}) {
      Inputs in(64u + tlen, 1u, 1u, 64u, 64u);
      in.randomize(rng, 0.3f, 0.999f);
      std::copy(tail8, tail8 + tlen, in.G.begin() + 64);
      std::vector<float> s_ref, y_ref, s, y, s_leg, y_leg;
      in.reference(s_ref, y_ref);
      float actual_kf = 0.0f, legacy_kf = 0.0f;
      uint32_t obs = 0u, leg_obs = 0u;
      const uint32_t fb =
          in.chunked(s, y, MmaQuant::kOzaki2, true, nullptr, false, &actual_kf, 0, 1u, &obs);
      (void)in.chunked(s_leg, y_leg, MmaQuant::kOzaki2, true, nullptr, tlen == 6u, &legacy_kf, 1,
                       1u, &leg_obs);
      const bool le1 = (obs > 0u) && (actual_kf <= 1.0f);
      const bool leg_gt1 = (leg_obs > 0u) && (legacy_kf > 1.0f);
      float ey = 0.0f, es = 0.0f;
      const bool par = compare_finite(y, y_ref, 1e-4f, "tail-kf", &ey) &&
                       compare_finite(s, s_ref, 1e-4f, "tail-kf", &es);
      std::printf(
          "      tail-kf c_len=%u: tail obs=%u kf=%.9g (<=1 %d) | legacy kf=%.9g (>1 %d)"
          " | fb=%u Y=%.3e S=%.3e\n",
          tlen, obs, actual_kf, le1 ? 1 : 0, legacy_kf, leg_gt1 ? 1 : 0, fb, ey, es);
      ok = le1 && leg_gt1 && par && (fb == 0u) && ok;
    }
  }
  {  // Targeted numerical edge regressions (compact zero-init helper)
    auto zero_in = [](uint32_t T, float g = 1.0f, float b = 0.0f) {
      Inputs in(T, 1u, 1u, 64u, 64u);
      std::fill(in.Q.begin(), in.Q.end(), 0.0f);
      std::fill(in.K.begin(), in.K.end(), 0.0f);
      std::fill(in.V.begin(), in.V.end(), 0.0f);
      std::fill(in.G.begin(), in.G.end(), g);
      std::fill(in.B.begin(), in.B.end(), b);
      std::fill(in.S0.begin(), in.S0.end(), 0.0f);
      return in;
    };
    const float F = std::numeric_limits<float>::max();
    const float inv_s2 = 1.0f / std::sqrt(2.0f);
    {  // FLT_MAX rows 6..9 = [F,F,F,-F], keys=0.5 -> 8-group prod tree avoids overflow & fma(0,-inf,0) NaN.
      Inputs in = zero_in(64u, 1.0f, 0.5f);
      in.S0[6u * in.DV] = F;
      in.S0[7u * in.DV] = F;
      in.S0[8u * in.DV] = F;
      in.S0[9u * in.DV] = -F;
      in.K[6u] = 0.5f;
      in.K[7u] = 0.5f;
      in.K[8u] = 0.5f;
      in.K[9u] = 0.5f;
      in.V[0u] = F;
      std::vector<float> s_ref, y_ref, s, y, s_ser = in.S0, y_ser(in.V.size(), 0.0f);
      in.reference(s_ref, y_ref);
      const uint32_t fb = in.chunked(s, y, MmaQuant::kOzaki2, true);
      cpu_ref_gdn_prefill_stateful_fp32(in.Q.data(), in.K.data(), in.V.data(), in.G.data(),
                                        in.B.data(), s_ser.data(), y_ser.data(), in.T, in.HK, in.HV,
                                        in.DK, in.DV);
      const bool exact = compare_finite(y, y_ref, 0.0f, "fltmax-tree") &&
                         compare_finite(s, s_ref, 0.0f, "fltmax-tree");
      const bool ser_bad = !compare_finite(s_ser, s_ref, 0.0f, "fltmax-serial", nullptr, true);
      std::printf("      fltmax 8-group tree: fb=%u exact=%d (serial NaN=%d)\n", fb, exact ? 1 : 0,
                  ser_bad ? 1 : 0);
      ok = exact && ser_bad && fb > 0u && ok;
    }
    {  // V_new=-127.96875 -> Ozaki-2 splits exactly (-128 + 1/32), preserving S=1/32, Y=1/256.
      Inputs in = zero_in(64u);
      in.S0[0u] = 128.0f;
      in.K[63u * in.DK] = 1.0f;
      in.B[63u] = 1.0f;
      in.V[63u * in.DV] = 1.0f / 32.0f;
      in.Q[63u * in.DK] = 1.0f / 8.0f;
      std::vector<float> s_ref, y_ref, s, y, s_bad, y_bad;
      in.reference(s_ref, y_ref);
      const uint32_t fb = in.chunked(s, y, MmaQuant::kOzaki2, true);
      in.chunked(s_bad, y_bad, MmaQuant::kFp16Raw, false);
      const bool exact = compare_finite(y, y_ref, 0.0f, "ozaki2-split") &&
                         compare_finite(s, s_ref, 0.0f, "ozaki2-split") &&
                         (s[0u] == 1.0f / 32.0f) && (y[63u * in.DV] == 1.0f / 256.0f);
      const bool raw_fails =
          !compare_finite(s_bad, s_ref, 2e-3f, "ozaki2-split-raw", nullptr, true);
      std::printf(
          "      ozaki2-split V_new=-127.96875: fb=%u exact=%d S=%.6g Y=%.6g | raw-fp16 S=%.6g "
          "fails=%d\n",
          fb, exact ? 1 : 0, s[0u], y[63u * in.DV], s_bad[0u], raw_fails ? 1 : 0);
      ok = exact && raw_fails && ok;
    }
    {  // V=64 (inside kMaxOp) & V=256 (fallback) with k=[1/sqrt(2),1/sqrt(2)] vs raw-fp16 >2e-3 fail.
      for (float vv : {64.0f, 256.0f}) {
        Inputs in = zero_in(64u);
        in.K[63u * in.DK] = inv_s2;
        in.K[63u * in.DK + 1u] = inv_s2;
        in.B[63u] = 0.5f;
        in.V[63u * in.DV] = vv;
        std::vector<float> s_ref, y_ref, s, y, s_raw, y_raw;
        in.reference(s_ref, y_ref);
        const uint32_t fb = in.chunked(s, y, MmaQuant::kOzaki2, true);
        in.chunked(s_raw, y_raw, MmaQuant::kFp16Raw, false);
        float es = 0.0f, ey = 0.0f, es_raw = 0.0f;
        const bool par = compare_finite(y, y_ref, 1e-4f, "ozaki2-diagk", &ey) &&
                         compare_finite(s, s_ref, 1e-4f, "ozaki2-diagk", &es);
        const bool raw_fails =
            !compare_finite(s_raw, s_ref, 2e-3f, "ozaki2-diagk-raw", &es_raw, true);
        const bool fb_ok = (vv <= kMaxOp) ? (fb == 0u) : (fb > 0u && es == 0.0f);
        std::printf(
            "      ozaki2-diagk V=%.0f k=1/sqrt(2): Ozaki2 fb=%u err_S=%.3e | raw-fp16 err=%.3e "
            "fails=%d\n",
            vv, fb, es, es_raw, raw_fails ? 1 : 0);
        ok = par && raw_fails && fb_ok && ok;
      }
    }
    {  // FP32 decay rounding S0=2050 & FP32 log-prefix absorption (G[0..31]=2^-98, G[33..63]=1-2^-13+2^-18).
      Inputs in = zero_in(64u, 1.0f - 0x1p-24f);
      in.S0[0u] = 2050.0f;
      std::vector<float> s_ref, y_ref, s, y, s_bad, y_bad;
      in.reference(s_ref, y_ref);
      const uint32_t fb = in.chunked(s, y, MmaQuant::kOzaki2, true);
      in.chunked(s_bad, y_bad, MmaQuant::kOzaki2, false);
      float e_bad = 0.0f, ey7 = 0.0f, es7 = 0.0f, e7_leg = 0.0f;
      const bool exact = compare_finite(y, y_ref, 0.0f, "decay-s2050") &&
                         compare_finite(s, s_ref, 0.0f, "decay-s2050");
      const bool bad_fails = !compare_finite(s_bad, s_ref, 2e-3f, "decay-s2050-bad", &e_bad, true);
      std::printf("      decay S0=2050: fb=%u exact=%d | unguarded err=%.6g fails=%d\n", fb,
                  exact ? 1 : 0, e_bad, bad_fails ? 1 : 0);
      ok = exact && bad_fails && (fb > 0u) && ok;
      Inputs in7 = zero_in(65u, 1.0f);
      for (uint32_t t = 0u; t < 32u; ++t) in7.G[t] = 0x1p-98f;
      for (uint32_t t = 33u; t < 64u; ++t) in7.G[t] = 1.0f - 0x1p-13f + 0x1p-18f;
      in7.K[32u * in7.DK] = 1.0f;
      in7.V[32u * in7.DV] = 1.0f;
      in7.B[32u] = 1.0f;
      in7.Q[64u * in7.DK] = 1.0f;
      in7.reference(s_ref, y_ref);
      const uint32_t fb7 = in7.chunked(s, y, MmaQuant::kOzaki2, true);
      (void)in7.chunked(s_bad, y_bad, MmaQuant::kOzaki2, true, nullptr, false, nullptr, 2);
      const bool ok7 = compare_finite(y, y_ref, 1e-5f, "fp64-gcum", &ey7) &&
                       compare_finite(s, s_ref, 1e-5f, "fp64-gcum", &es7);
      const bool leg7_fails = !compare_finite(y_bad, y_ref, 2e-3f, "fp64-gcum-f32", &e7_leg, true);
      std::printf("      fp64-gcum: fb=%u err_Y=%.3e err_S=%.3e | legacy-f32gc err=%.6g fails=%d\n",
                  fb7, ey7, es7, e7_leg, leg7_fails ? 1 : 0);
      ok = ok7 && leg7_fails && (fb7 == 0u) && ok;
      for (float dv : {-0x1p-17f, 0x1p-17f}) {  // T=2048 G=1 S0=-48 per-token FP32 FMA rounding
        Inputs in8 = zero_in(2048u, 1.0f, 0x1p-13f);
        in8.S0[0u] = -48.0f;
        for (uint32_t t = 0u; t < 2048u; ++t) {
          in8.K[t * in8.DK] = 0x1p-12f;
          in8.V[t * in8.DV] = 63.98828125f + dv;
        }
        in8.reference(s_ref, y_ref);
        const uint32_t fb8 = in8.chunked(s, y, MmaQuant::kOzaki2, true);
        (void)in8.chunked(s_bad, y_bad, MmaQuant::kOzaki2, false);
        float e8_bad = 0.0f;
        const bool ex8 =
            compare_finite(y, y_ref, 0.0f, "g1-fma") && compare_finite(s, s_ref, 0.0f, "g1-fma");
        const bool bad8 = !compare_finite(s_bad, s_ref, 2e-3f, "g1-fma-bad", &e8_bad, true);
        std::printf("      g1-fma dv=%+.1e: fb=%u exact=%d | unguarded err=%.6g fails=%d\n", dv,
                    fb8, ex8 ? 1 : 0, e8_bad, bad8 ? 1 : 0);
        ok = ex8 && (dv < 0.0f || bad8) && (fb8 >= 32u) && ok;
      }
      {  // T=139264 = 68x2048 launches (U=2^-26 under FTZ) + T=128 S0[0,0]=65 partial-tile rewind
        Inputs seg = zero_in(2048u, 1.0f, 0x1p-26f);
        for (uint32_t t = 0u; t < 2048u; ++t) {
          seg.Q[t * seg.DK] = 1.0f;
          seg.K[t * seg.DK] = 1.0f;
          seg.V[t * seg.DV] = 1.0f;
        }
        std::vector<float> s9_ref = seg.S0, s9_naive = seg.S0, s9_eng = seg.S0,
                           y9_ref(seg.V.size()), y9_naive(seg.V.size()), y9_eng(seg.V.size());
        const bool gate_ok = erallm::gdn_chunk_prefill_allowed(0, 2048u, 2048u) &&
                             !erallm::gdn_chunk_prefill_allowed(0, 139264u, 2048u) &&
                             !erallm::gdn_chunk_prefill_allowed(2048, 2048u, 2048u);
        const bool allow9 = erallm::gdn_chunk_prefill_allowed(0, 139264u, 2048u);
        for (uint32_t seg_i = 0u; seg_i < 68u; ++seg_i) {
          cpu_ref_gdn_prefill_prod_fp32(seg.Q.data(), seg.K.data(), seg.V.data(), seg.G.data(),
                                        seg.B.data(), s9_ref.data(), y9_ref.data(), seg.T, seg.HK,
                                        seg.HV, seg.DK, seg.DV);
          (void)cpu_chunk_wy_gdn_prefill(
              seg.Q.data(), seg.K.data(), seg.V.data(), seg.G.data(), seg.B.data(), s9_naive.data(),
              y9_naive.data(), seg.T, seg.HK, seg.HV, seg.DK, seg.DV, MmaQuant::kOzaki2Ftz, true);
          if (allow9)
            (void)cpu_chunk_wy_gdn_prefill(
                seg.Q.data(), seg.K.data(), seg.V.data(), seg.G.data(), seg.B.data(), s9_eng.data(),
                y9_eng.data(), seg.T, seg.HK, seg.HV, seg.DK, seg.DV, MmaQuant::kOzaki2Ftz, true);
          else
            cpu_ref_gdn_prefill_prod_fp32(seg.Q.data(), seg.K.data(), seg.V.data(), seg.G.data(),
                                          seg.B.data(), s9_eng.data(), y9_eng.data(), seg.T, seg.HK,
                                          seg.HV, seg.DK, seg.DV);
        }
        float e9_naive = 0.0f;
        const bool ex9 = compare_finite(y9_eng, y9_ref, 0.0f, "single-launch-gate") &&
                         compare_finite(s9_eng, s9_ref, 0.0f, "single-launch-gate");
        const bool naive_fails =
            !compare_finite(s9_naive, s9_ref, 2e-3f, "single-launch-naive", &e9_naive, true);
        Inputs in9m = zero_in(128u, 1.0f);
        in9m.S0[0u] = 65.0f;
        in9m.reference(s_ref, y_ref);
        const uint32_t fb9m = in9m.chunked(s, y, MmaQuant::kOzaki2, true);
        const bool ex9m = compare_finite(y, y_ref, 0.0f, "partial-rewind") &&
                          compare_finite(s, s_ref, 0.0f, "partial-rewind") && (fb9m == 2u);
        std::printf(
            "      single-launch T=139264 gate=%d exact=%d | naive err=%.6g fails=%d || "
            "partial-rewind fb=%u exact=%d\n",
            gate_ok ? 1 : 0, ex9 ? 1 : 0, e9_naive, naive_fails ? 1 : 0, fb9m, ex9m ? 1 : 0);
        ok = gate_ok && ex9 && naive_fails && ex9m && ok;
      }
    }
    {  // T=65 lookahead catches non-contractive, large-Q, and FP32 rounding-midpoint tails.
      Inputs in4 = zero_in(65u), in5 = zero_in(65u), in6 = zero_in(65u);
      in4.K[63u * in4.DK] = 1.0f;
      in4.B[63u] = 1.0f;
      in4.V[63u * in4.DV] = 0x1p-26f;
      in4.K[64u * in4.DK] = 1024.0f;
      in4.B[64u] = 1.0f;
      for (uint32_t t = 0u; t < 64u; ++t) {
        in5.K[t * in5.DK + t] = 1.0f;
        in5.B[t] = 1.0f;
        in5.V[t * in5.DV] = 0x1p-26f;
      }
      std::fill(in5.Q.begin() + 64u * in5.DK, in5.Q.end(), 16384.0f);
      in6.K[63u * in6.DK] = 1.0f;
      in6.B[63u] = 1.0f;
      in6.V[63u * in6.DV] = 0x1p-26f;
      in6.K[64u * in6.DK] = 1.5f;
      in6.B[64u] = 0.5f;
      in6.V[64u * in6.DV] = 16384.0f + 3.0f * 0x1p-9f;
      in6.Q[64u * in6.DK] = 8.0f;
      const std::pair<const Inputs*, const char*> tails[3] = {{&in4, "lookahead-noncontractive"},
                                                              {&in5, "lookahead-large-q"},
                                                              {&in6, "lookahead-midpoint"}};
      for (const auto& tc : tails) {
        std::vector<float> s_ref, y_ref, s, y;
        tc.first->reference(s_ref, y_ref);
        const uint32_t fb = tc.first->chunked(s, y, MmaQuant::kOzaki2, true);
        const bool exact =
            compare_finite(y, y_ref, 0.0f, tc.second) && compare_finite(s, s_ref, 0.0f, tc.second);
        std::printf("      %s T=65 lookahead: fb=%u exact=%d Y[64]=%.9g S[0]=%.9g\n", tc.second, fb,
                    exact ? 1 : 0, y[64u * tc.first->DV], s[0u]);
        ok = exact && (fb >= 4u) && ok;
      }
      // FTZ MMA subnormal test: unguarded Ozaki-2 FTZ exact via scaled lo; guarded K[1]=2^-26 stays <= 2e-3.
      Inputs in15 = zero_in(64u, 1.0f);
      in15.B[0u] = 1.0f;
      in15.V[0u] = 64.0f;
      in15.K[0u] = 1.0f;
      in15.K[1u] = 3.0f * 0x1p-16f;
      std::vector<float> s15_ref, y15_ref, s15, y15;
      in15.reference(s15_ref, y15_ref);
      (void)in15.chunked(s15, y15, MmaQuant::kOzaki2Ftz, false);
      ok =
          compare_finite(s15, s15_ref, 0.0f, "ozaki2-ftz") && (s15[in15.DV] == 0.0029296875f) && ok;
      in15.K[1u] = 0x1p-26f;
      in15.reference(s15_ref, y15_ref);
      (void)in15.chunked(s15, y15, MmaQuant::kOzaki2Ftz, true);
      ok = compare_finite(s15, s15_ref, 2e-3f, "ozaki2-sublo") && ok;
      // Higham gamma_128 bound + zero-init MMA eliminates RZ drift on S=8.125 (T=1024).
      float ah[128], al[128], bh[128], bl[128];
      double ex16 = 0.0, na = 0.0, nb = 0.0;
      for (int i = 0; i < 128; ++i) {
        const float av = (i == 0) ? 0.75f : 0x1p-13f, bv = (i == 0) ? 0.75f : 1.875f * 0x1p-13f;
        split_h(av, ah[i], al[i]);
        split_h(bv, bh[i], bl[i]);
        ex16 += double(av) * bv;
        na += double(av) * av;
        nb += double(bv) * bv;
      }
      ok = (std::fabs(ex16 - double(oz_dot(ah, al, bh, bl, 128u))) <=
            double(oz_err(std::sqrt(float(na)), std::sqrt(float(nb))))) &&
           ok;
      Inputs in17 = zero_in(1024u, 1.0f, 1.0f);
      in17.K[0u] = 1.0f;
      in17.V[0u] = 8.125f;
      for (uint32_t t = 64u; t < 1024u; ++t) in17.K[t * in17.DK] = 0x1p-13f * (1.0f + 0x1p-12f);
      std::vector<float> s17_ref, y17_ref, s17, y17;
      in17.reference(s17_ref, y17_ref);
      const uint32_t fb17 = in17.chunked(s17, y17, MmaQuant::kOzaki2Rz, true);
      ok = (fb17 == 0u) && (fma_mma(1.0f, 64.0f, -0x1p-49f, true) == std::nextafter(64.0f, 0.0f)) &&
           compare_finite(s17, s17_ref, 2e-4f, "ozaki2-rz") &&
           compare_finite(y17, y17_ref, 2e-4f, "ozaki2-rz") && ok;
    }
  }
  return ok;
}

// Arena: disabled/short-T (T<64) reserves 0 chunk scratch; eligible T>=64 is aligned, disjoint, and < 64 MiB delta at T=2048.
inline bool check_arena_chunk_scratch() {
  erallm::PrefillArenaDims ad{};
  ad.d = 2048u;
  ad.hc = 4u;
  ad.h_dim = 8192u;
  ad.hc_lr = 256u;
  ad.moe_i = 512u;
  ad.ne = 256u;
  ad.topk = 8u;
  ad.gdn_nv = 32u;
  ad.gdn_val_dim = 4096u;
  ad.gdn_conv_dim = 8192u;
  ad.gdn_dk = 128u;
  ad.ple_dim = 2048u;
  ad.has_ple_any = true;
  ad.qsa_nq = 16u;
  ad.qsa_nkv = 2u;
  ad.qsa_hd = 256u;
  ad.qsa_q_dim = 8192u;
  ad.qsa_kv_dim = 512u;
  ad.qsa_o_dim = 4096u;
  ad.idx_nh = 4u;
  ad.idx_hd = 128u;
  ad.idx_qk_dim = 640u;
  ad.idx_top_m = 512u;
  for (uint32_t T : {1u, 32u, 64u, 2048u}) {
    erallm::PrefillArenaDims off = ad;
    off.enable_gdn_chunk = false;
    const auto Loff = erallm::compute_prefill_arena_layout(off, T);
    if (Loff.gdn_ck_enabled) return false;
    if (T < 64u) {
      erallm::PrefillArenaDims on = ad;
      on.enable_gdn_chunk = true;
      const auto Lon = erallm::compute_prefill_arena_layout(on, T);
      if (Lon.gdn_ck_enabled || Lon.total_bytes != Loff.total_bytes) return false;
    }
  }
  for (uint32_t T : {64u, 137u, 2048u}) {
    erallm::PrefillArenaDims off = ad, on = ad;
    off.enable_gdn_chunk = false;
    on.enable_gdn_chunk = true;
    const auto L0 = erallm::compute_prefill_arena_layout(off, T),
               L = erallm::compute_prefill_arena_layout(on, T);
    const size_t tpad = ((T + 63u) / 64u) * 64u, n_chunks = tpad / 64u;
    const size_t yc_end = L.gdn_yc_off + static_cast<size_t>(T) * ad.gdn_val_dim * sizeof(float);
    const size_t gcum_end = L.gdn_ck_gcum_off + tpad * 32u * sizeof(double);
    const size_t w_end = L.gdn_ck_w_off + 2u * tpad * 32u * 128u * sizeof(uint16_t);
    const size_t sc_end = L.gdn_ck_sc_off + 2u * n_chunks * 32u * 128u * 128u * sizeof(uint16_t);
    const size_t norms_end = L.gdn_ck_norms_off + n_chunks * 32u * 4u * sizeof(float);
    const size_t done_end = L.gdn_ck_done_off + n_chunks * 32u * (128u / 32u);
    const bool aligned = ((L.gdn_ck_gcum_off | L.gdn_ck_uv_off | L.gdn_ck_sc_off |
                           L.gdn_ck_norms_off | L.gdn_ck_flag_off | L.gdn_ck_done_off) &
                          255u) == 0u;
    if (!L.gdn_ck_enabled || L.gdn_ck_gcum_off < yc_end || gcum_end > L.gdn_ck_uv_off ||
        L.gdn_mixed_qkv_off < yc_end || L.gdn_out_in_off < yc_end || w_end > L.gdn_ck_sc_off ||
        sc_end > L.gdn_ck_norms_off || norms_end > L.gdn_ck_flag_off ||
        L.gdn_ck_flag_off + n_chunks * 32u > L.gdn_ck_done_off || done_end > L.total_bytes ||
        !aligned) {
      std::fprintf(stderr, "gdn chunk arena overlap/alignment violation at T=%u\n", T);
      return false;
    }
    const size_t delta = L.total_bytes - L0.total_bytes;
    if (T == 2048u) {
      std::printf("      arena T=2048: total=%.2f MiB, chunk-scratch delta=%.2f MiB\n",
                  L.total_bytes / 1048576.0, delta / 1048576.0);
      if (delta >= 64ull * 1024ull * 1024ull) return false;
    }
  }
  // Dispatch cap: HV=65535 eligible; HV=65536 or HV%HK!=0 must reserve 0 WY scratch.
  erallm::PrefillArenaDims b65 = ad;
  b65.gdn_nk = 1u;
  b65.gdn_dk = 64u;
  b65.enable_gdn_chunk = true;
  b65.gdn_nv = 65535u;
  b65.gdn_val_dim = 65535u * 64u;
  b65.gdn_conv_dim = b65.gdn_val_dim + 128u;
  if (!erallm::compute_prefill_arena_layout(b65, 64u).gdn_ck_enabled) return false;
  b65.gdn_nv = 65536u;
  b65.gdn_val_dim = 65536u * 64u;
  b65.gdn_conv_dim = b65.gdn_val_dim + 128u;
  const auto L65_on = erallm::compute_prefill_arena_layout(b65, 64u);
  b65.enable_gdn_chunk = false;
  const auto L65_off = erallm::compute_prefill_arena_layout(b65, 64u);
  erallm::PrefillArenaDims bdiv = ad;
  bdiv.gdn_nk = 3u;
  bdiv.enable_gdn_chunk = true;
  return !L65_on.gdn_ck_enabled && L65_on.total_bytes == L65_off.total_bytes &&
         !erallm::compute_prefill_arena_layout(bdiv, 64u).gdn_ck_enabled;
}

inline bool run_all_gdn_chunk_tests() {
  const Case cases[] = {
      {64u, 128u, 128u, 0.3f, 0.999f, "T64"},
      {137u, 128u, 128u, 0.3f, 0.999f, "T137_tail"},
      {512u, 128u, 128u, 0.3f, 0.999f, "T512"},
      {137u, 128u, 128u, 0.9e-4f, 1.1e-4f, "T137_g1e-4"},
      {512u, 128u, 128u, 0.99985f, 0.99995f, "T512_g0.9999"},
      {137u, 64u, 64u, 0.3f, 0.999f, "T137_dk64"},
      {200u, 64u, 128u, 0.9e-4f, 0.9999f, "T200_dk64_mixed"},
  };
  float worst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t fb = 0u, tiles = 0u;
  bool ok = test_compare_rejects_nan();
  uint64_t seed = 4242ULL;
  for (const Case& cs : cases) ok = run_case(cs, seed++, worst, fb, tiles) && ok;
  std::printf(
      "      chunk-64 WY vs sequential (Y & S_final, S0 != 0): max_abs FP32=%.3e Ozaki2=%.3e "
      "RawFP16=%.3e BF16=%.3e | Ozaki2 fallback tiles %u/%u\n",
      worst[0], worst[1], worst[2], worst[3], fb, tiles);
  return gdn_chunk_edge_regressions() && ok && check_arena_chunk_scratch();
}
}  // namespace gdn_chunk_test
