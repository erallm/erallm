// Textual continuation of test_qsa_v2_ref.h (split to satisfy the 800-line source limit).
// Included exactly once by test_qsa_v2_ref.h; not a standalone header.

// out[r * D + d] = pre-rounding `o / l` of rows r < q_len; V is [cells, D].
template <typename ScoreFn>
inline void emu_union_block(const std::vector<UnionTile>& tiles, uint32_t q_len, uint32_t D,
                            ScoreFn score, const std::vector<float>& V, std::vector<float>& out,
                            UnionEmuOpts opt = {}) {
  float m[16], l[16];
  std::vector<float> o(16u * D, 0.0f);
  for (uint32_t r = 0u; r < 16u; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.0f;
  }
  for (const auto& tl : tiles) {
    float alpha[16], ph[16][16] = {}, pl[16][16] = {};
    for (uint32_t r = 0u; r < 16u; ++r) {
      alpha[r] = 1.0f;
      float sv[16] = {}, lanes[16];
      bool valid[16] = {}, any = false;
      for (uint32_t j = 0u; j < tl.n; ++j) {
        const bool in = r < q_len && ((tl.mask[j] >> r) & 1u) != 0u;
        sv[j] = in ? score(r, tl.cell[j]) : 0.0f;
        valid[j] = in && !qsa_is_neginf(sv[j]);
        any = any || valid[j];
      }
      if (!any) continue;
      for (uint32_t j = 0u; j < 16u; ++j) lanes[j] = valid[j] ? sv[j] : -INFINITY;
      for (uint32_t off = 8u; off > 0u; off >>= 1u) {
        float nx[16];
        for (uint32_t j = 0u; j < 16u; ++j) nx[j] = osm_max(lanes[j], lanes[j ^ off]);
        std::copy(nx, nx + 16, lanes);
      }
      const float m_new = osm_max(m[r], lanes[0]);
      alpha[r] = osm_weight(m[r], m_new);
      for (uint32_t j = 0u; j < 16u; ++j) {
        const float p = valid[j] ? osm_weight(sv[j], m_new) : 0.0f;
        ph[r][j] = bf16r(p);
        pl[r][j] = opt.two_plane ? bf16r(p - ph[r][j]) : 0.0f;
        lanes[j] = ph[r][j] + pl[r][j];
      }
      for (uint32_t off = 8u; off > 0u; off >>= 1u) {
        float nx[16];
        for (uint32_t j = 0u; j < 16u; ++j) nx[j] = lanes[j] + lanes[j ^ off];
        std::copy(nx, nx + 16, lanes);
      }
      l[r] = l[r] * alpha[r] + lanes[0];
      m[r] = m_new;
    }
    for (uint32_t r = 0u; r < 16u; ++r) {
      for (uint32_t d = 0u; d < D; ++d) {
        float acc = o[r * D + d] * alpha[r];
        for (uint32_t j = 0u; j < 16u; ++j)
          acc = std::fma(ph[r][j], (j < tl.n) ? V[tl.cell[j] * D + d] : 0.0f, acc);
        for (uint32_t j = 0u; j < 16u; ++j)
          acc = std::fma(pl[r][j], (j < tl.n) ? V[tl.cell[j] * D + d] : 0.0f, acc);
        o[r * D + d] = acc;
      }
    }
  }
  out.assign(static_cast<size_t>(q_len) * D, 0.0f);
  for (uint32_t r = 0u; r < q_len; ++r)
    for (uint32_t d = 0u; d < D; ++d) out[r * D + d] = o[r * D + d] * osm_inv_l(l[r]);
}

// Row r's keys in union visiting order (== the scalar kernel's pools-ascending-then-tail order).
inline std::vector<uint32_t> union_row_keys(const std::vector<UnionTile>& tiles, uint32_t r) {
  std::vector<uint32_t> keys;
  for (const auto& tl : tiles)
    for (uint32_t j = 0u; j < tl.n; ++j)
      if (((tl.mask[j] >> r) & 1u) != 0u) keys.push_back(tl.cell[j]);
  return keys;
}

template <typename ScoreFn>
inline float emu_scalar_pre(const std::vector<uint32_t>& keys, uint32_t r, ScoreFn score,
                            const std::vector<float>& V, uint32_t D, uint32_t d) {
  float m = -INFINITY, l = 0.0f, a = 0.0f;
  for (uint32_t c : keys) {
    const float s = score(r, c);
    if (qsa_is_neginf(s)) continue;
    const float m_new = osm_max(m, s);
    const float alpha = osm_weight(m, m_new);
    const float p = osm_weight(s, m_new);
    l = l * alpha + p;
    m = m_new;
    a = std::fma(p, V[c * D + d], a * alpha);
  }
  return a * osm_inv_l(l);
}

inline bool test_union_softmax_and_partition() {
  SplitMix64 rng(77u);
  constexpr uint32_t D = 16u;
  const uint32_t kpool = 4u, pos0 = 63u, q_len = 16u, top_m = 3u;
  uint32_t n_cmp = 0u, n_bf16_diff = 0u;
  double max_err = 0.0;
  for (int variant = 0; variant < 3; ++variant) {
    auto sel = make_sel_rows(rng, q_len, pos0, kpool, top_m);
    if (variant == 1)
      for (uint32_t j = 0u; j < top_m; ++j)
        sel[j] = static_cast<int32_t>(13u + j);  // row 0 late pools
    const auto tiles = emu_union_tiles(sel, 0u, q_len, pos0, kpool, top_m);
    auto score = [&](uint32_t r, uint32_t c) -> float {
      if (variant == 2 && r == 5u)
        return -3e37f + static_cast<float>(c % 3u) * 1e37f;  // ~-1e37..-3e37
      if (variant == 2 && (c % 7u) == 0u) return -1e38f;
      return std::sin(static_cast<float>(r * 131u + c * 17u)) * 4.0f;
    };
    std::vector<float> V(static_cast<size_t>(pos0 + q_len) * D), got;
    for (auto& x : V) x = bf16r(rng.next_f32(-1.0f, 1.0f));
    emu_union_block(tiles, q_len, D, score, V, got);
    for (uint32_t r = 0u; r < q_len; ++r) {
      const auto keys = union_row_keys(tiles, r);
      V2_CHECK(!keys.empty());
      double mx = -1e300, den = 0.0;
      for (uint32_t c : keys) mx = std::max(mx, static_cast<double>(score(r, c)));
      for (uint32_t c : keys) den += std::exp(static_cast<double>(score(r, c)) - mx);
      for (uint32_t d = 0u; d < D; ++d) {
        double ref = 0.0;
        for (uint32_t c : keys)
          ref += std::exp(static_cast<double>(score(r, c)) - mx) / den * V[c * D + d];
        const float pre = got[r * D + d];
        const float sc = emu_scalar_pre(keys, r, score, V, D, d);
        max_err = std::max(max_err, std::fabs(static_cast<double>(pre) - ref));
        V2_CHECK(std::isfinite(pre) && std::fabs(static_cast<double>(pre) - ref) <= 2e-5);
        V2_CHECK(std::fabs(pre - sc) <= 2e-5f);
        // Final BF16 outputs match the scalar kernel bit-for-bit except rare 1-ulp straddles of a
        // BF16 rounding midpoint (two-plane P keeps ~16 mantissa bits of each weight).
        ++n_cmp;
        const float ob = bf16r(bf16r(pre) * sigm(0.3f)), os = bf16r(bf16r(sc) * sigm(0.3f));
        if (ob != os) {
          ++n_bf16_diff;
          V2_CHECK(std::fabs(qsa_f32_bits(ob) - static_cast<double>(qsa_f32_bits(os))) == 65536.0);
        }
      }
    }
  }
  std::printf("      union two-plane P: max |o/l - fp64| = %.3g, bf16 diffs vs scalar = %u / %u\n",
              max_err, n_bf16_diff, n_cmp);
  // Fixed seed, 768 outputs incl. the extreme-score rows (-1e38 keys, -1e37..-3e37 row): exactly one
  // adjacent-BF16 straddle (variant 2, row 11), the remaining 767 are bit-exact.
  V2_CHECK(n_cmp == 768u && n_bf16_diff <= 1u);
  // Dense/sparse partition: rows [0, t_sp) have q_len <= budget, rows [t_sp, T) q_len > budget and pick == top_m.
  for (uint32_t budget : {16u, 2048u}) {
    for (uint32_t pos0 = 0u; pos0 <= 2060u; pos0 += (budget == 16u ? 1u : 7u)) {
      for (uint32_t T = 1u; T <= 64u; ++T) {
        const uint32_t t_sp = prefill_first_sparse_row(pos0, T, budget);
        V2_CHECK(t_sp <= T);
        if (t_sp > 0u) V2_CHECK(pos0 + t_sp <= budget);
        if (t_sp < T) {
          V2_CHECK(pos0 + t_sp + 1u > budget && (t_sp == 0u || pos0 + t_sp == budget));
          for (uint32_t kp : {1u, 4u, 16u}) V2_CHECK((pos0 + t_sp + 1u) / kp >= budget / kp);
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 5. GQA-8 decode split-S + reduce_v2 vs baseline mirror (bit-exact) and multi-row verify vs oracle
// ---------------------------------------------------------------------------------------------------
struct PartAcc {
  float a[256];
  float m, l;
};

// v2 per-key step of `gqa_consume_tile`: -inf skipped, osm_* weights (shared with the kernel).
inline void emu_step_v2(PartAcc& acc, float score, const float* v) {
  if (qsa_is_neginf(score)) return;
  const float m_new = osm_max(acc.m, score);
  const float alpha = osm_weight(acc.m, m_new);
  const float p = osm_weight(score, m_new);
  acc.l = acc.l * alpha + p;
  acc.m = m_new;
  for (uint32_t d = 0u; d < 256u; ++d) acc.a[d] = std::fma(p, v[d], acc.a[d] * alpha);
}

// One warp (lanes own dims lane*8..lane*8+7) over keys [t0, t1); v2 = osm_* (m0 = -inf), else m=-1e38 sentinel.
inline void emu_part(const float* q, const std::vector<float>& K, const std::vector<float>& V,
                     uint32_t t0, uint32_t t1, bool v2, PartAcc& acc) {
  for (float& x : acc.a) x = 0.0f;
  acc.m = v2 ? -INFINITY : -1e38f;
  acc.l = 0.0f;
  for (uint32_t ti = t0; ti < t1; ++ti) {
    float lane_dot[32];
    for (uint32_t ln = 0u; ln < 32u; ++ln) {
      float dot = 0.0f;
      for (uint32_t e = 0u; e < 8u; ++e)
        dot = std::fma(q[ln * 8u + e] * 0.0625f, K[ti * 256u + ln * 8u + e], dot);
      lane_dot[ln] = dot;
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
      float nx[32];
      for (uint32_t ln = 0u; ln < 32u; ++ln) nx[ln] = lane_dot[ln] + lane_dot[ln ^ off];
      std::copy(nx, nx + 32, lane_dot);
    }
    const float score = lane_dot[0];
    if (v2) {
      emu_step_v2(acc, score, &V[ti * 256u]);
      continue;
    }
    const float m_new = std::max(acc.m, score);
    const float alpha = (acc.m > -1e37f) ? std::exp(acc.m - m_new) : 0.0f;
    const float p = std::exp(score - m_new);
    acc.l = acc.l * alpha + p;
    acc.m = m_new;
    for (uint32_t d = 0u; d < 256u; ++d) acc.a[d] = std::fma(p, V[ti * 256u + d], acc.a[d] * alpha);
  }
}

// v2 mirrors `k_qsa_decode_reduce_v2` (osm_*: -inf splits skipped, NaN propagates); else baseline.
inline void emu_reduce(const std::vector<PartAcc>& parts, const float* gate, bool v2, float* out) {
  float m_max = v2 ? -INFINITY : -1e38f;
  for (const auto& pa : parts) m_max = v2 ? osm_max(m_max, pa.m) : std::max(m_max, pa.m);
  float l_tot = 0.0f, o[256] = {};
  for (const auto& pa : parts) {
    if (v2 ? qsa_is_neginf(pa.m) : (pa.l <= 0.0f)) continue;
    const float w = v2 ? osm_weight(pa.m, m_max) : std::exp(pa.m - m_max);
    l_tot += pa.l * w;
    for (uint32_t d = 0u; d < 256u; ++d) o[d] = std::fma(pa.a[d], w, o[d]);
  }
  const float inv_l = v2 ? osm_inv_l(l_tot) : ((l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f);
  for (uint32_t d = 0u; d < 256u; ++d) out[d] = bf16r((o[d] * inv_l) * sigm(gate[d]));
}

inline double oracle_attn(const float* q, const std::vector<float>& K, const std::vector<float>& V,
                          uint32_t n, uint32_t d) {
  std::vector<double> s(n);
  double mx = -1e300, den = 0.0, num = 0.0;
  for (uint32_t i = 0u; i < n; ++i) {
    double acc = 0.0;
    for (uint32_t e = 0u; e < 256u; ++e)
      acc += static_cast<double>(q[e] * 0.0625f) * K[i * 256u + e];
    s[i] = acc;
    mx = std::max(mx, acc);
  }
  for (uint32_t i = 0u; i < n; ++i) {
    const double w = std::exp(s[i] - mx);
    den += w;
    num += w * V[i * 256u + d];
  }
  return num / den;
}

inline bool test_gqa_decode_and_verify() {
  SplitMix64 rng(2024u);
  for (uint32_t gqa : {1u, 4u, 8u, 12u}) {
    const uint32_t nkv = 2u, nq = nkv * gqa;
    std::vector<int> seen(nq,
                          0);  // Grid (nkv, split_s, ceil(gqa/8)) x 8 warps covers every head once
    for (uint32_t kh = 0u; kh < nkv; ++kh)
      for (uint32_t grp = 0u; grp < (gqa + 7u) / 8u; ++grp)
        for (uint32_t w = 0u; w < 8u; ++w)
          if (grp * 8u + w < gqa) ++seen[kh * gqa + grp * 8u + w];
    for (int c : seen) V2_CHECK(c == 1);
    for (uint32_t total_n : {1u, 5u, 37u, 100u}) {
      for (uint32_t split_s : {1u, 4u, 32u}) {
        for (int extreme = 0; extreme < 2; ++extreme) {
          std::vector<float> K(total_n * 256u), V(total_n * 256u), q(256u), gate(256u);
          for (auto& x : K) x = bf16r(rng.next_f32(-1.0f, 1.0f));
          for (auto& x : V) x = bf16r(rng.next_f32(-1.0f, 1.0f));
          for (auto& x : gate) x = rng.next_f32(-2.0f, 2.0f);
          for (uint32_t e = 0u; e < 256u;
               ++e) {  // extreme: scores ~ -1e37 (baseline sentinel zone)
            q[e] = extreme ? -4e36f * (1.0f + 0.01f * rng.next_f32()) : rng.next_f32(-3.0f, 3.0f);
          }
          if (extreme)
            for (auto& x : K) x = std::fabs(x) + 0.25f;
          std::vector<PartAcc> pv(split_s), pb(split_s);
          for (uint32_t sp = 0u; sp < split_s; ++sp) {
            const uint32_t t0 = qsa_split_bound(total_n, sp, split_s);
            const uint32_t t1 = qsa_split_bound(total_n, sp + 1u, split_s);
            emu_part(q.data(), K, V, t0, t1, true, pv[sp]);
            emu_part(q.data(), K, V, t0, t1, false, pb[sp]);
          }
          float ov[256], ob[256];
          emu_reduce(pv, gate.data(), true, ov);
          emu_reduce(pb, gate.data(), false, ob);
          for (uint32_t d = 0u; d < 256u; d += 17u) {
            const double ref = oracle_attn(q.data(), K, V, total_n, d) * sigm(gate[d]);
            V2_CHECK(std::isfinite(ov[d]) &&
                     std::fabs(ov[d] - ref) <= 1.5e-2 + 1e-2 * std::fabs(ref));
            if (!extreme) V2_CHECK(std::memcmp(&ov[d], &ob[d], sizeof(float)) == 0);
          }
        }
      }
    }
  }
  // Multi-row verify: v2 sequential GQA warp + double-round epilogue vs baseline 4-warp strided merge vs oracle.
  for (uint32_t n_cells : {1u, 3u, 16u, 17u, 50u}) {
    std::vector<float> K(n_cells * 256u), V(n_cells * 256u), q(256u), gate(256u);
    for (auto& x : K) x = bf16r(rng.next_f32(-1.0f, 1.0f));
    for (auto& x : V) x = bf16r(rng.next_f32(-1.0f, 1.0f));
    for (auto& x : q) x = rng.next_f32(-3.0f, 3.0f);
    for (auto& x : gate) x = rng.next_f32(-2.0f, 2.0f);
    PartAcc acc;
    emu_part(q.data(), K, V, 0u, n_cells, true, acc);
    std::vector<PartAcc> w4(4u);
    for (uint32_t w = 0u; w < 4u; ++w) {  // baseline: warp w owns cells w, w+4, ...
      std::vector<float> Kw, Vw;
      for (uint32_t c = w; c < n_cells; c += 4u) {
        Kw.insert(Kw.end(), K.begin() + c * 256u, K.begin() + (c + 1u) * 256u);
        Vw.insert(Vw.end(), V.begin() + c * 256u, V.begin() + (c + 1u) * 256u);
      }
      emu_part(q.data(), Kw, Vw, 0u, static_cast<uint32_t>(Kw.size() / 256u), false, w4[w]);
    }
    float m_max = -1e30f, l_tot = 0.0f;
    for (const auto& pa : w4)
      if (pa.l > 0.0f) m_max = std::max(m_max, pa.m);
    for (const auto& pa : w4)
      if (pa.l > 0.0f) l_tot += pa.l * std::exp(pa.m - m_max);
    const float inv_v2 = osm_inv_l(acc.l);
    for (uint32_t d = 0u; d < 256u; d += 13u) {
      float ob = 0.0f;
      for (const auto& pa : w4)
        if (pa.l > 0.0f) ob += pa.a[d] * std::exp(pa.m - m_max);
      const float base = bf16r(bf16r(ob / l_tot) * sigm(gate[d]));
      const float v2o = bf16r(bf16r(acc.a[d] * inv_v2) * sigm(gate[d]));
      const double ref = oracle_attn(q.data(), K, V, n_cells, d) * sigm(gate[d]);
      V2_CHECK(std::fabs(v2o - ref) <= 1e-2 + 1e-2 * std::fabs(ref));
      V2_CHECK(std::fabs(v2o - base) <= 1e-2 + 1e-2 * std::fabs(ref));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 6. ERALLM_CUDA_QSA_V2 tri-state parser, Auto/On/Off init resolver, and workspace gating
// ---------------------------------------------------------------------------------------------------
inline bool test_env_and_workspace() {
  using w6env::Tri;
  V2_CHECK(w6env::parse_tri01("ERALLM_CUDA_QSA_V2", nullptr) == Tri::Auto &&
           w6env::parse_tri01("ERALLM_CUDA_QSA_V2", "") == Tri::Auto &&
           w6env::parse_tri01("ERALLM_CUDA_QSA_V2", "0") == Tri::Off &&
           w6env::parse_tri01("ERALLM_CUDA_QSA_V2", "1") == Tri::On);
  for (const char* bad : {"2", "-1", "true", " 1 ", "1 ", "01", "10", "on", "false"}) {
    bool threw = false;
    try {
      (void)w6env::parse_tri01("ERALLM_CUDA_QSA_V2", bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    V2_CHECK(threw);
  }
  // `read_init_env` tri-state + `ERALLM_CUDA_QSA_MMA=0` interaction (Auto yields cleanly; On throws).
  V2_CHECK(unsetenv("ERALLM_CUDA_QSA_V2") == 0 && unsetenv("ERALLM_CUDA_QSA_MMA") == 0);
  {
    const w6pre::InitEnv e = w6pre::read_init_env();
    V2_CHECK(e.qsa_v2 == Tri::Auto && e.kernel.qsa_mma);
  }
  V2_CHECK(setenv("ERALLM_CUDA_QSA_MMA", "0", 1) == 0);
  {
    const w6pre::InitEnv e = w6pre::read_init_env();
    V2_CHECK(e.qsa_v2 == Tri::Auto && !e.kernel.qsa_mma);
  }
  V2_CHECK(setenv("ERALLM_CUDA_QSA_V2", "0", 1) == 0);
  {
    const w6pre::InitEnv e = w6pre::read_init_env();
    V2_CHECK(e.qsa_v2 == Tri::Off && !e.kernel.qsa_mma);
  }
  V2_CHECK(setenv("ERALLM_CUDA_QSA_V2", "1", 1) == 0);
  {
    bool threw = false;
    try {
      (void)w6pre::read_init_env();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    V2_CHECK(threw);
  }
  V2_CHECK(unsetenv("ERALLM_CUDA_QSA_MMA") == 0);
  {
    const w6pre::InitEnv e = w6pre::read_init_env();
    V2_CHECK(e.qsa_v2 == Tri::On && e.kernel.qsa_mma);
  }
  V2_CHECK(unsetenv("ERALLM_CUDA_QSA_V2") == 0);

  // `bundle_has_qsa` + `qsa_v2_auto_eligible` + `resolve_qsa_v2_init`: Off/On/Auto x all-linear /
  // active-MTP / SM80+ / pre-SM80 / query error / ineligible geometry.
  const uint8_t all_lin[3] = {1u, 1u, 1u};
  const uint8_t hybrid_lin[3] = {1u, 0u, 1u};
  V2_CHECK(!w6pre::bundle_has_qsa(3u, all_lin, false) && w6pre::bundle_has_qsa(3u, all_lin, true) &&
           w6pre::bundle_has_qsa(3u, hybrid_lin, false) &&
           !w6pre::bundle_has_qsa(0u, nullptr, false) && w6pre::bundle_has_qsa(0u, nullptr, true));
  V2_CHECK(qsa_v2_auto_eligible(true, true, 256u, 16u, 2u, 4u, 2048u));
  V2_CHECK(!qsa_v2_auto_eligible(false, true, 256u, 16u, 2u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, false, 256u, 16u, 2u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 128u, 16u, 2u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 0u, 2u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 65536u, 2u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 16u, 0u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 16u, 3u, 4u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 16u, 2u, 0u, 2048u) &&
           !qsa_v2_auto_eligible(true, true, 256u, 16u, 2u, 4u, 3u));
  int req_n = 0, prb_n = 0;
  bool on = true;
  auto req_ok = [&] {
    ++req_n;
    return 0;
  };
  auto req_222 = [&] {
    ++req_n;
    return kCudaErrorUnsupportedPtxVersion;
  };
  auto prb_yes = [&](bool* sup, const char** why) {
    ++prb_n;
    *sup = true;
    *why = nullptr;
    return 0;
  };
  auto prb_no = [&](bool* sup, const char** why) {
    ++prb_n;
    *sup = false;
    *why = "sm75";
    return 0;
  };
  auto prb_err = [&](bool* sup, const char** why) {
    ++prb_n;
    *sup = false;
    *why = kQsaMmaQueryFailed;
    return 35;
  };
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Off, true, true, 256u, 16u, 2u, 4u, 2048u, req_ok,
                                      prb_yes, &on) == 0 &&
           !on && req_n == 0 && prb_n == 0);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::On, true, true, 256u, 16u, 2u, 4u, 2048u, req_ok, prb_no,
                                      &on) == 0 &&
           on && req_n == 1 && prb_n == 0);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::On, true, true, 256u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_yes, &on) == kCudaErrorUnsupportedPtxVersion &&
           !on && req_n == 2 && prb_n == 0);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, true, true, 256u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_yes, &on) == 0 &&
           on && req_n == 2 && prb_n == 1);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, true, true, 256u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_no, &on) == 0 &&
           !on && req_n == 2 && prb_n == 2);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, true, true, 256u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_err, &on) == 35 &&
           !on && req_n == 2 && prb_n == 3);
  // All-linear bundle without active MTP: Auto skips probe (0 calls, never fails on query error).
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, w6pre::bundle_has_qsa(3u, all_lin, false), true,
                                      256u, 16u, 2u, 4u, 2048u, req_222, prb_err, &on) == 0 &&
           !on && req_n == 2 && prb_n == 3);
  // All-linear bundle WITH active MTP: Auto probes (enables on SM80+, propagates query errors).
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, w6pre::bundle_has_qsa(3u, all_lin, true), true,
                                      256u, 16u, 2u, 4u, 2048u, req_222, prb_yes, &on) == 0 &&
           on && req_n == 2 && prb_n == 4);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, w6pre::bundle_has_qsa(3u, all_lin, true), true,
                                      256u, 16u, 2u, 4u, 2048u, req_222, prb_err, &on) == 35 &&
           !on && req_n == 2 && prb_n == 5);
  // Ineligible Auto (QSA_MMA=0 or hd != 256): OFF with 0 CUDA probe calls.
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, true, false, 256u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_err, &on) == 0 &&
           !on && req_n == 2 && prb_n == 5);
  V2_CHECK(w6pre::resolve_qsa_v2_init(Tri::Auto, true, true, 128u, 16u, 2u, 4u, 2048u, req_222,
                                      prb_err, &on) == 0 &&
           !on && req_n == 2 && prb_n == 5);
  V2_CHECK(!needs_unbounded_select(4096u) && needs_unbounded_select(4097u));
  for (uint32_t kpool : {1u, 2u, 4u, 8u}) {
    for (uint32_t max_seq : {64u, 2048u, 4096u * kpool - 1u, 4096u * kpool}) {
      const uint32_t max_pools = std::max(1u, max_seq / kpool);
      V2_CHECK(prefill_scores_cap(false, max_pools, max_seq) == 0u);
      for (uint32_t end = 1u; end <= max_seq; end += 997u)
        V2_CHECK(!needs_unbounded_select(end / kpool));
    }
  }
  V2_CHECK(prefill_scores_cap(false, 8192u, 32768u) == 1048576u);  // ctx32k @ kpool=4: 4 MiB
  V2_CHECK(prefill_scores_cap(true, 4u, 16u) == 64u);
  V2_CHECK(prefill_scores_cap(false, 2000000u, 8000000u) == 2000000u);  // one row > 4 MiB
  V2_CHECK(prefill_tile_rows(1048576u, 8192u, 4096u) == 128u &&
           prefill_tile_rows(100u, 101u, 8u) == 0u);
  V2_CHECK(prefill_tile_rows(2000000u, 2000000u, 64u) == 1u &&
           prefill_tile_rows(64u, 0u, 9u) == 9u);
  return true;
}

inline bool run_all_qsa_v2_tests() {
  return test_ordered_keys() && test_unbounded_radix_select() && test_tiled_prefill_select() &&
         test_union_merge_and_tail() && test_union_softmax_and_partition() &&
         test_gqa_decode_and_verify() && test_env_and_workspace();
}

#if defined(ERALLM_TEST_LINK_CABI)
// ctx32k passes C-ABI validation (former 4096-pool cap removed); invalid ERALLM_CUDA_QSA_V2 and
// ERALLM_CUDA_QSA_V2=1 + ERALLM_CUDA_QSA_MMA=0/false are rejected on every engine init before any CUDA call. `make_view(max_seq)` returns an otherwise-valid bundle view.
template <typename MakeView, typename CreateFn, typename DestroyFn>
inline bool run_cabi_qsa_v2_checks(MakeView make_view, CreateFn p_create, DestroyFn p_destroy) {
  char err[256] = {};
  for (const char* bad : {"2", "true"}) {
    V2_CHECK(setenv("ERALLM_CUDA_QSA_V2", bad, 1) == 0);
    const auto v = make_view(32768);
    erallm::validate_cuda_bundle_view(&v);
    err[0] = '\0';
    auto* eng = p_create(&v, err, sizeof(err));
    if (eng != nullptr) p_destroy(eng);
    V2_CHECK(eng == nullptr && std::strstr(err, "ERALLM_CUDA_QSA_V2") != nullptr);
  }
  // V2 is authoritative: an explicit ERALLM_CUDA_QSA_MMA=0 / false is rejected before any CUDA call.
  V2_CHECK(setenv("ERALLM_CUDA_QSA_V2", "1", 1) == 0);
  for (const char* off : {"0", "false"}) {
    V2_CHECK(setenv("ERALLM_CUDA_QSA_MMA", off, 1) == 0);
    const auto v = make_view(4096);
    err[0] = '\0';
    auto* eng = p_create(&v, err, sizeof(err));
    if (eng != nullptr) p_destroy(eng);
    V2_CHECK(eng == nullptr && std::strstr(err, "ERALLM_CUDA_QSA_MMA") != nullptr);
  }
  V2_CHECK(unsetenv("ERALLM_CUDA_QSA_MMA") == 0 && unsetenv("ERALLM_CUDA_QSA_V2") == 0);
#if defined(ERALLM_HAS_CUDA)
  // Linked launchers: misaligned Q/K/V and null buffers (incl. all-dense V2) rejected before any CUDA call.
  alignas(16) static uint16_t qkv[64];
  alignas(16) static float gate_o[8];
  static int32_t sel[4];
  V2_CHECK(q4qsa2::launch_qsa_prefill_sdpa_bf16_v2(qkv + 1, qkv + 8, qkv + 16, gate_o, sel, gate_o,
                                                   nullptr, 0u, 16u, 0u, 8u, 1u, 4u, 16u,
                                                   nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4qsa2::launch_qsa_prefill_sdpa_bf16_v2(qkv, qkv + 8, qkv + 16, nullptr, sel, gate_o,
                                                   nullptr, 0u, 16u, 0u, 8u, 1u, 4u, 16u,
                                                   nullptr) == cudaErrorInvalidValue);
  // R1 m2: mixed dense / sparse (T = 17 > budget 16), null union scratch with a large cap: rejected before the
  // capability probe (a 0-GPU probe would return a device error, not 1) and before the dense prefix.
  V2_CHECK(q4qsa2::launch_qsa_prefill_sdpa_bf16_v2(qkv, qkv + 8, qkv + 16, gate_o, sel, gate_o,
                                                   nullptr, size_t{1} << 20, 17u, 0u, 8u, 1u, 4u,
                                                   16u, nullptr) == cudaErrorInvalidValue);
  // R2: T = 1, pos0 = 0xfffffffe, kpool = budget = 1 with a cap that fits the union (pointer never dereferenced):
  // pos0 + T > INT32_MAX is rejected before the probe (0-GPU probe returns a device error) and the prefix, and
  // the union launcher itself rejects it before any union-build launch (the u32 bitmap loop never terminated).
  alignas(16) static uint32_t uscr[4];
  V2_CHECK(q4qsa2::launch_qsa_prefill_sdpa_bf16_v2(qkv, qkv + 8, qkv + 16, gate_o, sel, gate_o,
                                                   uscr, size_t{1} << 40, 1u, 0xFFFFFFFEu, 8u, 1u,
                                                   1u, 1u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4qsa2::launch_qsa_prefill_union_gqa(qkv, qkv + 8, qkv + 16, gate_o, sel, gate_o, uscr,
                                                size_t{1} << 40, 1u, 0xFFFFFFFEu, 8u, 1u, 1u, 1u,
                                                nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_qsa_prefill_sdpa_bf16(nullptr, qkv + 8, qkv + 16, gate_o, nullptr, gate_o,
                                               16u, 0u, 8u, 1u, 256u, 4u, 256u, true, false,
                                               nullptr, 0u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_qsa_prefill_sdpa_bf16(qkv, qkv + 8, qkv + 16, nullptr, nullptr, gate_o,
                                               16u, 0u, 8u, 1u, 256u, 4u, 256u, true, false,
                                               nullptr, 0u, nullptr) == cudaErrorInvalidValue);
  // R3: all-dense (budget = UINT32_MAX), T = 16, pos0 = 0xffffffef: pos0 + T > INT32_MAX is rejected with
  // cudaErrorInvalidValue (1) before the require / probe (a 0-GPU probe returns a device error, not 1) for V2 and
  // legacy, and the direct dense MMA launcher rejects it before its u32 tile count wraps to 0.
  for (bool v2 : {true, false}) {
    V2_CHECK(q4pre::launch_qsa_prefill_sdpa_bf16(
                 qkv, qkv + 8, qkv + 16, gate_o, sel, gate_o, 16u, 0xFFFFFFEFu, 8u, 1u, 256u, 4u,
                 0xFFFFFFFFu, v2, false, nullptr, 0u, nullptr) == cudaErrorInvalidValue);
  }
  V2_CHECK(q4pre::launch_qsa_prefill_sdpa_bf16_mma_hd256(qkv, qkv + 8, qkv + 16, gate_o, gate_o,
                                                         16u, 0xFFFFFFEFu, 8u, 1u,
                                                         nullptr) == cudaErrorInvalidValue);
#endif
  return true;
}
#endif

}  // namespace qsa_v2_test
