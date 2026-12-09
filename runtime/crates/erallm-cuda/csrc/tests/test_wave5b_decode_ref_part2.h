// Textual continuation of test_wave5b_decode_ref.h (split to satisfy the 800-line source limit).
// Included exactly once by test_wave5b_decode_ref.h; not a standalone header.

inline float block_dot(const HcProblem& p, const uint16_t* x, bool inj, uint32_t row, uint32_t v0,
                       uint32_t v1, uint32_t nthr) {
  float s_w[8];
  for (uint32_t w = 0u; w < nthr / 32u; ++w) {
    float lanes[32];
    for (uint32_t l = 0u; l < 32u; ++l)
      lanes[l] = down_thread_acc(p, x, inj, row, w * 32u + l, v0, v1, nthr);
    s_w[w] = warp_sum_emul(lanes);
  }
  if (nthr == 64u) return s_w[0] + s_w[1];
  return s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
}

// Unsplit baseline `k_hc_down_inj_a8`: mix [hc_lr], inj [hc] (BF16 bits).
inline void down_baseline(const HcProblem& p, const uint16_t* x, uint16_t* mix, uint16_t* inj) {
  const uint32_t K = p.K();
  for (uint32_t r = 0u; r < p.hc_lr; ++r) {
    mix[r] = to_bf(
        silu_h(bfr(bfr(block_dot(p, x, false, r, 0u, K >> 4u, 256u)) / static_cast<float>(p.hc))));
  }
  for (uint32_t s = 0u; inj != nullptr && s < p.hc; ++s) {
    inj[s] = to_bf(2.0f * sigmoid_h(bfr(bfr(block_dot(p, x, true, s, 0u, K >> 3u, 256u)) /
                                        static_cast<float>(p.hc))));
  }
}

// Split-K grid (rows, 4, M): every CTA writes its 2-warp partial to `parts` at `hc_partial_index`.
inline void down_splitk(const HcProblem& p, const std::vector<uint16_t>& xm, uint32_t M,
                        bool has_inj, std::vector<float>& parts) {
  const uint32_t K = p.K(), kc = K >> 2u, n_rows = w5::hc_sk_n_rows(p.hc_lr, p.hc);
  parts.assign(w5::hc_partials_floats(M, p.hc_lr, p.hc), std::nanf(""));
  const uint32_t rows = p.hc_lr + (has_inj ? p.hc : 0u);
  for (uint32_t t = 0u; t < M; ++t) {
    for (uint32_t b = 0u; b < rows; ++b) {
      const w5::HcSkRow r = w5::hc_sk_map_block(b, has_inj, p.hc_lr, p.hc);
      for (uint32_t sp = 0u; sp < w5::kHcSplitK; ++sp) {
        const uint32_t div = r.inj ? 8u : 16u;
        const uint32_t v0 = sp * kc / div;
        const float v =
            block_dot(p, xm.data() + static_cast<size_t>(t) * K, r.inj,
                      r.inj ? r.row - p.hc_lr : r.row, v0, v0 + kc / div, w5::kHcSkBlock);
        parts[w5::hc_partial_index(t, n_rows, r.row, sp)] = v;
      }
    }
  }
}

inline float sk_scaled(const float* p4, uint32_t hc) {
  return bfr(bfr(w5::hc_sk_fold4(p4[0], p4[1], p4[2], p4[3])) / static_cast<float>(hc));
}

// `k_hc_up_mix_a8(_sk)` channel loop given the s_mix values (identical in both kernels): xa BF16 [D].
inline void up_mix(const HcProblem& p, const float* s_mix, const uint16_t* normed, uint16_t* xa) {
  const uint32_t D = p.D, k_vec8 = p.hc_lr >> 3u, n_groups = p.hc_lr >> 6u;
  for (uint32_t d = 0u; d < D; ++d) {
    float stream_sum = 0.0f;
    for (uint32_t s = 0u; s < p.hc; ++s) {
      const size_t row = static_cast<size_t>(s) * D + d;
      float lanes[32];
      for (uint32_t l = 0u; l < 32u; ++l) {
        float dot = 0.0f;
        for (uint32_t vi = l; vi < k_vec8; vi += 32u) {
          const uint32_t* wr = p.w_up.data() + row * (p.hc_lr >> 2u) + vi * 2u;
          const float sc = bf(p.sc_up[row * n_groups + (vi >> 3u)]),
                      bi = bf(p.bi_up[row * n_groups + (vi >> 3u)]);
          for (uint32_t j = 0u; j < 8u; ++j)
            dot = std::fmaf(a8_w(wr, j, sc, bi), s_mix[vi * 8u + j], dot);
        }
        lanes[l] = dot;
      }
      const float mg = bfr(sigmoid_h(bfr(warp_sum_emul(lanes))));
      stream_sum += bfr(mg * bf(normed[row]));
    }
    xa[d] = to_bf(stream_sum / static_cast<float>(p.hc));
  }
}

// Split-K up kernel for token t: fold prologue -> s_mix (+ inject gates from CTA 0) -> up_mix.
inline void up_splitk(const HcProblem& p, const std::vector<float>& parts,
                      const std::vector<uint16_t>& xm, uint32_t t, bool has_inj, uint16_t* mix_out,
                      uint16_t* inj_out, uint16_t* xa) {
  const uint32_t n_rows = w5::hc_sk_n_rows(p.hc_lr, p.hc);
  const float* pt = parts.data() + w5::hc_partial_index(t, n_rows, 0u, 0u);
  std::vector<float> s_mix(p.hc_lr);
  for (uint32_t i = 0u; i < p.hc_lr; ++i) {
    mix_out[i] = to_bf(silu_h(sk_scaled(pt + i * 4u, p.hc)));
    s_mix[i] = bf(mix_out[i]);
  }
  for (uint32_t s = 0u; has_inj && s < p.hc; ++s)
    inj_out[s] = to_bf(2.0f * sigmoid_h(sk_scaled(pt + (p.hc_lr + s) * 4u, p.hc)));
  up_mix(p, s_mix.data(), xm.data() + static_cast<size_t>(t) * p.K(), xa);
}

struct HcOut {
  std::vector<uint16_t> mix, inj, xa;
};

inline void run_splitk(const HcProblem& p, const std::vector<uint16_t>& xm, uint32_t M,
                       bool has_inj, std::vector<HcOut>& out) {
  std::vector<float> parts;
  down_splitk(p, xm, M, has_inj, parts);
  out.assign(M, HcOut{});
  for (uint32_t t = 0u; t < M; ++t) {
    out[t].mix.assign(p.hc_lr, 0u);
    out[t].inj.assign(p.hc, 0u);
    out[t].xa.assign(p.D, 0u);
    up_splitk(p, parts, xm, t, has_inj, out[t].mix.data(), out[t].inj.data(), out[t].xa.data());
  }
}

inline bool same_out(const HcOut& a, const HcOut& b) {
  return a.mix == b.mix && a.inj == b.inj && a.xa == b.xa;
}

inline bool test_hc_splitk_parity() {
  Rng rng(0x5C4ull);
  HcProblem p;
  fill_problem(p, 256u, rng);  // K = 1024 -> 4 x 256-column splits
  const uint32_t K = p.K();
  std::vector<uint16_t> pool(static_cast<size_t>(6u) * K);
  for (auto& v : pool) v = to_bf(rng.uni() * 1.5f);
  int max_mix = 0, max_inj = 0, max_xa = 0, raw_diff = 0;
  for (bool has_inj : {true, false}) {
    std::vector<HcOut> ref1(6u);
    for (uint32_t q = 0u; q < 6u; ++q) {
      std::vector<HcOut> solo;
      run_splitk(p,
                 std::vector<uint16_t>(pool.data() + static_cast<size_t>(q) * K,
                                       pool.data() + static_cast<size_t>(q + 1u) * K),
                 1u, has_inj, solo);
      ref1[q] = std::move(solo[0]);
    }
    for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u}) {
      std::vector<uint16_t> xm(static_cast<size_t>(M) * K);
      std::vector<uint32_t> srcs(M);
      for (uint32_t t = 0u; t < M; ++t) {
        srcs[t] = (t * 5u + M) % 6u;
        std::memcpy(xm.data() + static_cast<size_t>(t) * K,
                    pool.data() + static_cast<size_t>(srcs[t]) * K, K * 2u);
      }
      std::vector<HcOut> o;
      run_splitk(p, xm, M, has_inj, o);
      for (uint32_t t = 0u; t < M; ++t)
        W5B_CHECK(same_out(o[t], ref1[srcs[t]]));  // 0-ULP: M=1 == M=2..6
    }
    for (uint32_t q = 0u; q < 6u; ++q) {  // <= 1 BF16 ULP vs the unsplit 256-thread baseline
      const uint16_t* x = pool.data() + static_cast<size_t>(q) * K;
      std::vector<uint16_t> mix(p.hc_lr), inj(p.hc), xa(p.D);
      down_baseline(p, x, mix.data(), has_inj ? inj.data() : nullptr);
      if (has_inj) {  // non-vacuity: count rows whose raw FP32 split fold differs from the unsplit dot
        std::vector<float> parts;
        down_splitk(p, std::vector<uint16_t>(x, x + K), 1u, true, parts);
        for (uint32_t r = 0u; r < p.hc_lr + p.hc; ++r) {
          const float* p4 = parts.data() + w5::hc_partial_index(0u, p.hc_lr + p.hc, r, 0u);
          const bool inj_row = r >= p.hc_lr;
          const float ref = block_dot(p, x, inj_row, inj_row ? r - p.hc_lr : r, 0u,
                                      K >> (inj_row ? 3u : 4u), 256u);
          const float got = w5::hc_sk_fold4(p4[0], p4[1], p4[2], p4[3]);
          W5B_CHECK(std::isfinite(ref) && std::isfinite(got));
          raw_diff += (std::memcmp(&ref, &got, 4) != 0) ? 1 : 0;
        }
      }
      std::vector<float> s_mix(p.hc_lr);
      for (uint32_t i = 0u; i < p.hc_lr; ++i) s_mix[i] = bf(mix[i]);
      up_mix(p, s_mix.data(), x, xa.data());
      for (uint32_t i = 0u; i < p.hc_lr; ++i) {
        W5B_CHECK(std::isfinite(bf(mix[i])) && std::isfinite(bf(ref1[q].mix[i])));
        max_mix = std::max(max_mix, bf_ulp(mix[i], ref1[q].mix[i]));
      }
      for (uint32_t s = 0u; has_inj && s < p.hc; ++s) {
        W5B_CHECK(std::isfinite(bf(inj[s])) && std::isfinite(bf(ref1[q].inj[s])));
        max_inj = std::max(max_inj, bf_ulp(inj[s], ref1[q].inj[s]));
      }
      for (uint32_t d = 0u; d < p.D; ++d) {
        W5B_CHECK(std::isfinite(bf(xa[d])) && std::isfinite(bf(ref1[q].xa[d])));
        max_xa = std::max(max_xa, bf_ulp(xa[d], ref1[q].xa[d]));
      }
    }
  }
  std::printf(
      "    wave5b split-K vs unsplit HC4 (6 tok, D=256, hc_lr=256): FP32 dot differs %d/1560 rows; "
      "max BF16 ULP mix=%d inj=%d xa=%d\n",
      raw_diff, max_mix, max_inj, max_xa);
  W5B_CHECK(raw_diff > 0);
  W5B_CHECK(max_mix <= 1 && max_inj <= 1 && max_xa <= 1);
  return true;
}

// 2^25, 1, -2^25 per-split cancellation (fold drops the 1): M = 1 == M = 2..6 must still match bitwise.
inline bool test_hc_splitk_cancellation() {
  Rng rng(0xCA5Cull);
  HcProblem p;
  fill_problem(p, 256u, rng);
  const uint32_t K = p.K(), kc = K / 4u;
  for (auto& v : p.w_inj) v = 0u;
  const float big = 33554432.0f;  // 2^25 = 2^12 * 2^13
  for (uint32_t s = 0u; s < p.hc; ++s) {
    p.w_inj[static_cast<size_t>(s) * K + 3u] = to_bf(4096.0f);
    p.w_inj[static_cast<size_t>(s) * K + kc + 7u] = to_bf(1.0f);
    p.w_inj[static_cast<size_t>(s) * K + 2u * kc + 11u] = to_bf(-4096.0f);
  }
  for (size_t g = 0; g < p.sc_dn.size();
       ++g) {  // affine rows: w = bi (sc = 0); 3 non-zero groups per row
    p.sc_dn[g] = 0u;
    const uint32_t col = static_cast<uint32_t>(g % (K / 64u)) * 64u;
    p.bi_dn[g] =
        to_bf(col == 0u ? 4096.0f : (col == kc ? 1.0f : (col == 2u * kc ? -4096.0f : 0.0f)));
  }
  std::vector<uint16_t> pool(static_cast<size_t>(6u) * K, 0u);
  for (uint32_t q = 0u; q < 6u; ++q) {
    uint16_t* x = pool.data() + static_cast<size_t>(q) * K;
    x[3] = x[0] = to_bf(8192.0f);
    x[kc + 7u] = x[kc] = to_bf(1.0f);
    x[2u * kc + 11u] = x[2u * kc] = to_bf(8192.0f);
    x[3u * kc + 5u] = to_bf(0.25f * static_cast<float>(q));
  }
  W5B_CHECK(bfr(4096.0f) * bfr(8192.0f) == big);
  std::vector<float> parts;
  down_splitk(p, pool, 6u, true, parts);
  const float* p0 =
      parts.data() + w5::hc_partial_index(0u, w5::hc_sk_n_rows(p.hc_lr, p.hc), p.hc_lr, 0u);
  W5B_CHECK(p0[0] == big && p0[1] == 1.0f && p0[2] == -big &&
            w5::hc_sk_fold4(p0[0], p0[1], p0[2], p0[3]) == p0[3]);
  std::vector<HcOut> ref1(6u);
  for (uint32_t q = 0u; q < 6u; ++q) {
    std::vector<HcOut> solo;
    run_splitk(p,
               std::vector<uint16_t>(pool.data() + static_cast<size_t>(q) * K,
                                     pool.data() + static_cast<size_t>(q + 1u) * K),
               1u, true, solo);
    ref1[q] = std::move(solo[0]);
  }
  for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u}) {
    std::vector<uint16_t> xm(static_cast<size_t>(M) * K);
    for (uint32_t t = 0u; t < M; ++t) {
      std::memcpy(xm.data() + static_cast<size_t>(t) * K,
                  pool.data() + static_cast<size_t>(5u - t) * K, K * 2u);
    }
    std::vector<HcOut> o;
    run_splitk(p, xm, M, true, o);
    for (uint32_t t = 0u; t < M; ++t) W5B_CHECK(same_out(o[t], ref1[5u - t]));
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Write + Group-D RMSNorm: register-cached w5 vs baseline (single-row h_in -> h_out, multi-row in place)
// ---------------------------------------------------------------------------------------------
inline float sumsq_block(const float* vals,
                         uint32_t D) {  // per-thread fmaf (i = tid + 256k), warp sums, 8-warp fold
  float s_w[8];
  for (uint32_t w = 0u; w < 8u; ++w) {
    float lanes[32];
    for (uint32_t l = 0u; l < 32u; ++l) {
      float sq = 0.0f;
      for (uint32_t i = w * 32u + l; i < D; i += 256u) sq = std::fmaf(vals[i], vals[i], sq);
      lanes[l] = sq;
    }
    s_w[w] = warp_sum_emul(lanes);
  }
  return s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
}

inline void write_rms_baseline(const float* h_in, const float* br, float inj, const float* wn,
                               float* h_out, uint16_t* nrm, uint32_t D, float eps) {
  for (uint32_t i = 0u; i < D; ++i) h_out[i] = bfr(bfr(h_in[i]) + bfr(bfr(br[i]) * inj));
  if (wn == nullptr) return;
  const float r = 1.0f / std::sqrt(sumsq_block(h_out, D) / static_cast<float>(D) + eps);
  for (uint32_t i = 0u; i < D; ++i) nrm[i] = to_bf(h_out[i] * r * wn[i]);  // re-reads h_out
}

inline void write_rms_w5(const float* h_in, const float* br, float inj, const float* wn,
                         float* h_out, uint16_t* nrm, uint32_t D, float eps) {
  std::vector<float> v(2048u, 0.0f);  // per-thread float v[8] register cache, i = tid + 256k
  for (uint32_t tid = 0u; tid < 256u; ++tid) {
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t i = tid + k * 256u;
      if (i < D) {
        const float nv = bfr(bfr(h_in[i]) + bfr(bfr(br[i]) * inj));
        h_out[i] = nv;
        v[i] = nv;
      }
    }
  }
  if (wn == nullptr) return;
  const float r = 1.0f / std::sqrt(sumsq_block(v.data(), D) / static_cast<float>(D) + eps);
  for (uint32_t i = 0u; i < D; ++i) nrm[i] = to_bf(v[i] * r * wn[i]);
}

inline bool test_write_rms_w5() {
  Rng rng(0x3E5ull);
  const uint32_t hc = 4u;
  for (uint32_t D : {2048u, 1000u, 256u, 33u}) {
    for (uint32_t M : {1u, 3u, 6u}) {
      for (bool with_norm : {true, false}) {
        const size_t H = static_cast<size_t>(hc) * D;
        std::vector<float> h(M * H), br(M * D), wn(H);
        std::vector<uint16_t> inj(M * hc);
        for (auto& x : h) x = 3.0f * rng.uni();
        for (auto& x : br) x = rng.uni();
        for (auto& x : wn) x = 1.0f + 0.1f * rng.uni();
        for (auto& x : inj) x = to_bf(2.0f * sigmoid_h(rng.uni()));
        std::vector<float> h_base = h, h_w5 = h, h_out1(M * H);
        std::vector<uint16_t> n_base(M * H, 0u), n_w5(M * H, 0u), n_out1(M * H, 0u);
        for (uint32_t t = 0u; t < M; ++t) {
          for (uint32_t s = 0u; s < hc; ++s) {
            const size_t rb = (static_cast<size_t>(t) * hc + s) * D;
            const float iv = bf(inj[t * hc + s]);
            const float* w = with_norm ? wn.data() + static_cast<size_t>(s) * D : nullptr;
            write_rms_baseline(h_base.data() + rb, br.data() + t * D, iv, w, h_base.data() + rb,
                               n_base.data() + rb, D, 1e-6f);
            write_rms_w5(h_w5.data() + rb, br.data() + t * D, iv, w, h_w5.data() + rb,
                         n_w5.data() + rb, D, 1e-6f);
            write_rms_w5(h.data() + rb, br.data() + t * D, iv, w, h_out1.data() + rb,
                         n_out1.data() + rb, D, 1e-6f);
          }
        }
        W5B_CHECK(std::memcmp(h_base.data(), h_w5.data(), h_base.size() * 4u) == 0 &&
                  h_w5 == h_out1);
        W5B_CHECK(n_base == n_w5 && n_w5 == n_out1);
        for (float x : h_w5) W5B_CHECK(std::isfinite(x));
      }
    }
  }
  return true;
}

inline bool run_all_wave5b_tests() {
  return test_env_and_probe() && test_arg_contracts() && test_d96_ring() && test_cs_all_rates() &&
         test_hc_splitk_parity() && test_hc_splitk_cancellation() && test_write_rms_w5();
}

#if defined(ERALLM_TEST_LINK_CABI)
// Invalid Wave 5B env values are rejected on engine init before any CUDA call; linked launchers reject
// misaligned / null / bad-shape arguments with cudaErrorInvalidValue before any CUDA call.
template <typename MakeView, typename CreateFn, typename DestroyFn>
inline bool run_cabi_wave5b_checks(MakeView make_view, CreateFn p_create, DestroyFn p_destroy) {
  char err[256] = {};
  for (const char* name : {w5::kEnvL2Stream, w5::kEnvHcSplitK}) {
    for (const char* bad : {"2", "true"}) {
      W5B_CHECK(setenv(name, bad, 1) == 0);
      const auto v = make_view(4096);
      err[0] = '\0';
      auto* eng = p_create(&v, err, sizeof(err));
      if (eng != nullptr) p_destroy(eng);
      W5B_CHECK(eng == nullptr && std::strstr(err, name) != nullptr &&
                std::strstr(err, "cudaSetDevice") == nullptr);
    }
    W5B_CHECK(unsetenv(name) == 0);
  }
#if defined(ERALLM_HAS_CUDA)
  alignas(16) static uint32_t tr[512];
  alignas(16) static float f[512];
  alignas(16) static uint16_t h[1024];
  alignas(16) static int64_t p64[64];
  alignas(16) static int32_t i32[64];
  const auto* fb = reinterpret_cast<const uint8_t*>(f);
  const auto* hb = reinterpret_cast<const uint8_t*>(h);
  const auto* trb = reinterpret_cast<const uint8_t*>(tr);
  const auto* p64b = reinterpret_cast<const uint8_t*>(p64);
  const auto* f_odd = reinterpret_cast<const float*>(fb + 1);
  auto* fm_odd = reinterpret_cast<float*>(const_cast<uint8_t*>(fb + 2));
  const auto* h_odd = reinterpret_cast<const uint16_t*>(hb + 1);
  auto* hm_odd = reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(hb + 1));
  const auto* tr_odd = reinterpret_cast<const uint32_t*>(trb + 2);
  const auto* p64_mis = reinterpret_cast<const int64_t*>(p64b + 4);
  const cudaError_t inv = cudaErrorInvalidValue;
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(96, f, tr + 1, h, h, f, tr, f, 256u, 128u, 1u,
                                             nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(64, f_odd, tr, h, h, f, tr, f, 256u, 128u, 1u,
                                             nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(64, f, tr_odd, h, h, f, tr, f, 256u, 128u, 1u,
                                             nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(64, f, tr, h, h, f, tr, f, 1u << 24u, 128u, 32768u,
                                             nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(64, f, tr, h, h, nullptr, nullptr, f, 256u, 128u, 2u,
                                             nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_dense_gemv_w5(50, f, tr, h, h, f, tr, f, 256u, 128u, 1u, nullptr) ==
            inv);
  W5B_CHECK(w5::launch_trellis_gdn_out_fused_gemv_w5(96, f, f, f, tr + 2, h, h, f, tr, f, 128u,
                                                     128u, 1u, 1e-6f, nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_gdn_out_fused_gemv_w5(64, f, f_odd, f, tr, h, h, f, tr, f, 128u,
                                                     128u, 1u, 1e-6f, nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_gdn_out_fused_gemv_w5(96, f, nullptr, f, tr, h, h, f, tr, f, 128u,
                                                     128u, 1u, 1e-6f, nullptr) == inv);
  trellis::BatchedDenseDesc desc{};
  desc.n_projs = 1u;
  desc.blk_offsets[1] = 1u;
  desc.n_cols[0] = 128u;
  desc.trellis_p[0] = tr + 1;
  desc.suh_p[0] = h;
  desc.svh_p[0] = h;
  desc.y_out_p[0] = f;
  W5B_CHECK(w5::launch_trellis_batched_dense_gemv_w5(96, f, desc, f, tr, 256u, 1u, nullptr) == inv);
  desc.trellis_p[0] = tr;
  desc.y_out_p[0] = fm_odd;
  W5B_CHECK(w5::launch_trellis_batched_dense_gemv_w5(64, f, desc, f, tr, 256u, 1u, nullptr) == inv);
  desc.y_out_p[0] = f;
  W5B_CHECK(w5::launch_trellis_batched_dense_gemv_w5(64, f, desc, f, tr, 1u << 24u, 32768u,
                                                     nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_ragged_moe_w5(f, nullptr, f, i32, p64, p64, p64, i32, p64, p64, p64,
                                             i32, p64, p64, p64, f, tr, f, f, tr, f, 128u, 128u,
                                             16u, 4u, 1u, 1u, nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_ragged_moe_w5(f, i32, f, i32, p64_mis, p64, p64, i32, p64, p64, p64,
                                             i32, p64, p64, p64, f, tr, f, f, tr, f, 128u, 128u,
                                             16u, 4u, 1u, 1u, nullptr) == inv);
  W5B_CHECK(w5::launch_trellis_ragged_moe_w5(f, i32, f, i32, p64, p64, p64, i32, p64, p64, p64, i32,
                                             p64, p64, p64, f, tr, f, f, tr, f, 128u, 1u << 24u,
                                             16u, 32769u, 1u, 1u, nullptr) == inv);
  const uint32_t* w = tr;
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h + 1, w, h, h, w, h, h, h, h, f, f, nullptr, 1u, 64u, 64u,
                                        4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h_odd, h, w, h, h, nullptr, nullptr, f, f, nullptr,
                                        1u, 64u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f, f, hm_odd, 1u,
                                        64u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, h, nullptr, f, f, nullptr, 1u, 64u,
                                        64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f + 1, f, nullptr,
                                        1u, 64u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f, f, nullptr, 1u,
                                        48u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f, f, nullptr, 1u,
                                        2112u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f, f, nullptr, 1u,
                                        256u, 64u, 8u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_down_up_a8_sk(h, w, h, h, w, h, h, nullptr, nullptr, f, f, nullptr, 7u,
                                        64u, 64u, 4u, nullptr) == inv);
  W5B_CHECK(w5::launch_hc_write_and_rms_norm_w5(f, f, h, f, f, h, 1u, 1000u, 4u, 1e-6f, nullptr) ==
            inv);
  W5B_CHECK(w5::launch_hc_write_and_rms_norm_w5(f_odd, f, h, f, f, h, 1u, 2048u, 4u, 1e-6f,
                                                nullptr) == inv);
  W5B_CHECK(w5::launch_hc_write_and_rms_norm_w5(f, f, h, f, f, nullptr, 1u, 2048u, 4u, 1e-6f,
                                                nullptr) == inv);
  W5B_CHECK(w5::launch_hc_write_and_rms_norm_w5(f, f, h, f, f, h, 0u, 2048u, 4u, 1e-6f, nullptr) ==
            inv);
#endif
  return true;
}
#endif

#undef W5B_CHECK

}  // namespace w5b_test
