// Wave 5A CPU models (included by `test_wave5a_hc_prefill_ref.h`): fused write + RMSNorm vs separate
// mirrors (0 ULP), down + inj and up + mix MMA kernel models vs FP64-dot references, and the C-ABI checks.
#pragma once

namespace w5_test {

// ---------------------------------------------------------------------------------------------------
// 5. Site-boundary fusion: fused write + RMSNorm mirror vs separate write / RMSNorm mirrors (0 ULP)
// ---------------------------------------------------------------------------------------------------
// 256-thread block sum of the production kernels: warp butterfly (xor 16..1, own + partner), 8-warp sum.
inline float block_sum_256(const float* part) {
  float s_w[8];
  for (uint32_t w = 0u; w < 8u; ++w) {
    float lane[32], nxt[32];
    for (uint32_t l = 0u; l < 32u; ++l) lane[l] = part[32u * w + l];
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
      for (uint32_t l = 0u; l < 32u; ++l) nxt[l] = lane[l] + lane[l ^ off];
      std::memcpy(lane, nxt, sizeof(lane));
    }
    s_w[w] = lane[0];
  }
  return s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
}

struct WriteRmsCase {
  uint32_t T, D, hc;
  float eps;
  std::vector<uint16_t> h, inj;
  std::vector<float> br, wn;
};

// `k_hc_write_bf16_2d` then `k_hc_rms_norm_bf16_2d`.
inline void ref_write_then_norm(const WriteRmsCase& c, std::vector<uint16_t>& h,
                                std::vector<uint16_t>& normed) {
  h = c.h;
  const uint32_t H = c.hc * c.D;
  for (size_t idx = 0u; idx < static_cast<size_t>(c.T) * H; ++idx) {
    const uint32_t t = static_cast<uint32_t>(idx / H);
    const uint32_t rem = static_cast<uint32_t>(idx - static_cast<size_t>(t) * H);
    const uint32_t s = rem / c.D, d = rem - s * c.D;
    const float b = bfr(c.br[static_cast<size_t>(t) * c.D + d]);
    const float term = bfr(b * b2f(c.inj[static_cast<size_t>(t) * c.hc + s]));
    h[idx] = f2b(b2f(h[idx]) + term);
  }
  normed.assign(h.size(), 0u);
  std::vector<float> part(256u);
  for (uint32_t gi = 0u; gi < c.T * c.hc; ++gi) {
    const size_t rb = static_cast<size_t>(gi) * c.D;
    const uint32_t s = gi % c.hc;
    for (uint32_t tid = 0u; tid < 256u; ++tid) {
      float sq = 0.0f;
      for (uint32_t i = tid; i < c.D; i += 256u) {
        const float v = b2f(h[rb + i]);
        sq = std::fma(v, v, sq);
      }
      part[tid] = sq;
    }
    const float r = 1.0f / std::sqrt(block_sum_256(part.data()) / static_cast<float>(c.D) + c.eps);
    for (uint32_t i = 0u; i < c.D; ++i)
      normed[rb + i] = f2b(b2f(h[rb + i]) * r * c.wn[s * c.D + i]);
  }
}

// `k_hc_write_and_rms_norm_bf16_2d`: register-cached `v[8]` per thread, one pass over `h`.
inline void fused_write_norm(const WriteRmsCase& c, std::vector<uint16_t>& h,
                             std::vector<uint16_t>& normed) {
  h = c.h;
  normed.assign(h.size(), 0u);
  std::vector<float> part(256u), v(256u * 8u);
  for (uint32_t gi = 0u; gi < c.T * c.hc; ++gi) {
    const uint32_t t = gi / c.hc, s = gi - t * c.hc;
    const size_t rb = static_cast<size_t>(gi) * c.D;
    const float inj = b2f(c.inj[static_cast<size_t>(t) * c.hc + s]);
    for (uint32_t tid = 0u; tid < 256u; ++tid) {
      float sq = 0.0f;
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t i = tid + 256u * j;
        v[tid * 8u + j] = 0.0f;
        if (i < c.D) {
          const float term = bfr(bfr(c.br[static_cast<size_t>(t) * c.D + i]) * inj);
          const uint16_t hn = f2b(b2f(h[rb + i]) + term);
          h[rb + i] = hn;
          v[tid * 8u + j] = b2f(hn);
          sq = std::fma(v[tid * 8u + j], v[tid * 8u + j], sq);
        }
      }
      part[tid] = sq;
    }
    const float r = 1.0f / std::sqrt(block_sum_256(part.data()) / static_cast<float>(c.D) + c.eps);
    for (uint32_t tid = 0u; tid < 256u; ++tid) {
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t i = tid + 256u * j;
        if (i < c.D) normed[rb + i] = f2b(v[tid * 8u + j] * r * c.wn[s * c.D + i]);
      }
    }
  }
}

inline bool test_write_rms_0ulp() {
  SplitMix64 rng(0x5A5A01u);
  for (uint32_t D : {2048u, 1000u, 256u}) {
    for (uint32_t T : {1u, 2u, 17u, 64u}) {
      WriteRmsCase c{T, D, 4u, 1e-6f, {}, {}, {}, {}};
      c.h.resize(static_cast<size_t>(T) * 4u * D);
      for (auto& x : c.h) x = f2b(rng.next_f32(-3.0f, 3.0f));
      c.inj.resize(static_cast<size_t>(T) * 4u);
      for (auto& x : c.inj) x = f2b(rng.next_f32(0.0f, 2.0f));
      c.br.resize(static_cast<size_t>(T) * D);
      for (auto& x : c.br) x = rng.next_f32(-4.0f, 4.0f);
      c.wn.resize(4u * D);
      for (auto& x : c.wn) x = rng.next_f32(0.5f, 1.5f);
      std::vector<uint16_t> h_ref, n_ref, h_fu, n_fu;
      ref_write_then_norm(c, h_ref, n_ref);
      fused_write_norm(c, h_fu, n_fu);
      W5_CHECK(h_ref == h_fu && n_ref == n_fu);
      bool finite = true;
      for (uint16_t u : n_fu) finite = finite && std::isfinite(b2f(u));
      W5_CHECK(finite);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 6. Warp-wide m16n8k16 (row.col BF16 -> FP32) model on PTX fragment registers
// ---------------------------------------------------------------------------------------------------
// acc[lane][4] (C/D), A[lane][4], B[lane][2]; FP64 sum of the 16 exact BF16 products + C, rounded to FP32.
inline void emu_mma(float (*acc)[4], const uint32_t (*A)[4], const uint32_t (*B)[2]) {
  float Am[16][16], Bm[16][8], Cm[16][8];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t g = lane >> 2u, q = lane & 3u;
    for (uint32_t i = 0u; i < 2u; ++i) {
      const uint32_t sh = 16u * i;
      Am[g][2u * q + i] = b2f(static_cast<uint16_t>(A[lane][0] >> sh));
      Am[g + 8u][2u * q + i] = b2f(static_cast<uint16_t>(A[lane][1] >> sh));
      Am[g][2u * q + 8u + i] = b2f(static_cast<uint16_t>(A[lane][2] >> sh));
      Am[g + 8u][2u * q + 8u + i] = b2f(static_cast<uint16_t>(A[lane][3] >> sh));
      Bm[2u * q + i][g] = b2f(static_cast<uint16_t>(B[lane][0] >> sh));
      Bm[2u * q + 8u + i][g] = b2f(static_cast<uint16_t>(B[lane][1] >> sh));
      Cm[g][2u * q + i] = acc[lane][i];
      Cm[g + 8u][2u * q + i] = acc[lane][2u + i];
    }
  }
  for (uint32_t r = 0u; r < 16u; ++r) {
    for (uint32_t c = 0u; c < 8u; ++c) {
      double s = Cm[r][c];
      for (uint32_t k = 0u; k < 16u; ++k)
        s += static_cast<double>(Am[r][k]) * static_cast<double>(Bm[k][c]);
      Cm[r][c] = static_cast<float>(s);
    }
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t g = lane >> 2u, q = lane & 3u;
    acc[lane][0] = Cm[g][2u * q];
    acc[lane][1] = Cm[g][2u * q + 1u];
    acc[lane][2] = Cm[g + 8u][2u * q];
    acc[lane][3] = Cm[g + 8u][2u * q + 1u];
  }
}

inline uint16_t deq_h(uint8_t u, uint16_t sc, uint16_t bi) {
  return f2b(std::fma(static_cast<float>(u), b2f(sc), b2f(bi)));
}
inline void deq4_h(uint32_t w4, uint16_t sc, uint16_t bi, uint32_t* b) {
  uint16_t e[4];
  for (uint32_t i = 0u; i < 4u; ++i) e[i] = deq_h(static_cast<uint8_t>(w4 >> (8u * i)), sc, bi);
  b[0] = static_cast<uint32_t>(e[0]) | (static_cast<uint32_t>(e[1]) << 16u);
  b[1] = static_cast<uint32_t>(e[2]) | (static_cast<uint32_t>(e[3]) << 16u);
}

// Affine-8b or BF16 `[R, K]` weight + its FP64 reference value.
struct HcW {
  bool a8;
  uint32_t R, K;
  std::vector<uint8_t> w8;
  std::vector<uint16_t> wbf, sc, bi;
  double at(uint32_t r, uint32_t k) const {
    const size_t g = static_cast<size_t>(r) * (K / 64u) + k / 64u;
    return a8 ? b2f(deq_h(w8[static_cast<size_t>(r) * K + k], sc[g], bi[g]))
              : b2f(wbf[static_cast<size_t>(r) * K + k]);
  }
};
inline HcW make_w(SplitMix64& rng, bool a8, uint32_t R, uint32_t K) {
  HcW w{a8, R, K, {}, {}, {}, {}};
  if (a8) {
    w.w8.resize(static_cast<size_t>(R) * K);
    for (auto& x : w.w8) x = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    w.sc.resize(static_cast<size_t>(R) * (K / 64u));
    w.bi.resize(w.sc.size());
    for (size_t i = 0u; i < w.sc.size(); ++i) {
      const float s = rng.next_f32(0.002f, 0.008f);
      w.sc[i] = f2b(s);
      w.bi[i] = f2b(-128.0f * s + rng.next_f32(-0.01f, 0.01f));
    }
  } else {
    w.wbf.resize(static_cast<size_t>(R) * K);
    for (auto& x : w.wbf) x = f2b(rng.next_f32(-0.5f, 0.5f));
  }
  return w;
}

// Stage one B tile exactly as the kernels' cp.async writers (u8: 64B rows / swz64, BF16: 128B rows / swz128).
inline void stage_b(const HcW& w, std::vector<uint8_t>& sB, uint32_t rows, uint32_t k0,
                    uint32_t (*grow)(uint32_t, uint32_t, uint32_t), uint32_t a0, uint32_t a1) {
  for (uint32_t r = 0u; r < rows; ++r) {
    const size_t gr = grow(r, a0, a1);
    if (w.a8) {
      for (uint32_t c = 0u; c < 4u; ++c)
        std::memcpy(&sB[r * 64u + (swz64(r, c) << 4u)], &w.w8[gr * w.K + k0 + c * 16u], 16u);
    } else {
      for (uint32_t c = 0u; c < 8u; ++c)
        std::memcpy(&sB[off128(r, c)], &w.wbf[gr * w.K + k0 + c * 8u], 16u);
    }
  }
}
inline void stage_a(const std::vector<uint16_t>& x, std::vector<uint8_t>& sA, uint32_t bm,
                    uint32_t m0, uint32_t T, uint32_t K, uint32_t k0) {
  static const uint8_t zeros[16] = {};
  for (uint32_t r = 0u; r < bm; ++r) {
    for (uint32_t c = 0u; c < 8u; ++c) {
      const void* src =
          (m0 + r < T) ? static_cast<const void*>(&x[static_cast<size_t>(m0 + r) * K + k0 + c * 8u])
                       : zeros;
      std::memcpy(&sA[off128(r, c)], src, 16u);  // zero-filled rows t >= T
    }
  }
}
// B fragments (j = 0, 1) of one lane for local B row `nl` (u8: lds.64 + in-register dequant; BF16: lds.128).
inline void load_b(const HcW& w, const std::vector<uint8_t>& sB, uint32_t nl, uint32_t ch,
                   size_t grow_g, uint32_t (*bj)[2]) {
  uint32_t raw[4];
  if (w.a8) {
    std::memcpy(raw, &sB[off64_c8(nl, ch)], 8u);
    deq4_h(raw[0], w.sc[grow_g], w.bi[grow_g], bj[0]);
    deq4_h(raw[1], w.sc[grow_g], w.bi[grow_g], bj[1]);
  } else {
    std::memcpy(raw, &sB[off128(nl, ch)], 16u);
    bj[0][0] = raw[0];
    bj[0][1] = raw[1];
    bj[1][0] = raw[2];
    bj[1][1] = raw[3];
  }
}

// ---------------------------------------------------------------------------------------------------
// 7. `k_hc_prefill_down_inj_mma<BM, IS_A8>` lane-exact model vs FP64 reference
// ---------------------------------------------------------------------------------------------------
inline void model_down(const std::vector<uint16_t>& normed, const HcW& w,
                       const std::vector<uint16_t>* winj, uint32_t T, uint32_t hc, uint32_t BM,
                       std::vector<uint16_t>& mix, std::vector<uint16_t>& inj,
                       std::vector<float>& acc_out) {
  static const uint8_t zeros[16] = {};
  const uint32_t K = w.K, R = w.R, MT = BM / 16u, nk = K / kBK;
  std::vector<uint8_t> sA(BM * 128u), sB(kDownBN * (w.a8 ? 64u : 128u)), sI(kMaxInjHc * 128u);
  std::vector<float> acc(4u * MT * 2u * 32u * 4u), acci(4u * MT * 32u * 4u), red(4u * BM * 8u);
  auto acc_at = [&](uint32_t wp, uint32_t mt, uint32_t nt) {
    return reinterpret_cast<float(*)[4]>(&acc[(((wp * MT + mt) * 2u + nt) * 32u) * 4u]);
  };
  auto acci_at = [&](uint32_t wp, uint32_t mt) {
    return reinterpret_cast<float(*)[4]>(&acci[((wp * MT + mt) * 32u) * 4u]);
  };
  uint32_t a[2][2][32][4], b[2][32][2][2], Ar[32][4], Br[32][2];
  for (uint32_t n0 = 0u; n0 < R; n0 += kDownBN) {
    for (uint32_t m0 = 0u; m0 < T; m0 += BM) {
      const bool do_inj = winj != nullptr && n0 == 0u;
      std::fill(acc.begin(), acc.end(), 0.0f);
      std::fill(acci.begin(), acci.end(), 0.0f);
      for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t k0 = kt * kBK;
        stage_a(normed, sA, BM, m0, T, K, k0);
        stage_b(
            w, sB, kDownBN, k0, [](uint32_t r, uint32_t base, uint32_t) { return base + r; }, n0,
            0u);
        for (uint32_t r = 0u; do_inj && r < kMaxInjHc; ++r) {
          for (uint32_t c = 0u; c < 8u; ++c) {
            std::memcpy(&sI[off128(r, c)],
                        r < hc ? static_cast<const void*>(&(*winj)[r * K + k0 + c * 8u]) : zeros,
                        16u);
          }
        }
        for (uint32_t wp = 0u; wp < 4u; ++wp) {
          for (uint32_t p = 0u; p < 2u; ++p) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t g = lane >> 2u, ch = frag_chunk(p, lane & 3u);
              for (uint32_t mt = 0u; mt < MT; ++mt) {
                std::memcpy(a[mt][0][lane], &sA[off128(mt * 16u + g, ch)], 16u);
                std::memcpy(a[mt][1][lane], &sA[off128(mt * 16u + g + 8u, ch)], 16u);
              }
              for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t nl = wp * 16u + nt * 8u + g;
                load_b(w, sB, nl, ch, w.a8 ? static_cast<size_t>(n0 + nl) * (K / 64u) + kt : 0u,
                       b[nt][lane]);
              }
            }
            for (uint32_t j = 0u; j < 2u; ++j) {
              for (uint32_t mt = 0u; mt < MT; ++mt) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                  Ar[lane][0] = a[mt][0][lane][2u * j];
                  Ar[lane][1] = a[mt][1][lane][2u * j];
                  Ar[lane][2] = a[mt][0][lane][2u * j + 1u];
                  Ar[lane][3] = a[mt][1][lane][2u * j + 1u];
                }
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    Br[lane][0] = b[nt][lane][j][0];
                    Br[lane][1] = b[nt][lane][j][1];
                  }
                  emu_mma(acc_at(wp, mt, nt), Ar, Br);
                }
                if (do_inj && (wp >> 1u) == p && (wp & 1u) == j) {
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    std::memcpy(Br[lane],
                                &sI[off128(lane >> 2u, frag_chunk(p, lane & 3u)) + 8u * j], 8u);
                  }
                  emu_mma(acci_at(wp, mt), Ar, Br);
                }
              }
            }
          }
        }
      }
      for (uint32_t wp = 0u; wp < 4u; ++wp) {
        for (uint32_t mt = 0u; mt < MT; ++mt) {
          for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t g = lane >> 2u, q = lane & 3u;
            for (uint32_t h = 0u; h < 2u; ++h) {
              const uint32_t row = mt * 16u + g + 8u * h, t = m0 + row;
              for (uint32_t nt = 0u; nt < 2u && t < T; ++nt) {
                for (uint32_t e = 0u; e < 2u; ++e) {
                  const uint32_t col = n0 + wp * 16u + nt * 8u + 2u * q + e;
                  const float v = acc_at(wp, mt, nt)[lane][2u * h + e];
                  acc_out[static_cast<size_t>(t) * R + col] = v;
                  mix[static_cast<size_t>(t) * R + col] = epi_silu(v, static_cast<float>(hc));
                }
              }
              red[(wp * BM + row) * 8u + 2u * q] = acci_at(wp, mt)[lane][2u * h];
              red[(wp * BM + row) * 8u + 2u * q + 1u] = acci_at(wp, mt)[lane][2u * h + 1u];
            }
          }
        }
      }
      for (uint32_t i = 0u; do_inj && i < BM * hc; ++i) {
        const uint32_t row = i / hc, c = i - row * hc, t = m0 + row;
        if (t >= T) continue;
        const float sum =
            ((red[row * 8u + c] + red[(BM + row) * 8u + c]) + red[(2u * BM + row) * 8u + c]) +
            red[(3u * BM + row) * 8u + c];
        inj[static_cast<size_t>(t) * hc + c] = epi_2sig(sum, static_cast<float>(hc));
      }
    }
  }
}

inline bool acc_close(const std::vector<float>& got, const std::vector<double>& ref, double tol) {
  double worst = 0.0;
  for (size_t i = 0u; i < ref.size(); ++i) {
    const double e = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (!std::isfinite(e) || !std::isfinite(ref[i])) return false;
    worst = std::max(worst, e);
  }
  return worst <= tol;
}
inline bool bf16_within_1ulp(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                             size_t n) {
  for (size_t i = 0u; i < n; ++i) {
    if (!std::isfinite(b2f(got[i])) || !std::isfinite(b2f(ref[i])) || bf16_ulp(got[i], ref[i]) > 1u)
      return false;
  }
  return true;
}
inline bool tail_intact(const std::vector<uint16_t>& v, size_t from, uint16_t sentinel) {
  for (size_t i = from; i < v.size(); ++i) {
    if (v[i] != sentinel) return false;
  }
  return true;
}

inline bool test_down_mma_model() {
  SplitMix64 rng(0x5A5A02u);
  const uint32_t K = 512u, R = 128u, hc = 4u, pad = 3u;
  constexpr uint16_t kSent = 0xDEADu;
  for (bool a8 : {true, false}) {
    const HcW w = make_w(rng, a8, R, K);
    std::vector<uint16_t> winj(static_cast<size_t>(hc) * K);
    for (auto& x : winj) x = f2b(rng.next_f32(-0.1f, 0.1f));
    for (uint32_t T : {1u, 2u, 17u, 64u, 512u, 513u}) {
      std::vector<uint16_t> normed(static_cast<size_t>(T) * K);
      for (auto& x : normed) x = f2b(rng.next_f32(-2.0f, 2.0f));
      std::vector<double> ref(static_cast<size_t>(T) * R), ref_i(static_cast<size_t>(T) * hc);
      std::vector<uint16_t> mix_ref(ref.size()), inj_ref(ref_i.size());
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t n = 0u; n < R + hc; ++n) {
          double dot = 0.0;
          for (uint32_t k = 0u; k < K; ++k) {
            const double wv = (n < R) ? w.at(n, k) : b2f(winj[static_cast<size_t>(n - R) * K + k]);
            dot += static_cast<double>(b2f(normed[static_cast<size_t>(t) * K + k])) * wv;
          }
          if (n < R) {
            ref[static_cast<size_t>(t) * R + n] = dot;
            mix_ref[static_cast<size_t>(t) * R + n] =
                epi_silu(static_cast<float>(dot), static_cast<float>(hc));
          } else {
            ref_i[static_cast<size_t>(t) * hc + n - R] = dot;
            inj_ref[static_cast<size_t>(t) * hc + n - R] =
                epi_2sig(static_cast<float>(dot), static_cast<float>(hc));
          }
        }
      }
      std::vector<uint16_t> mix((T + pad) * R, kSent), inj((T + pad) * hc, kSent);
      std::vector<float> acc(ref.size());
      model_down(normed, w, &winj, T, hc, down_bm(T), mix, inj, acc);
      W5_CHECK(acc_close(acc, ref, 1e-4));
      W5_CHECK(bf16_within_1ulp(mix, mix_ref, ref.size()) && tail_intact(mix, ref.size(), kSent));
      W5_CHECK(bf16_within_1ulp(inj, inj_ref, ref_i.size()) &&
               tail_intact(inj, ref_i.size(), kSent));
      // w_inj == nullptr (final head style): mix bit-identical, inj never written.
      std::vector<uint16_t> mix2((T + pad) * R, kSent), inj2((T + pad) * hc, kSent);
      model_down(normed, w, nullptr, T, hc, down_bm(T), mix2, inj2, acc);
      W5_CHECK(mix2 == mix && tail_intact(inj2, 0u, kSent));
      // BM 16 vs 32: same per-output MMA sequence -> bit-identical.
      if (T <= 64u || T == 513u) {
        std::vector<uint16_t> mix3((T + pad) * R, kSent), inj3((T + pad) * hc, kSent);
        model_down(normed, w, &winj, T, hc, down_bm(T) == 16u ? 32u : 16u, mix3, inj3, acc);
        W5_CHECK(mix3 == mix && inj3 == inj);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 8. `k_hc_prefill_up_mix_mma<BM, IS_A8>` lane-exact model (incl. the swizzled gate tile) vs FP64 reference
// ---------------------------------------------------------------------------------------------------
inline void model_up(const std::vector<uint16_t>& mixv, const HcW& w,
                     const std::vector<uint16_t>& normed, uint32_t T, uint32_t D,
                     std::vector<uint16_t>& mixed_bf, std::vector<float>& mixed_f,
                     std::vector<uint16_t>& gate, std::vector<float>& acc_out) {
  const uint32_t K = w.K, BM = up_bm(w.a8), MT = BM / 32u, nk = K / kBK, hD = kUpHC * D;
  std::vector<uint8_t> sA(BM * 128u), sB(kUpHC * kUpBD * (w.a8 ? 64u : 128u));
  std::vector<float> acc(8u * MT * 4u * 32u * 4u);
  std::vector<uint32_t> gs(kUpHC * BM * 16u);
  auto acc_at = [&](uint32_t wp, uint32_t mt, uint32_t nt) {
    return reinterpret_cast<float(*)[4]>(&acc[(((wp * MT + mt) * 4u + nt) * 32u) * 4u]);
  };
  uint32_t a[2][2][32][4], b[4][32][2][2], Ar[32][4], Br[32][2];
  for (uint32_t d0 = 0u; d0 < D; d0 += kUpBD) {
    for (uint32_t m0 = 0u; m0 < T; m0 += BM) {
      std::fill(acc.begin(), acc.end(), 0.0f);
      for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t k0 = kt * kBK;
        stage_a(mixv, sA, BM, m0, T, K, k0);
        stage_b(
            w, sB, kUpHC * kUpBD, k0,
            [](uint32_t r, uint32_t base, uint32_t dd) {
              return (r >> 5u) * dd + base + (r & 31u);
            },
            d0, D);
        for (uint32_t wp = 0u; wp < 8u; ++wp) {
          const uint32_t wm = wp & 1u, s = wp >> 1u;
          for (uint32_t p = 0u; p < 2u; ++p) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t g = lane >> 2u, ch = frag_chunk(p, lane & 3u);
              for (uint32_t mt = 0u; mt < MT; ++mt) {
                const uint32_t r = wm * (BM / 2u) + mt * 16u + g;
                std::memcpy(a[mt][0][lane], &sA[off128(r, ch)], 16u);
                std::memcpy(a[mt][1][lane], &sA[off128(r + 8u, ch)], 16u);
              }
              for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const size_t grow = static_cast<size_t>(s) * D + d0 + nt * 8u + g;
                load_b(w, sB, s * kUpBD + nt * 8u + g, ch, w.a8 ? grow * (K / 64u) + kt : 0u,
                       b[nt][lane]);
              }
            }
            for (uint32_t j = 0u; j < 2u; ++j) {
              for (uint32_t mt = 0u; mt < MT; ++mt) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                  Ar[lane][0] = a[mt][0][lane][2u * j];
                  Ar[lane][1] = a[mt][1][lane][2u * j];
                  Ar[lane][2] = a[mt][0][lane][2u * j + 1u];
                  Ar[lane][3] = a[mt][1][lane][2u * j + 1u];
                }
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    Br[lane][0] = b[nt][lane][j][0];
                    Br[lane][1] = b[nt][lane][j][1];
                  }
                  emu_mma(acc_at(wp, mt, nt), Ar, Br);
                }
              }
            }
          }
        }
      }
      for (uint32_t wp = 0u; wp < 8u; ++wp) {
        const uint32_t wm = wp & 1u, s = wp >> 1u;
        for (uint32_t mt = 0u; mt < MT; ++mt) {
          for (uint32_t nt = 0u; nt < 4u; ++nt) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t g = lane >> 2u, q = lane & 3u;
              for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t row = wm * (BM / 2u) + mt * 16u + g + 8u * h, t = m0 + row;
                const float v0 = acc_at(wp, mt, nt)[lane][2u * h],
                            v1 = acc_at(wp, mt, nt)[lane][2u * h + 1u];
                const uint16_t g0 = epi_gate(v0), g1 = epi_gate(v1);
                gs[gs_word(s, BM, row, nt * 4u + q)] =
                    static_cast<uint32_t>(g0) | (static_cast<uint32_t>(g1) << 16u);
                if (t < T) {
                  const size_t col = static_cast<size_t>(t) * hD + s * D + d0 + nt * 8u + 2u * q;
                  acc_out[col] = v0;
                  acc_out[col + 1u] = v1;
                  gate[col] = g0;
                  gate[col + 1u] = g1;
                }
              }
            }
          }
        }
      }
      for (uint32_t tid = 0u; tid < kUpThreads; ++tid) {
        const uint32_t dp = tid & 15u;
        for (uint32_t row = tid >> 4u; row < BM; row += kUpThreads / 16u) {
          const uint32_t t = m0 + row;
          if (t >= T) break;
          const uint16_t* nrow = &normed[static_cast<size_t>(t) * hD + d0 + 2u * dp];
          float a0 = 0.0f, a1 = 0.0f;
          for (uint32_t s2 = 0u; s2 < kUpHC; ++s2) {
            const uint32_t gw = gs[gs_word(s2, BM, row, dp)];
            a0 += bfr(b2f(static_cast<uint16_t>(lo16(gw))) * b2f(nrow[s2 * D]));
            a1 += bfr(b2f(static_cast<uint16_t>(hi16(gw))) * b2f(nrow[s2 * D + 1u]));
          }
          const size_t oi = static_cast<size_t>(t) * D + d0 + 2u * dp;
          mixed_bf[oi] = f2b(a0 / 4.0f);
          mixed_bf[oi + 1u] = f2b(a1 / 4.0f);
          mixed_f[oi] = b2f(mixed_bf[oi]);
          mixed_f[oi + 1u] = b2f(mixed_bf[oi + 1u]);
        }
      }
    }
  }
}

// `k_hc_mix_mean_bf16_2d` on given gates.
inline uint16_t mix_mean_ref(const std::vector<uint16_t>& gate, const std::vector<uint16_t>& normed,
                             uint32_t t, uint32_t d, uint32_t D) {
  float acc = 0.0f;
  for (uint32_t s = 0u; s < kUpHC; ++s) {
    const size_t p = static_cast<size_t>(t) * kUpHC * D + static_cast<size_t>(s) * D + d;
    acc += bfr(b2f(gate[p]) * b2f(normed[p]));
  }
  return f2b(acc / static_cast<float>(kUpHC));
}

inline bool test_up_mma_model() {
  SplitMix64 rng(0x5A5A03u);
  const uint32_t K = 256u, D = 64u, hD = kUpHC * D, pad = 2u;
  constexpr uint16_t kSent = 0xBEEFu;
  for (bool a8 : {true, false}) {
    const HcW w = make_w(rng, a8, hD, K);
    for (uint32_t T : {1u, 2u, 17u, 64u, 512u, 513u}) {
      std::vector<uint16_t> mixv(static_cast<size_t>(T) * K), normed(static_cast<size_t>(T) * hD);
      for (auto& x : mixv) x = f2b(rng.next_f32(-1.0f, 1.0f));
      for (auto& x : normed) x = f2b(rng.next_f32(-2.0f, 2.0f));
      std::vector<double> ref(static_cast<size_t>(T) * hD);
      std::vector<uint16_t> gate_ref(ref.size()), mixed_ref(static_cast<size_t>(T) * D);
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t c = 0u; c < hD; ++c) {
          double dot = 0.0;
          for (uint32_t k = 0u; k < K; ++k)
            dot += static_cast<double>(b2f(mixv[static_cast<size_t>(t) * K + k])) * w.at(c, k);
          ref[static_cast<size_t>(t) * hD + c] = dot;
          gate_ref[static_cast<size_t>(t) * hD + c] = epi_gate(static_cast<float>(dot));
        }
      }
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t d = 0u; d < D; ++d)
          mixed_ref[static_cast<size_t>(t) * D + d] = mix_mean_ref(gate_ref, normed, t, d, D);
      }
      std::vector<uint16_t> mixed((T + pad) * D, kSent), gate(ref.size());
      std::vector<float> mixed_f((T + pad) * D, -7.0f), acc(ref.size());
      model_up(mixv, w, normed, T, D, mixed, mixed_f, gate, acc);
      W5_CHECK(acc_close(acc, ref, 1e-4));
      W5_CHECK(bf16_within_1ulp(gate, gate_ref, gate.size()));
      W5_CHECK(bf16_within_1ulp(mixed, mixed_ref, mixed_ref.size()) &&
               tail_intact(mixed, mixed_ref.size(), kSent));
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t d = 0u; d < D; ++d) {
          const size_t oi = static_cast<size_t>(t) * D + d;
          // Gate-tile staging + final phase == `k_hc_mix_mean_bf16_2d` on the model's own gates (0 ULP).
          W5_CHECK(mixed[oi] == mix_mean_ref(gate, normed, t, d, D) &&
                   mixed_f[oi] == b2f(mixed[oi]));
        }
      }
      W5_CHECK(mixed_f[static_cast<size_t>(T) * D] == -7.0f);
    }
  }
  return true;
}

inline bool run_all_wave5a_tests() {
  return test_env_dims_geometry() && test_probe() && test_args() && test_swizzle_banks() &&
         test_write_rms_0ulp() && test_down_mma_model() && test_up_mma_model();
}

#if defined(ERALLM_TEST_LINK_CABI)
// Invalid `ERALLM_CUDA_WAVE5_HC_PREFILL` fails every engine init before any CUDA call; linked launchers
// reject null / misaligned / mis-shaped arguments with cudaErrorInvalidValue before any CUDA call.
template <typename MakeView, typename CreateFn, typename DestroyFn>
inline bool run_cabi_wave5a_checks(MakeView make_view, CreateFn p_create, DestroyFn p_destroy) {
  char err[256] = {};
  for (const char* bad : {"2", "true", " 1"}) {
    W5_CHECK(setenv("ERALLM_CUDA_WAVE5_HC_PREFILL", bad, 1) == 0);
    const auto v = make_view(4096);
    err[0] = '\0';
    auto* eng = p_create(&v, err, sizeof(err));
    if (eng != nullptr) p_destroy(eng);
    W5_CHECK(eng == nullptr && std::strstr(err, "ERALLM_CUDA_WAVE5_HC_PREFILL") != nullptr);
  }
  W5_CHECK(unsetenv("ERALLM_CUDA_WAVE5_HC_PREFILL") == 0);
#if defined(ERALLM_HAS_CUDA)
  alignas(16) static uint16_t bf[4096];
  alignas(16) static float f32[64];
  uint16_t* bf_odd = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(bf) + 1);
  float* f32_mis = reinterpret_cast<float*>(reinterpret_cast<char*>(f32) + 2);
  const HcLinView dn{true, 64u, 128u, bf, bf, bf};
  const HcLinView up{true, 128u, 64u, bf, bf, bf};
  constexpr cudaError_t kInv = cudaErrorInvalidValue;
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf + 1, bf, bf, bf, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf + 4, bf, bf, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, nullptr, bf, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, bf, nullptr, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, bf, bf_odd, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, bf, bf, 17u, 8u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, bf, bf, 0u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_down_inj_mma(dn, bf, bf, bf, bf, 0xFFFFFFFFu, 4u, nullptr) == kInv);
  HcLinView bad = dn;
  bad.K = 64u;  // implied D = 16 (% 32 != 0)
  W5_CHECK(launch_hc_prefill_down_inj_mma(bad, bf, nullptr, bf, nullptr, 17u, 4u, nullptr) == kInv);
  bad = dn;
  bad.R = 96u;
  W5_CHECK(launch_hc_prefill_down_inj_mma(bad, bf, nullptr, bf, nullptr, 17u, 4u, nullptr) == kInv);
  bad = dn;
  bad.sc = bf_odd;
  W5_CHECK(launch_hc_prefill_down_inj_mma(bad, bf, nullptr, bf, nullptr, 17u, 4u, nullptr) == kInv);
  bad = dn;
  bad.sc = nullptr;
  W5_CHECK(launch_hc_prefill_down_inj_mma(bad, bf, nullptr, bf, nullptr, 17u, 4u, nullptr) == kInv);
  bad = dn;
  bad.w = bf + 3;
  W5_CHECK(launch_hc_prefill_down_inj_mma(bad, bf, nullptr, bf, nullptr, 17u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf + 1, bf, bf, f32, 17u, 32u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf, bf, bf, f32 + 1, 17u, 32u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf, bf, bf, nullptr, 17u, 32u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf, bf, bf, f32, 17u, 32u, 3u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf, bf, bf, f32, 17u, 48u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_prefill_up_mix_mma(up, bf, bf, bf, f32, 0xFFFFFFFFu, 32u, 4u, nullptr) ==
           kInv);
  bad = up;
  bad.R = 8320u;
  W5_CHECK(launch_hc_prefill_up_mix_mma(bad, bf, bf, bf, f32, 17u, 2080u, 4u, nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf, f32, bf, f32, bf, 1u, 1000u, 4u, 1e-6f,
                                                nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf, f32, bf, f32, bf, 1u, 2049u, 4u, 1e-6f,
                                                nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf_odd, f32, bf, f32, bf, 1u, 32u, 4u, 1e-6f,
                                                nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf, f32_mis, bf, f32, bf, 1u, 32u, 4u, 1e-6f,
                                                nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf, f32, nullptr, f32, bf, 1u, 2048u, 4u, 1e-6f,
                                                nullptr) == kInv);
  W5_CHECK(launch_hc_write_and_rms_norm_bf16_2d(bf, f32, bf, f32, bf, 0u, 2048u, 4u, 1e-6f,
                                                nullptr) == kInv);
#endif
  return true;
}
#endif

}  // namespace w5_test
