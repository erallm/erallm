// 0-GPU CPU parity test for chunk-64 WY Ozaki-2 GDN prefill (`src/prefill_gdn_chunk_wy.cu`).
#pragma once
// clang-format off
#include "cuda_engine_arena.h"
#include "trellis_gemv_core.cuh"
#include "test_qsa_gdn_ref.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
// clang-format on
namespace gdn_chunk_test {
using erallm_test::cpu_ref_gdn_prefill_stateful_fp32;
using erallm_test::SplitMix64;

enum class MmaQuant { kFp32, kOzaki2, kOzaki2Ftz, kOzaki2Rz, kFp16Raw, kBf16 };

constexpr float kF16MinNorm = 6.103515625e-5f, kLoScale = 2048.0f, kLoInv = 4.8828125e-4f;
inline float f16r(float x) {
  return trellis::f16_u16_to_f32_host(trellis::f32_to_f16_u16_host(x));
}
inline float ftz_h(float x, bool ftz) {
  return (ftz && std::fabs(x) < kF16MinNorm) ? 0.0f : x;
}
inline void split_h(float x, float& hi, float& lo) {
  hi = (std::fabs(x) < kF16MinNorm) ? 0.0f : f16r(x);
  lo = f16r((x - hi) * kLoScale);
}
inline float mq(float x, MmaQuant m) {
  return (m == MmaQuant::kFp16Raw) ? f16r(x)
         : (m == MmaQuant::kBf16)  ? erallm::bf16_round_f32_host(x)
                                   : x;
}
inline bool is_oz(MmaQuant m) {
  return m == MmaQuant::kOzaki2 || m == MmaQuant::kOzaki2Ftz || m == MmaQuant::kOzaki2Rz;
}
inline float fma_mma(float a, float b, float acc, bool rz) {
  if (!rz) return std::fma(a, b, acc);
  const double p = double(a) * b, q = double(acc), s = p + q, vp = s - q,
               e = (p - vp) + (q - (s - vp));
  float r = float(s);
  if (std::isfinite(s) && !std::isfinite(r))
    return (s > 0.0) ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
  const double rem = (s - double(r)) + e;
  return (std::isfinite(r) && ((r > 0.0f && rem < 0.0) || (r < 0.0f && rem > 0.0)))
             ? std::nextafter(r, 0.0f)
             : r;
}
// Zero-initialized 3-term Ozaki-2 inner product mirroring GPU scaled lo-first order (optional FTZ / RZ, R15/R17).
inline float oz_dot(const float* a_hi, const float* a_lo, const float* b_hi, const float* b_lo,
                    uint32_t L, size_t sa = 1u, size_t sb = 1u, bool ftz = false, bool rz = false) {
  float acc = 0.0f;
  for (uint32_t k = 0u; k < L; ++k)
    acc = fma_mma(ftz_h(a_hi[k * sa], ftz), ftz_h(b_lo[k * sb], ftz), acc, rz);
  for (uint32_t k = 0u; k < L; ++k)
    acc = fma_mma(ftz_h(a_lo[k * sa], ftz), ftz_h(b_hi[k * sb], ftz), acc, rz);
  acc *= kLoInv;
  for (uint32_t k = 0u; k < L; ++k)
    acc = fma_mma(ftz_h(a_hi[k * sa], ftz), ftz_h(b_hi[k * sb], ftz), acc, rz);
  return acc;
}

constexpr uint32_t kC = 64u, kTile = 32u;
constexpr float kMaxOp = 64.0f, kMaxK2Sq = 1.010025f, kMaxQ2Sq = 1.0f, kErrTol = 1.0e-3f;

inline bool out_of(float x, float lim) {
  return !(std::fabs(x) <= lim);
}
inline float oz_err(float a2, float b2) {
  return (a2 == 0.0f || b2 == 0.0f)
             ? 0.0f
             : (1.65e-5f * a2 * b2 + 7.0e-7f * (a2 + b2) + std::min(1.01f * a2 * b2, 5.0e-7f));
}

struct ChunkBufs {
  std::vector<double> gc;
  std::vector<float> beta, q, k, v, a, u, w, w_hi, w_lo, sq, sq_hi, sq_lo, vn;
  float q2 = 0.0f, k2 = 0.0f, w2 = 0.0f, kd_frob = 0.0f;
  bool flag = false;  // Stage-1 chunk flag
  uint32_t c_len = 0u, tiles = 0u;
  ChunkBufs(uint32_t dk, uint32_t dv)
      : gc(kC),
        beta(kC),
        q(kC * dk),
        k(kC * dk),
        v(kC * dv),
        a(kC * kC),
        u(kC * dv),
        w(kC * dk),
        w_hi(kC * dk),
        w_lo(kC * dk),
        sq(static_cast<size_t>(dk) * dv),
        sq_hi(static_cast<size_t>(dk) * dv),
        sq_lo(static_cast<size_t>(dk) * dv),
        vn(kC * dv) {}
};

// Exact mirror of k_gdn_chunk_wy_prep monotonic FP64 sequential log-decay scan (gc[i] <= gc[j] <= 0).
inline void sequential_scan_gc(const float* G, uint32_t t0, uint32_t T, uint32_t hv, uint32_t HV,
                               double* gc) {
  double acc = 0.0;
  for (uint32_t i = 0u; i < kC; ++i) {
    const uint32_t t = t0 + i;
    const double lg =
        (t < T)
            ? std::log(static_cast<double>(std::max(G[static_cast<size_t>(t) * HV + hv], 1e-30f)))
            : 0.0;
    acc += lg;
    gc[i] = acc;
  }
}

// Legacy FP32 scans retained only to prove R3-m2 (mode=1) and R7-B1 (mode=2) regressions are discriminative.
inline void legacy_scan_gc(const float* G, uint32_t t0, uint32_t T, uint32_t hv, uint32_t HV,
                           double* gc, int mode) {
  if (mode == 2) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < kC; ++i) {
      const uint32_t t = t0 + i;
      acc += (t < T) ? std::log(std::max(G[static_cast<size_t>(t) * HV + hv], 1e-30f)) : 0.0f;
      gc[i] = static_cast<double>(acc);
    }
    return;
  }
  float la[32], lb[32], pair[32], incl[32];
  for (uint32_t l = 0u; l < 32u; ++l) {
    const uint32_t ta = t0 + 2u * l, tb = ta + 1u;
    la[l] = (ta < T) ? std::log(std::max(G[static_cast<size_t>(ta) * HV + hv], 1e-30f)) : 0.0f;
    lb[l] = (tb < T) ? std::log(std::max(G[static_cast<size_t>(tb) * HV + hv], 1e-30f)) : 0.0f;
    pair[l] = la[l] + lb[l];
    incl[l] = pair[l];
  }
  for (uint32_t o = 1u; o < 32u; o <<= 1u) {
    float prev[32];
    std::copy(incl, incl + 32, prev);
    for (uint32_t l = o; l < 32u; ++l) incl[l] = prev[l] + prev[l - o];
  }
  for (uint32_t l = 0u; l < 32u; ++l) {
    gc[2u * l] = static_cast<double>((incl[l] - pair[l]) + la[l]);
    gc[2u * l + 1u] = static_cast<double>(incl[l]);
  }
}

// Stage 1: masked load, monotonic FP64 log-decay scan, A, forward-substitution U/W, Ozaki-2 W split, norms & flag.
inline void stage1(const float* Q, const float* K, const float* V, const float* G, const float* B,
                   uint32_t t0, uint32_t T, uint32_t hv, uint32_t hk, uint32_t HK, uint32_t HV,
                   uint32_t DK, uint32_t DV, ChunkBufs& cb, int legacy_scan = 0) {
  if (legacy_scan != 0)
    legacy_scan_gc(G, t0, T, hv, HV, cb.gc.data(), legacy_scan);
  else
    sequential_scan_gc(G, t0, T, hv, HV, cb.gc.data());
  cb.c_len = std::min(kC, T - t0);
  const double gl = cb.gc[cb.c_len - 1u];
  bool bad = false;
  float q2 = 0.0f, k2 = 0.0f, kf_sq = 0.0f;
  for (uint32_t i = 0u; i < kC; ++i) {
    const uint32_t t = t0 + i;
    const bool ok = t < T;
    const float gt = ok ? G[static_cast<size_t>(t) * HV + hv] : 1.0f;
    bad = bad || !(gt >= 1e-30f && gt <= 1.0f);
    cb.beta[i] = ok ? B[static_cast<size_t>(t) * HV + hv] : 0.0f;
    bad = bad || !(cb.beta[i] >= 0.0f && cb.beta[i] <= 1.0f);
    float qq = 0.0f, kk = 0.0f;
    for (uint32_t d = 0u; d < DK; ++d) {
      cb.q[i * DK + d] = ok ? Q[(static_cast<size_t>(t) * HK + hk) * DK + d] : 0.0f;
      cb.k[i * DK + d] = ok ? K[(static_cast<size_t>(t) * HK + hk) * DK + d] : 0.0f;
      bad = bad || out_of(cb.q[i * DK + d], kMaxOp) || out_of(cb.k[i * DK + d], kMaxOp);
      qq += cb.q[i * DK + d] * cb.q[i * DK + d];
      kk += cb.k[i * DK + d] * cb.k[i * DK + d];
    }
    if (i < cb.c_len) {
      bad = bad || !(kk <= kMaxK2Sq) || !(qq <= kMaxQ2Sq);
      q2 = std::max(q2, std::sqrt(qq));
      k2 = std::max(k2, std::sqrt(kk));
      const float ef = std::exp(static_cast<float>(gl - cb.gc[i]));
      kf_sq = std::fma(ef * ef, kk, kf_sq);
    }
    for (uint32_t c = 0u; c < DV; ++c) {
      cb.v[i * DV + c] = ok ? V[(static_cast<size_t>(t) * HV + hv) * DV + c] : 0.0f;
      bad = bad || out_of(cb.v[i * DV + c], kMaxOp);
    }
  }
  for (uint32_t i = 0u; i < kC; ++i) {
    for (uint32_t j = 0u; j < kC; ++j) {
      float dot = 0.0f;
      for (uint32_t d = 0u; d < DK; ++d) dot = std::fma(cb.k[i * DK + d], cb.k[j * DK + d], dot);
      cb.a[i * kC + j] =
          (j < i) ? cb.beta[i] * std::exp(static_cast<float>(cb.gc[i] - cb.gc[j])) * dot : 0.0f;
    }
  }
  auto solve = [&](std::vector<float>& x, uint32_t ncol, auto rhs) {
    for (uint32_t col = 0u; col < ncol; ++col) {
      for (uint32_t i = 0u; i < kC; ++i) {
        float acc = rhs(i, col);
        for (uint32_t j = 0u; j < i; ++j) acc = std::fma(-cb.a[i * kC + j], x[j * ncol + col], acc);
        x[i * ncol + col] = acc;
      }
    }
  };
  solve(cb.u, DV, [&](uint32_t i, uint32_t c) { return cb.beta[i] * cb.v[i * DV + c]; });
  solve(cb.w, DK, [&](uint32_t i, uint32_t d) {
    return cb.beta[i] * std::exp(static_cast<float>(cb.gc[i])) * cb.k[i * DK + d];
  });
  for (const float x : cb.u) bad = bad || out_of(x, kMaxOp);
  float w2 = 0.0f;
  for (uint32_t i = 0u; i < kC; ++i) {
    float ww = 0.0f;
    for (uint32_t d = 0u; d < DK; ++d) {
      const float wv = cb.w[i * DK + d];
      bad = bad || out_of(wv, kMaxOp);
      ww += wv * wv;
      split_h(wv, cb.w_hi[i * DK + d], cb.w_lo[i * DK + d]);
    }
    if (i < cb.c_len) w2 = std::max(w2, std::sqrt(ww));
  }
  cb.q2 = q2;
  cb.k2 = k2;
  cb.w2 = w2;
  cb.kd_frob = std::sqrt(kf_sq);
  bad = bad || out_of(q2 * k2, kMaxOp) || out_of(w2, kMaxOp) || !std::isfinite(cb.kd_frob);
  cb.flag = bad;
}

// Production `k_gdn_prefill_stateful_fp32` (and the Wave 6D warp-only kernel, `wave6d_gdn_core.cu`) 8-group reduction
// tree `((w0 + w1) + w2) + w3` for one `(t, hv, c)` step, shared by the CPU oracle and fallback.
inline void prod_gdn_step_col(float* S, float* yt, const float* q, const float* k, float v_val,
                              float gt, float bt, uint32_t DK, uint32_t DV, uint32_t c) {
  const uint32_t kpg = DK >> 3u;
  float wkv[4];
  for (uint32_t w = 0u; w < 4u; ++w) {
    float p0 = 0.0f, p1 = 0.0f;
    const uint32_t b0 = (2u * w) * kpg, b1 = b0 + kpg;
    for (uint32_t d = 0u; d < kpg; ++d) {
      const float s = S[static_cast<size_t>(b0 + d) * DV + c] * gt;
      S[static_cast<size_t>(b0 + d) * DV + c] = s;
      p0 = std::fma(s, k[b0 + d], p0);
    }
    for (uint32_t d = 0u; d < kpg; ++d) {
      const float s = S[static_cast<size_t>(b1 + d) * DV + c] * gt;
      S[static_cast<size_t>(b1 + d) * DV + c] = s;
      p1 = std::fma(s, k[b1 + d], p1);
    }
    wkv[w] = p0 + p1;
  }
  const float kv = ((wkv[0] + wkv[1]) + wkv[2]) + wkv[3];
  const float delta = (v_val - kv) * bt;
  float wy[4];
  for (uint32_t w = 0u; w < 4u; ++w) {
    float p0 = 0.0f, p1 = 0.0f;
    const uint32_t b0 = (2u * w) * kpg, b1 = b0 + kpg;
    for (uint32_t d = 0u; d < kpg; ++d) {
      const float s = std::fma(k[b0 + d], delta, S[static_cast<size_t>(b0 + d) * DV + c]);
      S[static_cast<size_t>(b0 + d) * DV + c] = s;
      p0 = std::fma(s, q[b0 + d], p0);
    }
    for (uint32_t d = 0u; d < kpg; ++d) {
      const float s = std::fma(k[b1 + d], delta, S[static_cast<size_t>(b1 + d) * DV + c]);
      S[static_cast<size_t>(b1 + d) * DV + c] = s;
      p1 = std::fma(s, q[b1 + d], p1);
    }
    wy[w] = p0 + p1;
  }
  yt[c] = ((wy[0] + wy[1]) + wy[2]) + wy[3];
}

// Production-order FP32 CPU oracle mirroring `k_gdn_prefill_stateful_fp32` 8-group reductions.
inline void cpu_ref_gdn_prefill_prod_fp32(const float* Q, const float* K, const float* V,
                                          const float* G, const float* B, float* state, float* Y,
                                          uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                          uint32_t DV) {
  const uint32_t ratio = HV / HK;
  for (uint32_t ti = 0u; ti < T; ++ti) {
    for (uint32_t hv = 0u; hv < HV; ++hv) {
      const uint32_t hk = hv / ratio;
      const float gt = G[static_cast<size_t>(ti) * HV + hv];
      const float bt = B[static_cast<size_t>(ti) * HV + hv];
      const float* qt = Q + (static_cast<size_t>(ti) * HK + hk) * DK;
      const float* kt = K + (static_cast<size_t>(ti) * HK + hk) * DK;
      const float* vt = V + (static_cast<size_t>(ti) * HV + hv) * DV;
      float* yt = Y + (static_cast<size_t>(ti) * HV + hv) * DV;
      float* st = state + static_cast<size_t>(hv) * DK * DV;
      for (uint32_t c = 0u; c < DV; ++c) {
        prod_gdn_step_col(st, yt, qt, kt, vt[c], gt, bt, DK, DV, c);
      }
    }
  }
}

// Stage-2 FP32 fallback for columns [c0, c0 + kTile): exact 8-group production reduction order.
inline void fallback_tile(float* S, float* Y, uint32_t c0, uint32_t t0, uint32_t hv, uint32_t HV,
                          uint32_t DK, uint32_t DV, const float* G, const ChunkBufs& cb) {
  for (uint32_t i = 0u; i < cb.c_len; ++i) {
    const uint32_t t = t0 + i;
    const float gt = G[static_cast<size_t>(t) * HV + hv];
    const float bt = cb.beta[i];
    float* yt = Y + (static_cast<size_t>(t) * HV + hv) * DV;
    for (uint32_t c = c0; c < c0 + kTile; ++c) {
      prod_gdn_step_col(S, yt, cb.q.data() + i * DK, cb.k.data() + i * DK, cb.v[i * DV + c], gt, bt,
                        DK, DV, c);
    }
  }
}

// Stage 2 + 3 for one chunk, per 32-col tile: spectral-L2 + FMA/decay guard; on any trip marks
// `rewound[tb]` so `cpu_chunk_wy_gdn_prefill` rewinds that 32-col tile to untouched S_0 [0, T).
inline void stage23(float* S, float* Y, uint32_t t0, uint32_t hv, uint32_t HV, uint32_t DK,
                    uint32_t DV, MmaQuant m, bool guard, float max_q2_tail, ChunkBufs& cb,
                    std::vector<float>& cum_s2, std::vector<uint8_t>& rewound,
                    bool use_padded_endpoint = false, bool record_kf = false,
                    float* max_key_decay_out = nullptr, uint32_t* kf_obs_out = nullptr) {
  for (size_t e = 0u; e < cb.sq.size(); ++e) {
    cb.sq[e] = mq(S[e], m);
    split_h(S[e], cb.sq_hi[e], cb.sq_lo[e]);
  }
  const double gl = use_padded_endpoint ? cb.gc[kC - 1u] : cb.gc[cb.c_len - 1u];
  const float decay = std::exp(static_cast<float>(gl));
  const float sqrt_c = std::sqrt(static_cast<float>(cb.c_len));
  const float sqrt_dk = std::sqrt(static_cast<float>(DK));
  std::vector<float> p_hi(kC), p_lo(kC), p_raw(kC);
  std::vector<float> q_hi(kC * DK), q_lo(kC * DK), k_hi(kC * DK), k_lo(kC * DK);
  for (size_t e = 0u; e < cb.q.size(); ++e) {
    split_h(cb.q[e], q_hi[e], q_lo[e]);
    split_h(cb.k[e], k_hi[e], k_lo[e]);
  }

  for (uint32_t tb = 0u; tb < DV / kTile; ++tb) {
    ++cb.tiles;
    if (rewound[tb]) continue;
    const uint32_t c0 = tb * kTile;
    bool bad = false;
    float s2 = 0.0f, vn2 = 0.0f;
    for (uint32_t c = c0; c < c0 + kTile; ++c) {
      float ss = 0.0f;
      for (uint32_t d = 0u; d < DK; ++d) {
        const float sv = S[static_cast<size_t>(d) * DV + c];
        bad = bad || out_of(sv, kMaxOp);
        ss += sv * sv;
      }
      s2 = std::max(s2, std::sqrt(ss));
    }
    const bool ftz = (m == MmaQuant::kOzaki2Ftz), rz = (m == MmaQuant::kOzaki2Rz);
    for (uint32_t c = c0; c < c0 + kTile; ++c) {
      float vv = 0.0f;
      for (uint32_t i = 0u; i < kC; ++i) {
        float acc = 0.0f;
        if (is_oz(m)) {
          // R16-m1: pass S first so oz_dot accumulates W_lo @ S_hi before W_hi @ S_lo, matching CUDA Stage 2.
          acc = oz_dot(&cb.sq_hi[c], &cb.sq_lo[c], &cb.w_hi[i * DK], &cb.w_lo[i * DK], DK, DV, 1u,
                       ftz, rz);
        } else {
          for (uint32_t d = 0u; d < DK; ++d) {
            const float wv = (m == MmaQuant::kFp32) ? cb.w[i * DK + d]
                                                    : mq(cb.w[i * DK + d], MmaQuant::kFp16Raw);
            acc = std::fma(wv, cb.sq[static_cast<size_t>(d) * DV + c], acc);
          }
        }
        const float u_val = cb.u[i * DV + c];
        const float vn = u_val - acc;
        cb.vn[i * DV + c] = vn;
        bad = bad || out_of(u_val, kMaxOp) || out_of(vn, kMaxOp);
        if (i < cb.c_len) vv += vn * vn;
      }
      vn2 = std::max(vn2, std::sqrt(vv));
    }

    const float e_u0 = oz_err(cb.w2, s2);
    const float fma_rel = static_cast<float>(cb.c_len) * 8.0e-8f;
    const float dec_rel = (gl < 0.0) ? (static_cast<float>(cb.c_len) * 1.5e-7f + 1.0e-6f) : 0.0f;
    const float seq_rel = dec_rel + fma_rel;
    const float e_dec_s = seq_rel * (s2 + cb.kd_frob * vn2);
    const float e_skv_l2 =
        (cb.kd_frob == 0.0f || vn2 == 0.0f)
            ? 0.0f
            : (9.0e-6f * cb.kd_frob * vn2 + 7.0e-7f * (cb.kd_frob + sqrt_dk * vn2) +
               std::min(1.01f * cb.kd_frob * vn2, 3.0e-6f));
    const float e_s_chunk = cb.kd_frob * sqrt_c * e_u0 + e_skv_l2 + e_dec_s;
    const float new_cum = decay * cum_s2[tb] + e_s_chunk;
    const float p2 = sqrt_c * cb.q2 * cb.k2;
    const float p1 = static_cast<float>(cb.c_len) * cb.q2 * cb.k2;
    const float e_y = cb.q2 * cum_s2[tb] + oz_err(cb.q2, s2) + p1 * e_u0 +
                      sqrt_c * oz_err(cb.q2, cb.k2) * vn2 + oz_err(p2, vn2) +
                      seq_rel * (cb.q2 * s2 + p2 * vn2);
    const bool need_fp32 =
        guard && (bad || !(new_cum * max_q2_tail <= kErrTol) || !(e_y <= kErrTol));
    if (need_fp32) {
      rewound[tb] = 1u;
      continue;
    }
    cum_s2[tb] = new_cum;

    std::vector<float> kd_hi(kC), kd_lo(kC), vn_hi(kC * kTile), vn_lo(kC * kTile);
    for (uint32_t j = 0u; j < cb.c_len; ++j) {
      for (uint32_t c = 0u; c < kTile; ++c) {
        split_h(cb.vn[j * DV + c0 + c], vn_hi[j * kTile + c], vn_lo[j * kTile + c]);
      }
    }
    for (uint32_t d = 0u; d < DK; ++d) {
      for (uint32_t j = 0u; j < cb.c_len; ++j) {
        const float kf = std::exp(static_cast<float>(gl - cb.gc[j]));
        if (record_kf && max_key_decay_out != nullptr) {
          *max_key_decay_out = std::max(*max_key_decay_out, kf);
          if (kf_obs_out != nullptr) ++(*kf_obs_out);
        }
        split_h(cb.k[j * DK + d] * kf, kd_hi[j], kd_lo[j]);
      }
      for (uint32_t c = 0u; c < kTile; ++c) {
        float acc = S[static_cast<size_t>(d) * DV + c0 + c];
        if (is_oz(m)) {
          const float ds = oz_dot(kd_hi.data(), kd_lo.data(), &vn_hi[c], &vn_lo[c], cb.c_len, 1u,
                                  kTile, ftz, rz);
          acc = std::fma(acc, decay, ds);
        } else {
          acc *= decay;
          for (uint32_t j = 0u; j < cb.c_len; ++j) {
            const float kf = std::exp(static_cast<float>(gl - cb.gc[j]));
            const float kd = mq(cb.k[j * DK + d] * kf, m);
            acc = std::fma(kd, mq(cb.vn[j * DV + c0 + c], m), acc);
          }
        }
        S[static_cast<size_t>(d) * DV + c0 + c] = acc;
      }
    }
    for (uint32_t i = 0u; i < cb.c_len; ++i) {
      for (uint32_t j = 0u; j < cb.c_len; ++j) {
        float dot = 0.0f;
        if (j <= i) {
          if (is_oz(m)) {
            dot = oz_dot(&q_hi[i * DK], &q_lo[i * DK], &k_hi[j * DK], &k_lo[j * DK], DK, 1u, 1u,
                         ftz, rz);
          } else {
            for (uint32_t d = 0u; d < DK; ++d)
              dot = std::fma(mq(cb.q[i * DK + d], m), mq(cb.k[j * DK + d], m), dot);
          }
        }
        const float pv = (j <= i) ? std::exp(static_cast<float>(cb.gc[i] - cb.gc[j])) * dot : 0.0f;
        split_h(pv, p_hi[j], p_lo[j]);
        p_raw[j] = mq(pv, m);
      }
      float* yt = Y + (static_cast<size_t>(t0 + i) * HV + hv) * DV;
      const float eg = std::exp(static_cast<float>(cb.gc[i]));
      for (uint32_t c = 0u; c < kTile; ++c) {
        float inter = 0.0f;
        if (is_oz(m)) {
          inter = oz_dot(&q_hi[i * DK], &q_lo[i * DK], &cb.sq_hi[c0 + c], &cb.sq_lo[c0 + c], DK, 1u,
                         DV, ftz, rz);
          const float pv =
              oz_dot(p_hi.data(), p_lo.data(), &vn_hi[c], &vn_lo[c], cb.c_len, 1u, kTile, ftz, rz);
          yt[c0 + c] = std::fma(inter, eg, pv);
        } else {
          for (uint32_t d = 0u; d < DK; ++d) {
            inter = std::fma(mq(cb.q[i * DK + d], m), cb.sq[static_cast<size_t>(d) * DV + c0 + c],
                             inter);
          }
          float acc = inter * eg;
          for (uint32_t j = 0u; j < cb.c_len; ++j)
            acc = std::fma(p_raw[j], mq(cb.vn[j * DV + c0 + c], m), acc);
          yt[c0 + c] = acc;
        }
      }
    }
  }
}

inline uint32_t cpu_chunk_wy_gdn_prefill(
    const float* Q, const float* K, const float* V, const float* G, const float* B, float* state,
    float* Y, uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK, uint32_t DV, MmaQuant m,
    bool guard = true, uint32_t* total_tiles = nullptr, bool use_padded_endpoint = false,
    float* max_key_decay_out = nullptr, int legacy_scan = 0, uint32_t probe_chunk = ~0u,
    uint32_t* kf_obs_out = nullptr) {
  const uint32_t n_chunks = (T + kC - 1u) / kC;
  if (max_key_decay_out != nullptr) *max_key_decay_out = 0.0f;
  if (kf_obs_out != nullptr) *kf_obs_out = 0u;
  uint32_t tot_tiles = 0u, tot_fb = 0u;
  for (uint32_t hv = 0u; hv < HV; ++hv) {
    const uint32_t hk = hv / (HV / HK);
    float* S = state + static_cast<size_t>(hv) * DK * DV;
    std::vector<float> s_init(S, S + static_cast<size_t>(DK) * DV);
    std::vector<ChunkBufs> chunks;
    chunks.reserve(n_chunks);
    bool head_flag = false;
    float max_q2_tail = 1.0f;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
      chunks.emplace_back(DK, DV);
      stage1(Q, K, V, G, B, c * kC, T, hv, hk, HK, HV, DK, DV, chunks.back(), legacy_scan);
      if (chunks[c].flag) head_flag = true;
      max_q2_tail = std::max(max_q2_tail, chunks[c].q2);
    }
    const uint32_t n_tiles = DV / kTile;
    std::vector<float> cum_s2(n_tiles, 0.0f);
    std::vector<uint8_t> rewound(n_tiles, (guard && head_flag) ? 1u : 0u);
    for (uint32_t c = 0u; c < n_chunks; ++c) {
      const bool rec = (probe_chunk == ~0u || c == probe_chunk);
      stage23(S, Y, c * kC, hv, HV, DK, DV, m, guard, max_q2_tail, chunks[c], cum_s2, rewound,
              use_padded_endpoint, rec, max_key_decay_out, kf_obs_out);
      tot_tiles += chunks[c].tiles;
    }
    for (uint32_t tb = 0u; tb < n_tiles; ++tb) {
      if (!rewound[tb]) continue;
      const uint32_t c0 = tb * kTile;
      for (uint32_t d = 0u; d < DK; ++d) {
        std::copy_n(&s_init[static_cast<size_t>(d) * DV + c0], kTile,
                    &S[static_cast<size_t>(d) * DV + c0]);
      }
      for (uint32_t c = 0u; c < n_chunks; ++c) {
        fallback_tile(S, Y, c0, c * kC, hv, HV, DK, DV, G, chunks[c]);
        ++tot_fb;
      }
    }
  }
  if (total_tiles != nullptr) *total_tiles += tot_tiles;
  return tot_fb;
}

// Finite-only comparator: any NaN / inf in either vector fails before subtraction; reports the first failure.
inline bool compare_finite(const std::vector<float>& a, const std::vector<float>& b, float tol,
                           const char* what, float* max_abs = nullptr, bool quiet = false) {
  float mx = 0.0f;
  if (a.size() != b.size()) {
    if (!quiet) std::fprintf(stderr, "[FAIL] %s: size %zu != %zu\n", what, a.size(), b.size());
    return false;
  }
  for (size_t i = 0u; i < a.size(); ++i) {
    const bool finite = std::isfinite(a[i]) && std::isfinite(b[i]);
    const float d = finite ? std::fabs(a[i] - b[i]) : 0.0f;
    if (!finite || !(d <= tol)) {
      if (!quiet) {
        std::fprintf(stderr,
                     "[FAIL] %s: first failure at index %zu: got %.9g ref %.9g (%s, tol %.1e)\n",
                     what, i, a[i], b[i], finite ? "diff over tol" : "non-finite", tol);
      }
      if (max_abs != nullptr)
        *max_abs = finite ? std::max(mx, d) : std::numeric_limits<float>::infinity();
      return false;
    }
    mx = std::max(mx, d);
  }
  if (max_abs != nullptr) *max_abs = mx;
  return true;
}
#include "test_gdn_chunk_ref_part2.h"
