// GPU regression test for opt-in calibrated probit soft-boundary MoE routing (`probit_router_kernels.cu`):
// (a) `sigma = 0` and out-of-band rows are bit-identical to the hard top-8 routers, decode
//     (`k_router_topk_plus_shared`, shared expert kept in slot `topk`) and prefill (`k_moe_prefill_router_topk`),
//     with the `-1` sentinel / weight 0 in slot 8; in-band decode and prefill rows agree bit for bit; the decode
//     probit router replays bit-identically from a CUDA Graph;
// (b) the three canonical fixtures `delta / sigma in {0, 1, 1.5}` -> `q in {0.5, 0.76025, 0.85558}` on the device
//     `probit::probit_q`, and the in-band router weights vs an FP64 host blend;
// (c) an in-band slot-8 weight that is exactly 0.0f (underflowed softmax) emits the sentinel `-1`, weight 0;
// (d) dead-slot ids `-1` and `0x7FFFFFFF` with NaN-poisoned dead-slot buffers / weights: the decode ragged MoE
//     (`trellis::launch_trellis_ragged_moe`, split-K counters) and the masked prefill combine (vec4 and scalar)
//     leak no NaN and match the run without dead slots bit for bit.
// Build (sm_89): nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Isrc tests/test_probit_gpu.cu -L<lib dir>
//   -lerallm_cuda -lcublas -o test_probit_gpu
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

#include "erallm_internal.h"
#include "probit_router.cuh"
#include "verify_exact.h"

namespace {

int g_fail = 0;

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                        \
    }                                                                                      \
  } while (0)

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, n_ * sizeof(T) + 16)); }
  Dev(const std::vector<T>& h) : Dev(h.size()) { up(h); }
  ~Dev() { cudaFree(p); }
  void up(const std::vector<T>& h) {
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void poison() { CK(cudaMemset(p, 0xFF, n * sizeof(T))); }  // float NaN / int -1
  std::vector<T> down() const {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

void report(bool ok, const char* what) {
  if (!ok) ++g_fail;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
}

uint32_t fbits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, 4);
  return u;
}

float bf16_to_f32_h(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_bf16_h(float f) {  // round-to-nearest-even (finite inputs)
  const uint32_t u = fbits(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

constexpr uint32_t NE = 256u, K = 8u, TOPK_P = K + 1u;

// Distinct BF16-exact logits (step 1/32 in [-4, 4)), shuffled per row; decode f32 == prefill bf16 values.
void make_rows(std::mt19937& rng, uint32_t M, std::vector<float>& lg_f32,
               std::vector<uint16_t>& lg_bf16, std::vector<float>& sh_f32,
               std::vector<uint16_t>& sh_bf16) {
  lg_f32.assign(static_cast<size_t>(M) * NE, 0.0f);
  lg_bf16.assign(lg_f32.size(), 0u);
  sh_f32.assign(M, 0.0f);
  sh_bf16.assign(M, 0u);
  std::vector<uint32_t> perm(NE);
  std::uniform_real_distribution<float> du(-2.0f, 2.0f);
  for (uint32_t m = 0; m < M; ++m) {
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t e = 0; e < NE; ++e) {
      const float v = (static_cast<float>(perm[e]) - 128.0f) / 32.0f;
      lg_bf16[static_cast<size_t>(m) * NE + e] = f32_to_bf16_h(v);
      lg_f32[static_cast<size_t>(m) * NE + e] = bf16_to_f32_h(f32_to_bf16_h(v));
    }
    sh_bf16[m] = f32_to_bf16_h(du(rng));
    sh_f32[m] = bf16_to_f32_h(sh_bf16[m]);
  }
}

struct DecodeOut {
  std::vector<int32_t> ids;
  std::vector<float> wts;
};

DecodeOut run_decode_hard(const std::vector<float>& lg, const std::vector<float>& sh, uint32_t M) {
  Dev<float> d_lg(lg), d_sh(sh);
  Dev<int32_t> d_ids(static_cast<size_t>(M) * (K + 1u));
  Dev<float> d_wts(static_cast<size_t>(M) * (K + 1u));
  CK(q4dec::launch_router_topk_plus_shared_m(d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE, K, true, 0));
  CK(cudaDeviceSynchronize());
  return {d_ids.down(), d_wts.down()};
}

DecodeOut run_decode_probit(const std::vector<float>& lg, const std::vector<float>& sh, uint32_t M,
                            float sigma, float tau, uint32_t flags = 0u, float taper_lo = 0.0f,
                            unsigned long long* stats = nullptr) {
  Dev<float> d_lg(lg), d_sh(sh);
  Dev<int32_t> d_ids(static_cast<size_t>(M) * (TOPK_P + 1u));
  Dev<float> d_wts(static_cast<size_t>(M) * (TOPK_P + 1u));
  d_ids.poison();
  d_wts.poison();
  CK(q4dec::launch_router_topk_plus_shared_probit_m(d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE, TOPK_P,
                                                    sigma, tau, flags, taper_lo, stats, 0));
  CK(cudaDeviceSynchronize());
  return {d_ids.down(), d_wts.down()};
}

struct PrefillOut {
  std::vector<int32_t> ids;
  std::vector<float> wts, sh_g;
};

PrefillOut run_prefill(const std::vector<uint16_t>& lg, const std::vector<uint16_t>& sh, uint32_t T,
                       bool probit_on, float sigma, float tau, uint32_t flags = 0u,
                       float taper_lo = 0.0f, unsigned long long* stats = nullptr) {
  const uint32_t topk = probit_on ? TOPK_P : K;
  Dev<uint16_t> d_lg(lg), d_sh(sh);
  Dev<int32_t> d_ids(static_cast<size_t>(T) * topk);
  Dev<float> d_wts(static_cast<size_t>(T) * topk), d_g(T);
  d_ids.poison();
  d_wts.poison();
  if (probit_on) {
    CK(q4pre::launch_moe_prefill_router_topk_probit(d_lg.p, d_sh.p, d_ids.p, d_wts.p, d_g.p, T, NE,
                                                    topk, sigma, tau, flags, taper_lo, stats, 0));
  } else {
    CK(q4pre::launch_moe_prefill_router_topk(d_lg.p, d_sh.p, d_ids.p, d_wts.p, d_g.p, T, NE, topk,
                                             true, 0));
  }
  CK(cudaDeviceSynchronize());
  return {d_ids.down(), d_wts.down(), d_g.down()};
}

// Logit gap of the 8th / 9th selection on the host (distinct logits: selection == logit order).
float row_delta(const std::vector<float>& lg, uint32_t m) {
  std::vector<float> r(lg.begin() + static_cast<size_t>(m) * NE,
                       lg.begin() + static_cast<size_t>(m + 1u) * NE);
  std::sort(r.begin(), r.end(), std::greater<float>());
  return r[K - 1u] - r[K];
}

// (a) hard-equivalence: every row out of band (or sigma == 0).
void check_hard_equivalence(std::mt19937& rng, const char* label, bool sigma_zero) {
  constexpr uint32_t M = 64u;
  std::vector<float> lg, sh;
  std::vector<uint16_t> lgb, shb;
  make_rows(rng, M, lg, lgb, sh, shb);
  float min_delta = 1e30f;
  for (uint32_t m = 0; m < M; ++m) min_delta = std::min(min_delta, row_delta(lg, m));
  const float tau = 1.5f;
  const float sigma = sigma_zero ? 0.0f : min_delta / 2.0f;  // u >= 2 > tau on every row
  const DecodeOut h = run_decode_hard(lg, sh, M);
  const DecodeOut p = run_decode_probit(lg, sh, M, sigma, tau);
  bool ok = min_delta > 0.0f;
  for (uint32_t m = 0; m < M && ok; ++m) {
    const size_t hb = static_cast<size_t>(m) * (K + 1u),
                 pb = static_cast<size_t>(m) * (TOPK_P + 1u);
    for (uint32_t k = 0; k < K; ++k) {
      ok = ok && h.ids[hb + k] == p.ids[pb + k] && fbits(h.wts[hb + k]) == fbits(p.wts[pb + k]);
    }
    ok = ok && p.ids[pb + K] == probit::SENTINEL_EID && fbits(p.wts[pb + K]) == 0u;
    ok = ok && h.ids[hb + K] == static_cast<int32_t>(NE) &&
         p.ids[pb + TOPK_P] == static_cast<int32_t>(NE);
    ok = ok && fbits(h.wts[hb + K]) == fbits(p.wts[pb + TOPK_P]);
  }
  const PrefillOut ph = run_prefill(lgb, shb, M, false, 0.0f, tau);
  const PrefillOut pp = run_prefill(lgb, shb, M, true, sigma, tau);
  for (uint32_t t = 0; t < M && ok; ++t) {
    for (uint32_t k = 0; k < K; ++k) {
      ok = ok && ph.ids[t * K + k] == pp.ids[t * TOPK_P + k] &&
           fbits(ph.wts[t * K + k]) == fbits(pp.wts[t * TOPK_P + k]);
      // prefill == decode (same BF16 logits, same op order)
      ok = ok && pp.ids[t * TOPK_P + k] == p.ids[t * (TOPK_P + 1u) + k] &&
           fbits(pp.wts[t * TOPK_P + k]) == fbits(p.wts[t * (TOPK_P + 1u) + k]);
    }
    ok =
        ok && pp.ids[t * TOPK_P + K] == probit::SENTINEL_EID && fbits(pp.wts[t * TOPK_P + K]) == 0u;
    ok = ok && fbits(ph.sh_g[t]) == fbits(pp.sh_g[t]);
  }
  report(ok, label);
}

__global__ void k_test_q(const float* delta, const float* sigma, float* q, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) q[i] = probit::probit_q(delta[i], sigma[i]);
}

float host_erf_as(float x) {  // same f32 op order as `stq_probit_erf_pos`
  const float t = 1.0f / (1.0f + 0.3275911f * x);
  const float poly =
      (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
       0.254829592f) *
      t;
  return 1.0f - poly * std::exp(-x * x);
}

// (b) canonical fixtures on the device `probit_q`.
void check_fixtures() {
  const float us[3] = {0.0f, 1.0f, 1.5f};
  const double want[3] = {0.5, 0.7602499389065233, 0.8555778168267576};
  const float sigmas[4] = {1.0f, 0.025f, 0.5f, 3.0f};
  std::vector<float> dl, sg;
  for (float u : us) {
    for (float s : sigmas) {
      dl.push_back(u * s);
      sg.push_back(s);
    }
  }
  const uint32_t n = static_cast<uint32_t>(dl.size());
  Dev<float> d_dl(dl), d_sg(sg), d_q(n);
  k_test_q<<<1, 64>>>(d_dl.p, d_sg.p, d_q.p, n);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  const auto q = d_q.down();
  bool ok = true;
  for (uint32_t i = 0; i < n; ++i) {
    const double w = want[i / 4u];
    const float host = 0.5f * (1.0f + host_erf_as(dl[i] / (2.0f * sg[i])));
    const bool good = std::fabs(static_cast<double>(q[i]) - w) <= 2.5e-7 &&
                      std::fabs(q[i] - host) <= 2.0f * 1.2e-7f;
    if (!good) {
      std::printf("  fixture u=%g sigma=%g: q=%.9g want %.9g host %.9g\n", us[i / 4u], sg[i], q[i],
                  w, host);
    }
    ok = ok && good;
  }
  ok = ok && q[0] == 0.5f;
  report(ok, "(b) canonical fixtures q(0)=0.5, q(1)=0.76025, q(1.5)=0.85558 (device probit_q)");
}

// (b) in-band router weights vs an FP64 host blend, and in-band decode == prefill bit for bit.
void check_in_band(std::mt19937& rng) {
  constexpr uint32_t M = 32u;
  std::vector<float> lg, sh;
  std::vector<uint16_t> lgb, shb;
  make_rows(rng, M, lg, lgb, sh, shb);
  // The gap is 1/32 * (rank difference) >= 1/32; sigma = 1/32 / u with u = 1 on the tightest rows, tau = 2.
  const float sigma = 1.0f / 32.0f, tau = 2.0f;
  const DecodeOut p = run_decode_probit(lg, sh, M, sigma, tau);
  const PrefillOut pp = run_prefill(lgb, shb, M, true, sigma, tau);
  bool ok = true;
  uint32_t in_band_rows = 0u;
  for (uint32_t m = 0; m < M && ok; ++m) {
    const float* row = lg.data() + static_cast<size_t>(m) * NE;
    std::vector<uint32_t> order(NE);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b]; });
    double z = 0.0;
    for (uint32_t e = 0; e < NE; ++e) z += std::exp(static_cast<double>(row[e]) - row[order[0]]);
    double pk[TOPK_P], smk = 0.0;
    for (uint32_t k = 0; k < TOPK_P; ++k) {
      pk[k] = std::exp(static_cast<double>(row[order[k]]) - row[order[0]]) / z;
      if (k < K) smk += pk[k];
    }
    const float delta = row[order[K - 1u]] - row[order[K]];
    const bool in_band = delta < tau * sigma;
    double ref[TOPK_P];
    if (in_band) {
      ++in_band_rows;
      const double q = 0.5 * (1.0 + std::erf(static_cast<double>(delta) / (2.0 * sigma)));
      const double sm1 = smk - pk[K - 1u] + pk[K];
      for (uint32_t k = 0; k + 1u < K; ++k) ref[k] = pk[k] * (q / smk + (1.0 - q) / sm1);
      ref[K - 1u] = q * pk[K - 1u] / smk;
      ref[K] = (1.0 - q) * pk[K] / sm1;
    } else {
      for (uint32_t k = 0; k < K; ++k) ref[k] = pk[k] / smk;
      ref[K] = 0.0;
    }
    const size_t pb = static_cast<size_t>(m) * (TOPK_P + 1u);
    for (uint32_t k = 0; k < TOPK_P; ++k) {
      const int32_t want_id =
          (k == K && !in_band) ? probit::SENTINEL_EID : static_cast<int32_t>(order[k]);
      const double tol = std::ldexp(std::fabs(ref[k]), -7) + 1e-6;  // BF16 rounding + expf ulps
      ok = ok && p.ids[pb + k] == want_id && std::fabs(p.wts[pb + k] - ref[k]) <= tol;
      ok = ok && pp.ids[m * TOPK_P + k] == p.ids[pb + k] &&
           fbits(pp.wts[m * TOPK_P + k]) == fbits(p.wts[pb + k]);
    }
    if (!ok) std::printf("  in-band mismatch row %u (delta %g)\n", m, delta);
  }
  ok = ok && in_band_rows > 0u;
  report(ok, "(b) in-band blend vs FP64 reference; decode == prefill bit for bit");
}

// (c) in-band w9 == 0.0f cases -> sentinel -1 / weight 0 on both decode and prefill:
//   1. softmax underflow (pk[8] == 0);
//   2. positive pk[8] where erf(delta/(2*sigma)) saturates q to 1.0f;
//   3. positive pk[8] and positive (1 - q) where FP32 w9 > 0 but bf16_round_f32(w9) rounds to 0.0f.
void check_zero_w9() {
  auto verify_case = [&](const std::vector<float>& lg, float sigma, float tau, const char* tag) {
    std::vector<uint16_t> lgb(NE);
    for (uint32_t e = 0; e < NE; ++e) lgb[e] = f32_to_bf16_h(lg[e]);
    const std::vector<float> sh{0.5f};
    const std::vector<uint16_t> shb{f32_to_bf16_h(0.5f)};
    const DecodeOut p = run_decode_probit(lg, sh, 1u, sigma, tau);
    const PrefillOut pp = run_prefill(lgb, shb, 1u, true, sigma, tau);
    bool ok = p.ids[K] == probit::SENTINEL_EID && fbits(p.wts[K]) == 0u &&
              p.ids[TOPK_P] == static_cast<int32_t>(NE);
    ok = ok && pp.ids[K] == probit::SENTINEL_EID && fbits(pp.wts[K]) == 0u;
    for (uint32_t k = 0; k < K; ++k)
      ok = ok && p.ids[k] == static_cast<int32_t>(k) && pp.ids[k] == p.ids[k];
    if (!ok) std::printf("  check_zero_w9 failed: %s\n", tag);
    return ok;
  };
  // Case 1: softmax underflow of pk[8]
  std::vector<float> lg1(NE, -300.0f);
  lg1[0] = 0.0f;
  for (uint32_t e = 1; e < K; ++e) lg1[e] = -200.0f;
  lg1[K] = -201.0f;
  bool ok = verify_case(lg1, 1.0f, 1.5f, "softmax_underflow");

  // Case 2: positive pk[8] (~1e-5), in-band delta=9.0 < tau*sigma=10.0, erf(4.5) saturates q == 1.0f
  std::vector<float> lg2(NE, -20.0f);
  for (uint32_t e = 0; e < K; ++e) lg2[e] = 6.0f - 0.3f * static_cast<float>(e);
  lg2[K] = lg2[K - 1u] - 9.0f;
  ok = ok && (std::exp(lg2[K] - lg2[0]) > 0.0f);
  ok = ok && verify_case(lg2, 1.0f, 10.0f, "q_saturates_to_1");

  // Case 3: positive pk[8] (~1.11e-40 > 0 in FP32) and 1-q = 0.5*erfc(1) ~= 0.07865 > 0,
  // so FP32 w9 (~8.72e-42) > 0, yet w9 < 2^-134 (~4.59e-41) rounds to 0.0f in BF16.
  std::vector<float> lg3(NE, -120.0f);
  lg3[0] = 0.0f;
  for (uint32_t e = 1; e < K; ++e) lg3[e] = -88.0f;
  lg3[K] = -92.0f;  // delta = 4.0 < tau*sigma = 6.0 (sigma=2, tau=3), x = 1.0
  const float pk8_f32 = std::exp(lg3[K] - lg3[0]);
  ok = ok && (pk8_f32 > 0.0f) && (0.07865f * pk8_f32 > 0.0f);
  ok = ok && verify_case(lg3, 2.0f, 3.0f, "bf16_round_to_zero");

  report(
      ok,
      "(c) in-band w9 == 0.0f (underflow, q==1 saturation, BF16 round-to-zero) emits sentinel -1");
}

// CUDA Graph capture / replay of the decode probit router with a per-layer scalar sigma.
void check_graph(std::mt19937& rng) {
  constexpr uint32_t M = 4u;
  std::vector<float> lg, sh;
  std::vector<uint16_t> lgb, shb;
  make_rows(rng, M, lg, lgb, sh, shb);
  const DecodeOut eager = run_decode_probit(lg, sh, M, 1.0f / 32.0f, 2.0f);
  Dev<float> d_lg(lg), d_sh(sh);
  Dev<int32_t> d_ids(static_cast<size_t>(M) * (TOPK_P + 1u));
  Dev<float> d_wts(static_cast<size_t>(M) * (TOPK_P + 1u));
  cudaStream_t s = nullptr;
  CK(cudaStreamCreate(&s));
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  CK(q4dec::launch_router_topk_plus_shared_probit_m(d_lg.p, d_sh.p, d_ids.p, d_wts.p, M, NE, TOPK_P,
                                                    1.0f / 32.0f, 2.0f, 0u, 0.0f, nullptr, s));
  CK(cudaStreamEndCapture(s, &g));
  CK(cudaGraphInstantiate(&ge, g, 0));
  bool ok = true;
  for (int rep = 0; rep < 3; ++rep) {
    d_ids.poison();
    d_wts.poison();
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    const auto ids = d_ids.down();
    const auto wts = d_wts.down();
    for (size_t i = 0; i < ids.size(); ++i) {
      ok = ok && ids[i] == eager.ids[i] && fbits(wts[i]) == fbits(eager.wts[i]);
    }
  }
  CK(cudaGraphExecDestroy(ge));
  CK(cudaGraphDestroy(g));
  CK(cudaStreamDestroy(s));
  report(ok, "CUDA Graph replay of the probit router (scalar sigma) == eager, 3 replays");
}

struct Experts {
  static constexpr uint32_t NX = 3u;  // routed ids 0..2 valid
  uint32_t D, I;
  std::vector<Dev<uint32_t>*> tr;
  std::vector<Dev<uint16_t>*> f16;
  Dev<int32_t>* rates;
  Dev<int64_t>*g_tr, *g_su, *g_sv, *u_tr, *u_su, *u_sv, *d_tr, *d_su, *d_sv;
};

Dev<int64_t>* ptr_table(const std::vector<int64_t>& v) {
  return new Dev<int64_t>(v);
}

// Random rate-32 trellis words; suh / svh = 1.0 (f16).
Experts make_experts(std::mt19937& rng, uint32_t D, uint32_t I) {
  Experts ex{};
  ex.D = D;
  ex.I = I;
  auto words = [&](uint32_t k, uint32_t n) {
    std::vector<uint32_t> w(static_cast<size_t>(k) * n / 16u + 64u);  // + slack for neighbor reads
    for (uint32_t& x : w) x = rng();
    ex.tr.push_back(new Dev<uint32_t>(w));
    return reinterpret_cast<int64_t>(ex.tr.back()->p);
  };
  auto ones = [&](uint32_t n) {
    ex.f16.push_back(new Dev<uint16_t>(std::vector<uint16_t>(n, 0x3C00u)));
    return reinterpret_cast<int64_t>(ex.f16.back()->p);
  };
  std::vector<int64_t> gtr, gsu, gsv, utr, usu, usv, dtr, dsu, dsv;
  for (uint32_t e = 0; e < Experts::NX; ++e) {
    gtr.push_back(words(D, I));
    gsu.push_back(ones(D));
    gsv.push_back(ones(I));
    utr.push_back(words(D, I));
    usu.push_back(ones(D));
    usv.push_back(ones(I));
    dtr.push_back(words(I, D));
    dsu.push_back(ones(I));
    dsv.push_back(ones(D));
  }
  ex.rates = new Dev<int32_t>(std::vector<int32_t>(Experts::NX, 32));
  ex.g_tr = ptr_table(gtr);
  ex.g_su = ptr_table(gsu);
  ex.g_sv = ptr_table(gsv);
  ex.u_tr = ptr_table(utr);
  ex.u_su = ptr_table(usu);
  ex.u_sv = ptr_table(usv);
  ex.d_tr = ptr_table(dtr);
  ex.d_su = ptr_table(dsu);
  ex.d_sv = ptr_table(dsv);
  return ex;
}

std::vector<float> run_ragged(const Experts& ex, const std::vector<float>& x,
                              const std::vector<int32_t>& ids, const std::vector<float>& w,
                              uint32_t sk_gu, uint32_t sk_dn, int reps) {
  const uint32_t topk = static_cast<uint32_t>(ids.size()), D = ex.D, I = ex.I;
  Dev<float> d_x(x), d_w(w), part_gu(static_cast<size_t>(topk) * 2u * sk_gu * I);
  Dev<int32_t> d_ids(ids);
  Dev<uint32_t> ctr_gu(static_cast<size_t>(topk) * (I / 128u));
  Dev<uint32_t> ctr_dn(static_cast<size_t>(topk + 1u) * (D / 128u));
  Dev<float> dxp(static_cast<size_t>(topk) * I),
      part_dn(static_cast<size_t>(topk) * (sk_dn + 1u) * D);
  Dev<float> y(D);
  CK(cudaMemset(ctr_gu.p, 0, ctr_gu.n * sizeof(uint32_t)));
  CK(cudaMemset(ctr_dn.p, 0, ctr_dn.n * sizeof(uint32_t)));
  std::vector<float> out;
  for (int r = 0; r < reps; ++r) {  // counters self-reset: every replay must give the same bits
    part_gu.poison();
    dxp.poison();
    part_dn.poison();
    y.poison();
    CK(trellis::launch_trellis_ragged_moe(
        d_x.p, d_ids.p, d_w.p, ex.rates->p, ex.g_tr->p, ex.g_su->p, ex.g_sv->p, ex.rates->p,
        ex.u_tr->p, ex.u_su->p, ex.u_sv->p, ex.rates->p, ex.d_tr->p, ex.d_su->p, ex.d_sv->p,
        part_gu.p, ctr_gu.p, dxp.p, part_dn.p, ctr_dn.p, y.p, D, I, Experts::NX, topk, sk_gu, sk_dn,
        0));
    CK(cudaDeviceSynchronize());
    const auto cur = y.down();
    if (r == 0) {
      out = cur;
    } else {
      for (uint32_t i = 0; i < D; ++i) {
        if (fbits(cur[i]) != fbits(out[i])) out[i] = std::nanf("");  // flags a replay mismatch
      }
    }
  }
  return out;
}

// (d) decode ragged MoE with dead slots -1 / 0x7FFFFFFF (NaN weights, NaN-poisoned scratch).
void check_ragged_dead_slots(std::mt19937& rng) {
  constexpr uint32_t D = 256u, I = 256u;
  const Experts ex = make_experts(rng, D, I);
  std::uniform_real_distribution<float> du(-1.0f, 1.0f);
  std::vector<float> x(D);
  for (float& v : x) v = du(rng);
  const float nan = std::nanf("");
  bool ok = true;
  for (uint32_t sk : {1u, 2u}) {
    const auto ref = run_ragged(ex, x, {0, 1, 2}, {0.3f, 0.2f, 0.5f}, sk, sk, 2);
    const auto dead =
        run_ragged(ex, x, {0, -1, 1, 0x7FFFFFFF, 2}, {0.3f, nan, 0.2f, nan, 0.5f}, sk, sk, 3);
    for (uint32_t i = 0; i < D; ++i) {
      ok = ok && std::isfinite(ref[i]) && std::isfinite(dead[i]) && fbits(ref[i]) == fbits(dead[i]);
    }
  }
  report(ok,
         "(d) ragged MoE: ids -1 / 0x7FFFFFFF skipped, split-K 1/2, no NaN leak, == live-only run");
}

// (d) masked prefill combine: dead rows NaN-poisoned, never read; == unmasked sum over zeroed dead rows.
void check_masked_sum(std::mt19937& rng, uint32_t D, const char* label) {
  constexpr uint32_t T = 5u, topk = TOPK_P;
  std::uniform_real_distribution<float> du(-1.0f, 1.0f);
  std::vector<float> slots(static_cast<size_t>(T) * topk * D), sd(static_cast<size_t>(T) * D), g(T);
  for (float& v : slots) v = du(rng);
  for (float& v : sd) v = du(rng);
  for (float& v : g) v = du(rng);
  std::vector<int32_t> r_idx(static_cast<size_t>(T) * topk);
  for (uint32_t i = 0; i < r_idx.size(); ++i) r_idx[i] = static_cast<int32_t>(i % NE);
  r_idx[0 * topk + 8] = -1;
  r_idx[1 * topk + 8] = 0x7FFFFFFF;
  r_idx[3 * topk + 2] = -1;
  r_idx[4 * topk + 8] = static_cast<int32_t>(NE);  // `>= ne` is dead too
  std::vector<float> poisoned = slots, zeroed = slots;
  for (uint32_t i = 0; i < r_idx.size(); ++i) {
    if (r_idx[i] < 0 || r_idx[i] >= static_cast<int32_t>(NE)) {
      for (uint32_t d = 0; d < D; ++d) {
        poisoned[static_cast<size_t>(i) * D + d] = std::nanf("");
        zeroed[static_cast<size_t>(i) * D + d] = 0.0f;
      }
    }
  }
  Dev<float> d_p(poisoned), d_z(zeroed), d_sd(sd), d_g(g), o_m(static_cast<size_t>(T) * D),
      o_u(static_cast<size_t>(T) * D), o_n(static_cast<size_t>(T) * D);
  Dev<int32_t> d_r(r_idx);
  CK(q4pre::launch_moe_prefill_sum_shared_masked(d_p.p, d_r.p, d_g.p, d_sd.p, o_m.p, T, topk, D, NE,
                                                 0));
  CK(q4pre::launch_moe_prefill_sum_shared(d_z.p, d_g.p, d_sd.p, o_u.p, T, topk, D, 0));
  CK(q4pre::launch_moe_prefill_sum_shared(d_p.p, d_g.p, d_sd.p, o_n.p, T, topk, D, 0));
  CK(cudaDeviceSynchronize());
  const auto m = o_m.down(), u = o_u.down(), n = o_n.down();
  bool ok = true, unmasked_leaks = false;
  for (size_t i = 0; i < m.size(); ++i) {
    ok = ok && std::isfinite(m[i]) && fbits(m[i]) == fbits(u[i]);
    unmasked_leaks = unmasked_leaks || std::isnan(n[i]);
  }
  report(ok && unmasked_leaks, label);
}

// (d) verify multi-row `vx::launch_vx_moe` (dedup + GEMV + reduce) with mixed live/dead slots and NaN scratch.
void check_vx_dead_slots(std::mt19937& rng) {
  constexpr uint32_t M = 3u, D = 256u, I = 256u, sk = 2u;
  const Experts ex = make_experts(rng, D, I);
  std::uniform_real_distribution<float> du(-1.0f, 1.0f);
  std::vector<float> x_m(static_cast<size_t>(M) * D);
  for (float& v : x_m) v = du(rng);
  const float nan = std::nanf("");
  auto run_vx = [&](const std::vector<int32_t>& ids, const std::vector<float>& wts,
                    uint32_t topk_tot, int reps) {
    const uint32_t max_u = M * topk_tot;
    Dev<float> d_x(x_m), d_w(wts), y_m(static_cast<size_t>(M) * D);
    Dev<int32_t> d_ids(ids);
    Dev<uint32_t> u_cnt(1u), u_mask(max_u);
    Dev<int32_t> u_eids(max_u), u_slot(static_cast<size_t>(max_u) * vx::VX_MAX_M);
    Dev<float> u_wt(static_cast<size_t>(max_u) * vx::VX_MAX_M);
    Dev<float> p_gu(vx::vx_moe_part_gu_floats(max_u, I, sk));
    Dev<uint32_t> c_gu(static_cast<size_t>(max_u) * (I / 128u));
    Dev<float> d_x_u(static_cast<size_t>(max_u) * vx::VX_MAX_M * I);
    Dev<float> p_dn(vx::vx_moe_part_dn_floats(max_u, D, sk));
    Dev<uint32_t> c_dn(static_cast<size_t>(max_u) * (D / 128u));
    Dev<float> slot_out(static_cast<size_t>(vx::VX_MAX_M) * topk_tot * D);
    CK(cudaMemset(c_gu.p, 0, c_gu.n * sizeof(uint32_t)));
    CK(cudaMemset(c_dn.p, 0, c_dn.n * sizeof(uint32_t)));
    vx::VxMoeBufs b{};
    b.u_count = u_cnt.p;
    b.u_eids = u_eids.p;
    b.u_mask = u_mask.p;
    b.u_wt = u_wt.p;
    b.u_slot = u_slot.p;
    b.part_gu = p_gu.p;
    b.ctr_gu = c_gu.p;
    b.down_x = d_x_u.p;
    b.part_dn = p_dn.p;
    b.ctr_dn = c_dn.p;
    b.slot_out = slot_out.p;
    b.max_u = max_u;
    std::vector<float> out;
    for (int r = 0; r < reps; ++r) {
      p_gu.poison();
      d_x_u.poison();
      p_dn.poison();
      slot_out.poison();
      y_m.poison();
      CK(vx::launch_vx_moe(d_x.p, d_ids.p, d_w.p, ex.rates->p, ex.g_tr->p, ex.g_su->p, ex.g_sv->p,
                           ex.rates->p, ex.u_tr->p, ex.u_su->p, ex.u_sv->p, ex.rates->p, ex.d_tr->p,
                           ex.d_su->p, ex.d_sv->p, b, y_m.p, M, D, I, Experts::NX, topk_tot, sk, sk,
                           0));
      CK(cudaDeviceSynchronize());
      const auto cur = y_m.down();
      if (r == 0) {
        out = cur;
      } else {
        for (size_t i = 0; i < cur.size(); ++i)
          if (fbits(cur[i]) != fbits(out[i])) out[i] = nan;
      }
    }
    return out;
  };
  const std::vector<int32_t> live_ids{0, 1, 2, 1, 2, 0, 2, 0, 1};
  const std::vector<float> live_wts{0.3f, 0.2f, 0.5f, 0.4f, 0.4f, 0.2f, 0.1f, 0.6f, 0.3f};
  const std::vector<int32_t> dead_ids{0, -1, 1, 0x7FFFFFFF, 2, 1, 2, -1,
                                      0, -1, 2, 0,          1, 3, -1};  // id 3 == NX is dead too
  const std::vector<float> dead_wts{0.3f, nan, 0.2f, nan,  0.5f, 0.4f, 0.4f, nan,
                                    0.2f, nan, 0.1f, 0.6f, 0.3f, nan,  nan};
  const auto ref = run_vx(live_ids, live_wts, 3u, 2);
  const auto got = run_vx(dead_ids, dead_wts, 5u, 3);
  bool ok = true;
  for (size_t i = 0; i < ref.size(); ++i) {
    ok = ok && std::isfinite(ref[i]) && std::isfinite(got[i]) && fbits(ref[i]) == fbits(got[i]);
  }
  report(ok, "(d) vx multi-row dedup+MoE+reduce: mixed live/dead slots + NaN scratch == live-only");
}

// (d) Wave6 prefill route tile planner: dead slots (-1 / 0x7FFFFFFF / NE) dropped, live multiset preserved.
void check_wave6_plan_dead_slots() {
  constexpr uint32_t T = 6u, topk = TOPK_P;
  const float nan = std::nanf("");
  std::vector<int32_t> r_idx(static_cast<size_t>(T) * topk);
  std::vector<float> r_sc(static_cast<size_t>(T) * topk);
  std::vector<std::tuple<int32_t, int32_t, int32_t, uint32_t>> want;
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t k = 0; k < topk; ++k) {
      const size_t pos = static_cast<size_t>(t) * topk + k;
      const bool dead = (k == 8u && (t % 2u == 0u)) || (t == 3u && k == 4u) || (t == 5u && k == 8u);
      if (dead) {
        r_idx[pos] = (t == 0u) ? -1 : ((t == 2u) ? 0x7FFFFFFF : static_cast<int32_t>(NE));
        r_sc[pos] = nan;
      } else {
        const int32_t e = static_cast<int32_t>((t * 17u + k * 5u) % NE);
        const float w = 0.05f + 0.01f * static_cast<float>((t + k) % 9u);
        r_idx[pos] = e;
        r_sc[pos] = w;
        want.emplace_back(e, static_cast<int32_t>(t), static_cast<int32_t>(k), fbits(w));
      }
    }
  }
  const uint32_t tot = T * topk;
  const uint32_t max_tiles = tot + NE;
  const uint32_t cnt_n = ((tot + 255u) / 256u) * 256u;
  Dev<int32_t> d_idx(r_idx), tile_e(max_tiles), perm_tok(tot), perm_slot(tot);
  Dev<float> d_sc(r_sc), perm_wt(tot);
  Dev<uint32_t> d_nt(1u), tile_start(max_tiles), tile_len(max_tiles), plan_cnt(cnt_n);
  tile_e.poison();
  perm_tok.poison();
  perm_slot.poison();
  perm_wt.poison();
  CK(trellis::launch_moe_prefill_route_tile_plan(d_idx.p, d_sc.p, d_nt.p, tile_e.p, tile_start.p,
                                                 tile_len.p, perm_tok.p, perm_slot.p, perm_wt.p,
                                                 plan_cnt.p, T, NE, topk, 0));
  CK(cudaDeviceSynchronize());
  const uint32_t nt = d_nt.down()[0];
  const auto te = tile_e.down(), pt = perm_tok.down(), ps = perm_slot.down();
  const auto ts = tile_start.down(), tl = tile_len.down();
  const auto pw = perm_wt.down();
  std::vector<std::tuple<int32_t, int32_t, int32_t, uint32_t>> got;
  bool ok = nt <= max_tiles;
  for (uint32_t ti = 0; ti < nt && ok; ++ti) {
    ok = ok && te[ti] >= 0 && te[ti] < static_cast<int32_t>(NE) && tl[ti] > 0u &&
         ts[ti] + tl[ti] <= tot;
    for (uint32_t j = 0; j < tl[ti] && ok; ++j) {
      const uint32_t p = ts[ti] + j;
      ok = ok && std::isfinite(pw[p]);
      got.emplace_back(te[ti], pt[p], ps[p], fbits(pw[p]));
    }
  }
  std::sort(want.begin(), want.end());
  std::sort(got.begin(), got.end());
  ok = ok && got == want;
  report(ok, "(d) Wave6 prefill route tile planner: dead slots skipped, live multiset exact");
}

// (e) cheap single-denominator split, C1 cubic Hermite cutoff taper, and exact atomic dispatch counter.
void check_cheap_taper_and_stats() {
  const float gaps[5] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
  constexpr uint32_t M = 5u;
  std::vector<float> lg(static_cast<size_t>(M) * NE, -20.0f), sh(M, 0.0f);
  std::vector<uint16_t> lgb(lg.size(), f32_to_bf16_h(-20.0f)), shb(M, 0u);
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t e = 0u; e < K; ++e) {
      const float v = (e + 1u < K) ? 2.0f : 1.0f;
      lg[static_cast<size_t>(m) * NE + e] = v;
      lgb[static_cast<size_t>(m) * NE + e] = f32_to_bf16_h(v);
    }
    const float v8 = 1.0f - gaps[m];
    lg[static_cast<size_t>(m) * NE + K] = v8;
    lgb[static_cast<size_t>(m) * NE + K] = f32_to_bf16_h(v8);
  }
  const float sigma = 1.0f, tau = 2.0f, taper_lo = 1.0f;
  const uint32_t flags = probit::FLAG_CHEAP | probit::FLAG_TAPER;
  Dev<unsigned long long> d_stats(std::vector<unsigned long long>{0ULL, 0ULL});
  const DecodeOut dec = run_decode_probit(lg, sh, M, sigma, tau, flags, taper_lo, d_stats.p);
  const PrefillOut pre = run_prefill(lgb, shb, M, true, sigma, tau, flags, taper_lo, d_stats.p);
  const auto st = d_stats.down();
  // Rows 0..3 are strictly in-band (4 live 9th slots), row 4 has u == tau == 2.0 (sentinel): 4 live per call.
  bool ok = (st[0] == 8ULL && st[1] == 10ULL);
  for (uint32_t m = 0u; m < M && ok; ++m) {
    const float* row = lg.data() + static_cast<size_t>(m) * NE;
    double z = 0.0;
    for (uint32_t e = 0u; e < NE; ++e) z += std::exp(static_cast<double>(row[e]) - 2.0);
    double pk[TOPK_P], smk = 0.0;
    for (uint32_t k = 0u; k < TOPK_P; ++k) {
      pk[k] = std::exp(static_cast<double>(row[k]) - 2.0) / z;
      if (k < K) smk += pk[k];
    }
    const double u = static_cast<double>(gaps[m]) / sigma;
    double q = 0.5 * (1.0 + std::erf(u / 2.0));
    if (u >= tau) {
      q = 1.0;
    } else if (u > taper_lo) {
      const double t = (u - taper_lo) / (tau - taper_lo);
      const double h = t * t * (3.0 - 2.0 * t);
      q = q + h * (1.0 - q);
    }
    const size_t pb = static_cast<size_t>(m) * (TOPK_P + 1u);
    for (uint32_t k = 0u; k < TOPK_P; ++k) {
      const double ref = (k + 1u < K)    ? (pk[k] / smk)
                         : (k == K - 1u) ? (q * pk[K - 1u] / smk)
                                         : ((1.0 - q) * pk[K - 1u] / smk);
      const int32_t want_id = (u >= tau && k == K) ? probit::SENTINEL_EID : static_cast<int32_t>(k);
      const double tol = std::ldexp(std::fabs(ref), -7) + 1e-6;
      ok = ok && dec.ids[pb + k] == want_id && std::fabs(dec.wts[pb + k] - ref) <= tol;
      ok = ok && pre.ids[m * TOPK_P + k] == dec.ids[pb + k] &&
           fbits(pre.wts[m * TOPK_P + k]) == fbits(dec.wts[pb + k]);
    }
  }
  report(ok,
         "(e) cheap split + C1 Hermite taper + exact atomic dispatch counter (decode == prefill)");
}

}  // namespace

#include "test_probit_gpu_k10.cuh"

int main() {
  std::mt19937 rng(20261216u);
  check_hard_equivalence(
      rng, "(a) sigma=0: decode + prefill == hard top-8, sentinel slot 8, shared slot 9", true);
  check_hard_equivalence(
      rng, "(a) out-of-band u>=2: decode + prefill == hard top-8, sentinel slot 8", false);
  check_fixtures();
  check_in_band(rng);
  check_zero_w9();
  check_graph(rng);
  check_ragged_dead_slots(rng);
  check_vx_dead_slots(rng);
  check_wave6_plan_dead_slots();
  check_masked_sum(rng, 256u, "(d) masked prefill combine vec4 (D=256): dead rows skipped, no NaN");
  check_masked_sum(rng, 130u,
                   "(d) masked prefill combine scalar (D=130): dead rows skipped, no NaN");
  check_cheap_taper_and_stats();
  check_k10_taper_and_stats();
  std::printf(g_fail == 0 ? "ALL PROBIT GPU TESTS PASSED\n" : "%d PROBIT GPU TESTS FAILED\n",
              g_fail);
  return g_fail == 0 ? 0 : 1;
}
