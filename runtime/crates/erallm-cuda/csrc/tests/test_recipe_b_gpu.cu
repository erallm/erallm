// Recipe B GPU parity checks for the non-STQ dense paths (`dense_any_gemv.cu`, `cuda_engine_dense.cu` recipe):
// (1) raw BF16 [N, K] GEMV (`launch_bf16w_gemv_m`) vs a CPU FP64 reference, M in {1, 3, 8, 11}, strided x / y, and
//     each row of an M-row launch bit-identical to the M == 1 launch (verify rows == decode);
// (2) affine-8b/g64 GEMV (`launch_a8w_gemv_m`) vs the CPU FP64 dot of `fmaf(q, scale, bias)`, same row identity;
// (3) the T > 1 prefill recipe of `dense_prefill_gemm`: hi / lo BF16 split of x and two cuBLAS BF16 GEMMs (pedantic
//     math, FP32 accumulate), raw BF16 and affine-8 (`q4dec::launch_dequant_affine8_bf16`) weights, vs FP64;
// (4) the dense shared expert (`run_dense_shared_expert_m` recipe): gate / up GEMV, SwiGLU, down GEMV,
//     y += w[topk] * out, vs FP64.
// Build (sm_89): nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Isrc tests/test_recipe_b_gpu.cu -L<lib dir>
//   -lerallm_cuda -lcublas -o test_recipe_b_gpu
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dense_any_gemv.cuh"
#include "erallm_internal.h"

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
#define CB(x)                                                                 \
  do {                                                                        \
    cublasStatus_t s_ = (x);                                                  \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                        \
      std::printf("cuBLAS error %d at %s:%d\n", int(s_), __FILE__, __LINE__); \
      std::exit(2);                                                           \
    }                                                                         \
  } while (0)

uint16_t f2bf(float f) {  // RNE
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float bf2f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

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
  std::vector<T> down() const {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// max |got - ref| / max(max |ref|, 1e-30): the relative-to-scale error. Any NaN / Inf in a GPU or reference element
// returns +inf at once (so `report` fails): `std::fmax` would otherwise drop a NaN against a finite running max.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, size_t ld_got,
               size_t ld_ref, size_t rows, size_t cols) {
  double mx = 0.0, scale = 0.0;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < cols; ++c) {
      const float g = got[r * ld_got + c];
      const double rf = ref[r * ld_ref + c];
      if (!std::isfinite(g) || !std::isfinite(rf)) {
        std::printf("      non-finite element at row %zu col %zu: gpu=%g ref=%g\n", r, c,
                    static_cast<double>(g), rf);
        return INFINITY;
      }
      scale = std::fmax(scale, std::fabs(ref[r * ld_ref + c]));
      mx = std::fmax(mx, std::fabs(static_cast<double>(got[r * ld_got + c]) - ref[r * ld_ref + c]));
    }
  }
  return mx / std::fmax(scale, 1e-30);
}

void report(const char* what, double err, double tol, bool bit_rows = true) {
  const bool ok = err < tol && bit_rows;
  if (!ok) ++g_fail;
  std::printf("[%s] %-58s rel_err=%.3e (tol %.0e)%s\n", ok ? "PASS" : "FAIL", what, err, tol,
              bit_rows ? "" : " ROWS NOT BIT-IDENTICAL TO M=1");
}

struct A8 {
  std::vector<uint32_t> w;
  std::vector<uint16_t> sc, bi;
  std::vector<float> deq;  // [N, K], fmaf(q, sc, bi)
};
A8 make_a8(std::mt19937& rng, uint32_t N, uint32_t K) {
  A8 a;
  std::uniform_int_distribution<uint32_t> qd(0u, 255u);
  std::normal_distribution<float> nd(0.f, 1.f);
  a.w.resize(static_cast<size_t>(N) * K / 4u);
  a.sc.resize(static_cast<size_t>(N) * K / 64u);
  a.bi.resize(a.sc.size());
  for (auto& v : a.w) v = qd(rng) | (qd(rng) << 8) | (qd(rng) << 16) | (qd(rng) << 24);
  for (size_t i = 0; i < a.sc.size(); ++i) {
    a.sc[i] = f2bf(0.002f * (1.f + std::fabs(nd(rng))));
    a.bi[i] = f2bf(-0.25f + 0.05f * nd(rng));
  }
  a.deq.resize(static_cast<size_t>(N) * K);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      const size_t idx = static_cast<size_t>(n) * K + k;
      const uint32_t q = (a.w[idx / 4u] >> (8u * (idx % 4u))) & 0xFFu;
      const size_t g = static_cast<size_t>(n) * (K / 64u) + k / 64u;
      a.deq[idx] = std::fmaf(static_cast<float>(q), bf2f(a.sc[g]), bf2f(a.bi[g]));
    }
  }
  return a;
}

std::vector<double> ref_gemv(const std::vector<float>& x, uint32_t ldx, const std::vector<float>& w,
                             uint32_t M, uint32_t K, uint32_t N) {
  std::vector<double> y(static_cast<size_t>(M) * N);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double s = 0.0;
      for (uint32_t k = 0; k < K; ++k)
        s += static_cast<double>(x[static_cast<size_t>(m) * ldx + k]) *
             w[static_cast<size_t>(n) * K + k];
      y[static_cast<size_t>(m) * N + n] = s;
    }
  }
  return y;
}

// (1) + (2): one GEMV case; `a8 == nullptr` runs raw BF16.
void gemv_case(std::mt19937& rng, uint32_t K, uint32_t N, bool affine) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> wb;
  std::vector<float> wf;
  A8 a8;
  if (affine) {
    a8 = make_a8(rng, N, K);
    wf = a8.deq;
  } else {
    wb.resize(static_cast<size_t>(N) * K);
    wf.resize(wb.size());
    for (size_t i = 0; i < wb.size(); ++i) {
      wb[i] = f2bf(0.05f * nd(rng));
      wf[i] = bf2f(wb[i]);
    }
  }
  Dev<uint16_t> dwb(affine ? std::vector<uint16_t>(8) : wb);
  Dev<uint32_t> dw8(affine ? a8.w : std::vector<uint32_t>(4));
  Dev<uint16_t> dsc(affine ? a8.sc : std::vector<uint16_t>(4));
  Dev<uint16_t> dbi(affine ? a8.bi : std::vector<uint16_t>(4));
  for (uint32_t M : {1u, 3u, 8u, 11u}) {
    const uint32_t ldx = K + 4u, ldy = N + 3u;  // strided rows (ldx % 4 == 0)
    std::vector<float> x(static_cast<size_t>(M) * ldx, 0.f);
    for (auto& v : x) v = nd(rng);
    Dev<float> dx(x);
    Dev<float> dy(static_cast<size_t>(M) * ldy);
    CK(cudaMemset(dy.p, 0, dy.n * sizeof(float)));
    auto launch = [&](const float* xp, float* yp, uint32_t m) {
      return affine
                 ? dnany::launch_a8w_gemv_m(xp, ldx, dw8.p, dsc.p, dbi.p, yp, ldy, m, K, N, nullptr)
                 : dnany::launch_bf16w_gemv_m(xp, ldx, dwb.p, yp, ldy, m, K, N, nullptr);
    };
    CK(launch(dx.p, dy.p, M));
    CK(cudaDeviceSynchronize());
    const std::vector<float> y = dy.down();
    // Row identity: each row alone (M == 1) equals the M-row launch bit for bit.
    bool bit_rows = true;
    Dev<float> dy1(N);
    for (uint32_t m = 0; m < M; ++m) {
      CK(launch(dx.p + static_cast<size_t>(m) * ldx, dy1.p, 1u));
      CK(cudaDeviceSynchronize());
      const std::vector<float> y1 = dy1.down();
      bit_rows = bit_rows && std::memcmp(y1.data(), y.data() + static_cast<size_t>(m) * ldy,
                                         N * sizeof(float)) == 0;
    }
    const std::vector<double> ref = ref_gemv(x, ldx, wf, M, K, N);
    char what[128];
    std::snprintf(what, sizeof(what), "%s GEMV K=%u N=%u M=%u", affine ? "affine8/g64" : "raw-bf16",
                  K, N, M);
    report(what, rel_err(y, ref, ldy, N, M, N), 1e-5, bit_rows);
  }
}

// (3) the `dense_prefill_gemm` T > 1 recipe.
void prefill_case(std::mt19937& rng, cublasHandle_t h, uint32_t T, uint32_t K, uint32_t N,
                  bool affine) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> wb(static_cast<size_t>(N) * K);
  std::vector<float> wf(wb.size());
  A8 a8;
  if (affine) {
    a8 = make_a8(rng, N, K);
    for (size_t i = 0; i < wb.size(); ++i) {  // the dequant kernel output is BF16
      wb[i] = f2bf(a8.deq[i]);
      wf[i] = bf2f(wb[i]);
    }
  } else {
    for (size_t i = 0; i < wb.size(); ++i) {
      wb[i] = f2bf(0.05f * nd(rng));
      wf[i] = bf2f(wb[i]);
    }
  }
  std::vector<float> x(static_cast<size_t>(T) * K);
  for (auto& v : x) v = nd(rng);
  Dev<float> dx(x);
  Dev<float> dy(static_cast<size_t>(T) * N);
  Dev<uint16_t> dw(wb.size());
  if (affine) {
    Dev<uint32_t> dw8(a8.w);
    Dev<uint16_t> dsc(a8.sc), dbi(a8.bi);
    CK(q4dec::launch_dequant_affine8_bf16(dw8.p, dsc.p, dbi.p, dw.p, N, K, nullptr));
    CK(cudaDeviceSynchronize());
    const std::vector<uint16_t> got = dw.down();
    size_t bad = 0;
    for (size_t i = 0; i < wb.size(); ++i) bad += got[i] != wb[i];
    if (bad != 0u) {
      ++g_fail;
      std::printf("[FAIL] affine8 dequant: %zu / %zu BF16 mismatches vs CPU fmaf\n", bad,
                  wb.size());
    }
  } else {
    dw.up(wb);
  }
  const size_t n_x = static_cast<size_t>(T) * K;
  Dev<uint16_t> hilo(2 * n_x);
  CK(dnany::launch_split_bf16_hilo(dx.p, hilo.p, hilo.p + n_x, n_x, nullptr));
  const float alpha = 1.f, beta0 = 0.f, beta1 = 1.f;
  for (int plane = 0; plane < 2; ++plane) {
    CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, int(N), int(T), int(K), &alpha, dw.p, CUDA_R_16BF,
                    int(K), hilo.p + (plane == 0 ? 0 : n_x), CUDA_R_16BF, int(K),
                    plane == 0 ? &beta0 : &beta1, dy.p, CUDA_R_32F, int(N), CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT));
  }
  CK(cudaDeviceSynchronize());
  const std::vector<double> ref = ref_gemv(x, K, wf, T, K, N);
  char what[128];
  std::snprintf(what, sizeof(what), "prefill hi/lo GEMM %s T=%u K=%u N=%u",
                affine ? "affine8" : "raw-bf16", T, K, N);
  report(what, rel_err(dy.down(), ref, N, N, T, N), 1e-4);
}

// (4) dense shared expert: y[m] += w[m * stride + off] * down(swiglu(gate x, up x)).
void shared_case(std::mt19937& rng, uint32_t M, uint32_t D, uint32_t I) {
  std::normal_distribution<float> nd(0.f, 1.f);
  auto mk = [&](uint32_t n, uint32_t k, std::vector<uint16_t>& b, std::vector<float>& f, float s) {
    b.resize(static_cast<size_t>(n) * k);
    f.resize(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
      b[i] = f2bf(s * nd(rng));
      f[i] = bf2f(b[i]);
    }
  };
  std::vector<uint16_t> gb, ub, db;
  std::vector<float> gf, uf, df;
  mk(I, D, gb, gf, 0.05f);
  mk(I, D, ub, uf, 0.05f);
  mk(D, I, db, df, 0.05f);
  const uint32_t topk = 8u, stride = topk + 1u;
  std::vector<float> x(static_cast<size_t>(M) * D), y0(static_cast<size_t>(M) * D),
      wts(static_cast<size_t>(M) * stride);
  for (auto& v : x) v = nd(rng);
  for (auto& v : y0) v = nd(rng);
  for (auto& v : wts) v = 1.f / (1.f + std::exp(-nd(rng)));
  Dev<uint16_t> dg(gb), du(ub), dd(db);
  Dev<float> dx(x), dy(y0), dw(wts), tg(static_cast<size_t>(M) * I), tu(static_cast<size_t>(M) * I),
      to(static_cast<size_t>(M) * D);
  CK(dnany::launch_bf16w_gemv_m(dx.p, D, dg.p, tg.p, I, M, D, I, nullptr));
  CK(dnany::launch_bf16w_gemv_m(dx.p, D, du.p, tu.p, I, M, D, I, nullptr));
  CK(dnany::launch_swiglu_inplace_f32(tg.p, tu.p, static_cast<size_t>(M) * I, nullptr));
  CK(dnany::launch_bf16w_gemv_m(tg.p, I, dd.p, to.p, D, M, I, D, nullptr));
  CK(dnany::launch_add_scaled_rows(dy.p, D, to.p, dw.p, stride, topk, M, D, nullptr));
  CK(cudaDeviceSynchronize());
  const std::vector<double> g = ref_gemv(x, D, gf, M, D, I), u = ref_gemv(x, D, uf, M, D, I);
  std::vector<float> act(static_cast<size_t>(M) * I);
  std::vector<double> ref(static_cast<size_t>(M) * D);
  for (size_t i = 0; i < act.size(); ++i)
    act[i] = static_cast<float>(g[i] / (1.0 + std::exp(-g[i])) * u[i]);
  const std::vector<double> o = ref_gemv(act, I, df, M, I, D);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(m) * D + d;
      ref[i] = y0[i] + static_cast<double>(wts[static_cast<size_t>(m) * stride + topk]) * o[i];
    }
  }
  char what[128];
  std::snprintf(what, sizeof(what), "dense shared expert M=%u D=%u I=%u", M, D, I);
  report(what, rel_err(dy.down(), ref, D, D, M, D), 1e-4);
}

}  // namespace

// The harness itself: a NaN / Inf in either side must fail `rel_err` (never be masked by `fmax`), and the in-place
// SwiGLU wrapper must reject `u` overlapping `gate`.
void harness_self_check() {
  const std::vector<float> fin = {1.0f, 2.0f}, nan_g = {1.0f, NAN}, inf_g = {INFINITY, 2.0f};
  const std::vector<double> ref = {1.0, 2.0}, nan_r = {NAN, 2.0};
  const bool ok =
      rel_err(fin, ref, 2, 2, 1, 2) == 0.0 && std::isinf(rel_err(nan_g, ref, 2, 2, 1, 2)) &&
      std::isinf(rel_err(inf_g, ref, 2, 2, 1, 2)) && std::isinf(rel_err(fin, nan_r, 2, 2, 1, 2));
  Dev<float> buf(std::vector<float>(96, 1.0f));
  const bool alias_rejected =
      dnany::launch_swiglu_inplace_f32(buf.p, buf.p, 64, nullptr) == cudaErrorInvalidValue &&
      dnany::launch_swiglu_inplace_f32(buf.p, buf.p + 32, 64, nullptr) == cudaErrorInvalidValue &&
      dnany::launch_swiglu_inplace_f32(buf.p, buf.p + 32, 32, nullptr) == cudaSuccess;
  CK(cudaDeviceSynchronize());
  if (!ok || !alias_rejected) ++g_fail;
  std::printf("[%s] harness: NaN/Inf fail rel_err, aliased SwiGLU rejected\n",
              ok && alias_rejected ? "PASS" : "FAIL");
}

int main() {
  std::mt19937 rng(20261214u);
  harness_self_check();
  gemv_case(rng, 2048u, 4096u, false);  // in_proj_qkv-like
  gemv_case(rng, 4096u, 2048u, false);  // o_proj-like
  gemv_case(rng, 512u, 2048u, false);   // shared down
  gemv_case(rng, 264u, 37u, false);     // ragged K / N
  gemv_case(rng, 2048u, 4099u, true);   // lm_head-like (ragged N)
  gemv_case(rng, 512u, 1000u, true);
  cublasHandle_t h;
  CB(cublasCreate(&h));
  CB(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
  prefill_case(rng, h, 7u, 2048u, 1024u, false);
  prefill_case(rng, h, 64u, 4096u, 2048u, false);
  prefill_case(rng, h, 5u, 2048u, 1031u, true);
  cublasDestroy(h);
  shared_case(rng, 1u, 2048u, 512u);
  shared_case(rng, 6u, 2048u, 512u);
  std::printf(g_fail == 0 ? "ALL RECIPE B GPU TESTS PASSED\n" : "%d RECIPE B GPU TESTS FAILED\n",
              g_fail);
  return g_fail == 0 ? 0 : 1;
}
