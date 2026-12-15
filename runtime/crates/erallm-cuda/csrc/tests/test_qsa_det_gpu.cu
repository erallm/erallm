// GPU determinism & parity regression test for QSA top-M pool selection (`emit_ordered_keys_ascending`
// and `q4pre::launch_qsa_prefill_select_pools` with `qsa_v2 == false` vs `qsa_v2 == true` and CPU ref).
// Build (sm_89): nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Isrc tests/test_qsa_det_gpu.cu -L<lib dir>
//   -lerallm_cuda -lcublas -o test_qsa_det_gpu
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_v2_kernels.cuh"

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
  std::vector<T> down() const {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

__global__ void k_test_emit_ordered(const uint32_t* __restrict__ keys, uint32_t np, uint32_t pick,
                                    uint32_t thresh, uint32_t eq_quota, int32_t* __restrict__ out) {
  __shared__ uint32_t s_a[8];
  __shared__ uint32_t s_b[8];
  q4qsa2::emit_ordered_keys_ascending(
      keys, np, pick, thresh, eq_quota, s_a, s_b,
      [&](uint32_t slot, uint32_t idx) { out[slot] = static_cast<int32_t>(idx); });
}

void check_emit_case(const char* label, const std::vector<uint32_t>& keys, uint32_t pick) {
  const uint32_t np = static_cast<uint32_t>(keys.size());
  std::vector<uint32_t> order(np);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return keys[a] > keys[b]; });
  const uint32_t thresh = keys[order[pick - 1u]];
  uint32_t n_gt = 0u;
  for (uint32_t k : keys) {
    if (k > thresh) ++n_gt;
  }
  const uint32_t eq_quota = pick - n_gt;
  std::vector<int32_t> expected(order.begin(), order.begin() + pick);
  std::sort(expected.begin(), expected.end());

  Dev<uint32_t> d_keys(keys);
  Dev<int32_t> d_out(pick);
  bool ok = true;
  for (int rep = 0; rep < 16; ++rep) {
    CK(cudaMemset(d_out.p, 0xFF, pick * sizeof(int32_t)));
    k_test_emit_ordered<<<1, 256>>>(d_keys.p, np, pick, thresh, eq_quota, d_out.p);
    CK(cudaDeviceSynchronize());
    auto got = d_out.down();
    if (got != expected) {
      ok = false;
      std::printf("[FAIL] %s rep=%d mismatch\n", label, rep);
      break;
    }
  }
  if (!ok) ++g_fail;
  std::printf("[%s] emit_ordered: %s (np=%u pick=%u eq_quota=%u)\n", ok ? "PASS" : "FAIL", label,
              np, pick, eq_quota);
}

void check_prefill_select(std::mt19937& rng, const char* label, uint32_t T, uint32_t pos0,
                          bool force_ties) {
  constexpr uint32_t idx_nh = 4u, idx_hd = 64u, kpool = 4u, budget = 2048u;
  const uint32_t top_m = budget / kpool;
  const uint32_t max_pools = (pos0 + T) / kpool + 4u;
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> q(static_cast<size_t>(T) * idx_nh * idx_hd);
  std::vector<float> k(static_cast<size_t>(max_pools) * idx_hd);
  for (float& v : q) v = force_ties ? 0.25f : dist(rng);
  for (size_t p = 0; p < max_pools; ++p) {
    for (uint32_t d = 0; d < idx_hd; ++d) {
      if (force_ties) {
        // Group pools into tied bands (including many ties right at threshold)
        const float band = static_cast<float>((p % 5u) == 0u ? 2 : ((p % 3u) == 0u ? 1 : 0));
        k[p * idx_hd + d] = band * 0.25f;
      } else {
        k[p * idx_hd + d] = dist(rng);
      }
    }
  }

  Dev<float> d_q(q), d_k(k);
  Dev<float> d_v2_scores(static_cast<size_t>(T) * max_pools);
  Dev<int32_t> d_sel_v1(static_cast<size_t>(T) * top_m);
  Dev<int32_t> d_sel_v2(static_cast<size_t>(T) * top_m);

  CK(cudaMemset(d_sel_v2.p, 0xFF, d_sel_v2.n * sizeof(int32_t)));
  CK(q4pre::launch_qsa_prefill_select_pools(d_q.p, d_k.p, d_sel_v2.p, T, pos0, idx_nh, idx_hd,
                                            kpool, budget, true, d_v2_scores.p, d_v2_scores.n,
                                            nullptr));
  CK(cudaDeviceSynchronize());
  auto ref_v2 = d_sel_v2.down();

  std::vector<int32_t> first_v1;
  bool ok_det = true, ok_asc = true, ok_v2 = true;
  for (int rep = 0; rep < 16; ++rep) {
    CK(cudaMemset(d_sel_v1.p, 0xFF, d_sel_v1.n * sizeof(int32_t)));
    CK(q4pre::launch_qsa_prefill_select_pools(d_q.p, d_k.p, d_sel_v1.p, T, pos0, idx_nh, idx_hd,
                                              kpool, budget, false, nullptr, 0, nullptr));
    CK(cudaDeviceSynchronize());
    auto got = d_sel_v1.down();
    if (rep == 0) {
      first_v1 = got;
      for (uint32_t t = 0; t < T; ++t) {
        const uint32_t q_len = pos0 + t + 1u;
        if (q_len <= budget) continue;
        const size_t base = static_cast<size_t>(t) * top_m;
        for (uint32_t i = 1; i < top_m; ++i) {
          if (got[base + i] <= got[base + i - 1]) {
            ok_asc = false;
            break;
          }
        }
        for (uint32_t i = 0; i < top_m; ++i) {
          if (got[base + i] != ref_v2[base + i]) {
            ok_v2 = false;
            break;
          }
        }
      }
    } else if (got != first_v1) {
      ok_det = false;
    }
  }
  const bool ok = ok_det && ok_asc && ok_v2;
  if (!ok) ++g_fail;
  std::printf("[%s] prefill_select: %s (T=%u pos0=%u det=%d asc=%d eq_v2=%d)\n",
              ok ? "PASS" : "FAIL", label, T, pos0, int(ok_det), int(ok_asc), int(ok_v2));
}

}  // namespace

int main() {
  std::mt19937 rng(20261215u);
  {
    std::vector<uint32_t> k(560);
    for (uint32_t i = 0; i < k.size(); ++i) k[i] = rng();
    check_emit_case("distinct_560_pick512", k, 512u);
  }
  {
    std::vector<uint32_t> k(600, 42u);
    for (uint32_t i = 0; i < 600; i += 7) k[i] = 100u + (i % 13u);
    check_emit_case("heavy_ties_600_pick512", k, 512u);
  }
  {
    std::vector<uint32_t> k(512, 7u);
    check_emit_case("boundary_np_eq_pick_512", k, 512u);
  }
  check_prefill_select(rng, "threshold_2048_2056_rand", 8u, 2048u, false);
  check_prefill_select(rng, "sparse_2224_2232_rand", 8u, 2224u, false);
  check_prefill_select(rng, "sparse_2224_2232_ties", 8u, 2224u, true);
  std::printf(g_fail == 0 ? "ALL QSA DET GPU TESTS PASSED\n" : "%d QSA DET GPU TESTS FAILED\n",
              g_fail);
  return g_fail == 0 ? 0 : 1;
}
