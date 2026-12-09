// 0-GPU CPU tests for the Wave 2A / Wave 2B explicit opt-in fail-fast decisions (`src/wave2_failfast.h`):
//   A. SM80+ opt-in gate: SM75 device (func query never called), SM75 SASS image, SM75 PTX JIT on SM89 ->
//      222 + one diagnostic; raw query error 222 / 700 propagates uncached and is never logged as unsupported.
//   B. Wave 2A routing: eligible shape + misaligned / null / undersized scratch -> cudaErrorInvalidValue;
//      ineligible (T = 1, DK = 96) or opt-in off -> FP32 without calling the SM80 gate.
//   C. Wave 2B launcher routing: mode 0 -> v1; mode 1 | 2 with bad args, or modes 3 / -1 -> InvalidValue.
//   D. Linked (`ERALLM_TEST_LINK_CABI`): the real v2 launchers reject bad arguments before any CUDA call.
#pragma once

// clang-format off
#include "cuda_engine_arena.h"
#include "wave2_failfast.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// clang-format on

namespace wave2ff_test {

#define W2FF_REQUIRE(cond)                                                                 \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "wave2ff check failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                                        \
    }                                                                                      \
  } while (0)

struct Dev {
  int major_err = 0, major = 8, func_err = 0, ptx = 89, bin = 89;
  int major_calls = 0, func_calls = 0;
};

// Full opt-in flow (`require_sm80_opt_in` over `probe_sm80_mma_impl`) against a fake device.
inline int run_gate(bool opted_in, Dev& d, std::atomic<int> (&cache)[64], int dev, bool& on,
                    bool& log) {
  return wave2ff::require_sm80_opt_in(
      opted_in,
      [&](bool* ok) {
        return wave2ff::probe_sm80_mma_impl(
            dev, cache,
            [&](int, int* m) {
              ++d.major_calls;
              *m = d.major;
              return d.major_err;
            },
            [&](int* p, int* b) {
              ++d.func_calls;
              *p = d.ptx;
              *b = d.bin;
              return d.func_err;
            },
            ok);
      },
      &on, &log);
}

inline bool test_sm80_opt_in_gate() {
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0, std::memory_order_relaxed);
  bool on = true, log = true;
  // Opt-in off: no probe, success, off.
  Dev off;
  W2FF_REQUIRE(run_gate(false, off, cache, 0, on, log) == 0 && !on && !log && off.major_calls == 0);
  // SM75 device: major 7, image query never issued.
  Dev sm75;
  sm75.major = 7;
  W2FF_REQUIRE(run_gate(true, sm75, cache, 1, on, log) == wave2ff::kCudaErrorUnsupportedPtxVersion);
  W2FF_REQUIRE(!on && log && sm75.func_calls == 0 && cache[1].load() == 2);
  // SM75 SASS image on SM89 (ptx 75, bin 75).
  Dev sass;
  sass.ptx = 75;
  sass.bin = 75;
  W2FF_REQUIRE(run_gate(true, sass, cache, 2, on, log) ==
                   wave2ff::kCudaErrorUnsupportedPtxVersion &&
               log && !on);
  // SM75 PTX JIT-compiled onto SM89 (ptx 75, bin 89).
  Dev jit;
  jit.ptx = 75;
  W2FF_REQUIRE(run_gate(true, jit, cache, 3, on, log) == wave2ff::kCudaErrorUnsupportedPtxVersion &&
               log && !on);
  // SM80 PTX paired with an SM75 binary (ptx 80, bin 75): binary-version check rejects independently.
  Dev bin75;
  bin75.ptx = 80;
  bin75.bin = 75;
  W2FF_REQUIRE(run_gate(true, bin75, cache, 7, on, log) ==
                   wave2ff::kCudaErrorUnsupportedPtxVersion &&
               log && !on && cache[7].load() == 2);
  // Raw query error 222 from cudaFuncGetAttributes: same code, but uncached and not logged as unsupported.
  Dev qerr;
  qerr.func_err = 222;
  W2FF_REQUIRE(run_gate(true, qerr, cache, 4, on, log) == 222 && !log && !on &&
               cache[4].load() == 0);
  qerr.func_err = 0;  // retry after the transient error: supported, cached
  W2FF_REQUIRE(run_gate(true, qerr, cache, 4, on, log) == 0 && on && !log && cache[4].load() == 1);
  // Device-attribute query error (700) propagates uncached.
  Dev aerr;
  aerr.major_err = 700;
  W2FF_REQUIRE(run_gate(true, aerr, cache, 5, on, log) == 700 && !log && !on &&
               cache[5].load() == 0);
  // Cached unsupported verdict keeps failing fast with zero queries.
  Dev again;
  W2FF_REQUIRE(run_gate(true, again, cache, 1, on, log) ==
               wave2ff::kCudaErrorUnsupportedPtxVersion);
  W2FF_REQUIRE(log && again.major_calls == 0 && again.func_calls == 0);
  // SM80+ device and image: on.
  Dev sm89;
  W2FF_REQUIRE(run_gate(true, sm89, cache, 6, on, log) == 0 && on && !log);
  return true;
}

struct ScratchMirror {
  double* gcum = nullptr;
  float* uv = nullptr;
  uint16_t* w_h = nullptr;
  uint16_t* sc_h = nullptr;
  float* norms = nullptr;
  uint8_t* flag = nullptr;
  uint8_t* done = nullptr;
  uint32_t cap_t = 0u;
};

inline bool test_gdn_dispatch_route() {
  alignas(16) static float q[64];
  alignas(16) static double g[4];
  alignas(16) static uint16_t w[16];
  alignas(16) static uint8_t fl[16];
  ScratchMirror s{g, q, w, w, q, fl, fl, 128u};
  W2FF_REQUIRE(wave2ff::gdn_chunk_scratch_ok(s, 128u) && !wave2ff::gdn_chunk_scratch_ok(s, 129u));
  // R1-M1: 16B alignment on uv / w_h / sc_h and element alignment on gcum / norms.
  {
    ScratchMirror bad = s;
    bad.w_h = w + 1;
    W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(bad, 64u));
    bad = s;
    bad.sc_h = w + 1;
    W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(bad, 64u));
    bad = s;
    bad.uv = q + 1;
    W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(bad, 64u));
    bad = s;
    bad.gcum = reinterpret_cast<double*>(reinterpret_cast<char*>(g) + 4);
    W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(bad, 64u));
    bad = s;
    bad.norms = reinterpret_cast<float*>(reinterpret_cast<char*>(q) + 2);
    W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(bad, 64u));
  }
  ScratchMirror none{};
  W2FF_REQUIRE(!wave2ff::gdn_chunk_scratch_ok(none, 64u));
  // R1-M2: Q/K/V/Y 16B-aligned AND G/B/state non-null float-aligned.
  const float* f_mis = reinterpret_cast<const float*>(reinterpret_cast<const char*>(q) + 2);
  W2FF_REQUIRE(
      wave2ff::gdn_chunk_args_aligned(q, q + 4, q + 8, q + 1, q + 2, q + 3, q + 12, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q + 1, q, q, q, q, q, q, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, q, q, q, q, q, q, 8u, 6u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, nullptr, q, q, q, q, q, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, q, q, nullptr, q, q, q, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, q, q, q, nullptr, q, q, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, q, q, q, q, nullptr, q, 8u, 8u, 8u));
  W2FF_REQUIRE(!wave2ff::gdn_chunk_args_aligned(q, q, q, q, q, f_mis, q, 8u, 8u, 8u));

  int ready_calls = 0, ready_err = 0;
  bool ready_val = true;
  auto ready = [&](bool* r) {
    ++ready_calls;
    *r = ready_val;
    return ready_err;
  };
  int route = -1;
  bool bad = true;
  // Eligible (T = 64, DK = 128) + opted in, SM80+ ready: misaligned -> InvalidValue, null scratch -> InvalidValue.
  const bool elig = erallm::gdn_chunk_shape_eligible(64u, 16u, 32u, 128u, 128u);
  W2FF_REQUIRE(elig);
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(true, elig, false, true, ready, &route, &bad) ==
                   wave2ff::kCudaErrorInvalidValue &&
               bad && route == wave2ff::GDN_ROUTE_FP32);
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(true, elig, true,
                                           wave2ff::gdn_chunk_scratch_ok(none, 64u), ready, &route,
                                           &bad) == wave2ff::kCudaErrorInvalidValue &&
               bad);
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(true, elig, true, true, ready, &route, &bad) == 0 &&
               !bad && route == wave2ff::GDN_ROUTE_CHUNK && ready_calls == 3);
  // SM75 / compiled-out gate (222) and raw query errors win over argument checks; never FP32.
  ready_err = wave2ff::kCudaErrorUnsupportedPtxVersion;
  ready_val = false;
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(true, elig, false, false, ready, &route, &bad) == 222 &&
               !bad && route == wave2ff::GDN_ROUTE_FP32);
  ready_err = 700;
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(true, elig, true, true, ready, &route, &bad) == 700);
  // Ineligible shapes (T = 1, DK = 96) and opt-in off: clean FP32 even with null scratch, gate untouched.
  const int calls = ready_calls;
  W2FF_REQUIRE(!erallm::gdn_chunk_shape_eligible(1u, 16u, 32u, 128u, 128u));
  W2FF_REQUIRE(!erallm::gdn_chunk_shape_eligible(64u, 16u, 32u, 96u, 128u));
  W2FF_REQUIRE(
      wave2ff::gdn_dispatch_route(true, erallm::gdn_chunk_shape_eligible(1u, 16u, 32u, 128u, 128u),
                                  false, false, ready, &route, &bad) == 0 &&
      route == wave2ff::GDN_ROUTE_FP32 && !bad);
  W2FF_REQUIRE(wave2ff::gdn_dispatch_route(false, elig, false, false, ready, &route, &bad) == 0 &&
               route == wave2ff::GDN_ROUTE_FP32 && ready_calls == calls);
  return true;
}

inline bool test_pv2_launch_route() {
  alignas(16) static uint16_t h[32];
  alignas(16) static uint32_t tr[32];
  alignas(16) static float f[32];
  int route = -1;
  W2FF_REQUIRE(wave2ff::pv2_launch_route(0, false, &route) == 0 && route == wave2ff::PV2_ROUTE_V1);
  W2FF_REQUIRE(wave2ff::pv2_launch_route(1, true, &route) == 0 && route == wave2ff::PV2_ROUTE_V2);
  W2FF_REQUIRE(wave2ff::pv2_launch_route(2, false, &route) == 1 && route == wave2ff::PV2_ROUTE_V1);
  W2FF_REQUIRE(wave2ff::pv2_launch_route(3, true, &route) == 1 &&
               wave2ff::pv2_launch_route(-1, true, &route) == 1);
  W2FF_REQUIRE(wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 64u, 128u, 256u));
  W2FF_REQUIRE(
      !wave2ff::pv2_dense_args_ok(h + 1, f, tr, h, f, 64u, 128u, 256u));  // misaligned x_prep
  W2FF_REQUIRE(!wave2ff::pv2_dense_args_ok(h, f, nullptr, h, f, 64u, 128u, 256u));  // null trellis
  W2FF_REQUIRE(
      !wave2ff::pv2_dense_args_ok(h, nullptr, tr, h, f, 64u, 128u, 256u));     // null row scales
  W2FF_REQUIRE(!wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 0u, 128u, 256u));   // T = 0
  W2FF_REQUIRE(!wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 64u, 192u, 256u));  // K % 128
  W2FF_REQUIRE(wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 65535u * 64u, 128u, 128u));
  W2FF_REQUIRE(!wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 65535u * 64u + 1u, 128u, 128u));
  W2FF_REQUIRE(
      !wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 0xFFFFFFFFu, 128u, 128u));  // R1-M3: no T+63 wrap
  W2FF_REQUIRE(!wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 64u, 0xFFFFFF80u,
                                           128u));  // R1-M4: loop wrap guard
  W2FF_REQUIRE(wave2ff::pv2_moe_args_ok(h, h + 8, h + 16, 4u, 256u, 128u, 8u));
  W2FF_REQUIRE(!wave2ff::pv2_moe_args_ok(h, h + 8, h + 17, 4u, 256u, 128u, 8u));  // misaligned a_dn
  W2FF_REQUIRE(!wave2ff::pv2_moe_args_ok(h, h, h, 0u, 256u, 128u, 8u));           // 0 tiles
  W2FF_REQUIRE(!wave2ff::pv2_moe_args_ok(h, h, h, 4u, 200u, 128u, 8u));           // D % 128
  W2FF_REQUIRE(
      !wave2ff::pv2_moe_args_ok(h, h, h, 4u, 0xFFFFFF80u, 128u, 8u));  // R1-M4: D loop wrap
  W2FF_REQUIRE(
      !wave2ff::pv2_moe_args_ok(h, h, h, 4u, 128u, 0xFFFFFF80u, 8u));  // R1-M4: I loop wrap
  W2FF_REQUIRE(wave2ff::pv2_moe_args_ok(h, h, h, 4u, 0xFFFFFF00u, 0xFFFFFF00u,
                                        8u));  // R2-m1: exact max accepted
  W2FF_REQUIRE(wave2ff::pv2_dense_args_ok(h, f, tr, h, f, 64u, 0xFFFFFF00u, 0xFFFFFF00u));
  W2FF_REQUIRE(wave2ff::all_elem_ok(f, h, tr) &&
               !wave2ff::all_elem_ok(f, static_cast<const uint16_t*>(nullptr)));
  W2FF_REQUIRE(
      !wave2ff::all_elem_ok(reinterpret_cast<const float*>(reinterpret_cast<const char*>(f) + 2)));
  return true;
}

inline bool run_all_wave2_failfast_tests() {
  if (!test_sm80_opt_in_gate() || !test_gdn_dispatch_route() || !test_pv2_launch_route())
    return false;
#if defined(ERALLM_TEST_LINK_CABI)
  // R3-M8: the probes take the engine's parsed opt-ins explicitly (no env read, no static cache). Not opted in:
  // 0 CUDA calls and rc 0. Opted in under CUDA_VISIBLE_DEVICES="": a raw query error (never 0); pv2 / fused never
  // 222 (the device query fails first). An out-of-range pv2 mode is cudaErrorInvalidValue before any CUDA call.
  int rc[3] = {-1, -1, -1};
  int missed = trellis::wave2_failfast_selftest_0gpu(0, false, false, rc);
  W2FF_REQUIRE(missed == 0 && rc[0] == 0 && rc[1] == 0 && rc[2] == 0);
  const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
  if (vis != nullptr && vis[0] == '\0') {
    missed = trellis::wave2_failfast_selftest_0gpu(1, true, true, rc);
    W2FF_REQUIRE(missed == 0 && rc[0] != 0 && rc[1] != 0 && rc[2] != 0);
    W2FF_REQUIRE(rc[0] != wave2ff::kCudaErrorUnsupportedPtxVersion &&
                 rc[1] != wave2ff::kCudaErrorUnsupportedPtxVersion);
  }
  missed = trellis::wave2_failfast_selftest_0gpu(3, false, false, rc);
  W2FF_REQUIRE(missed == 0 && rc[0] == 1 /* cudaErrorInvalidValue */ && rc[1] == 0 && rc[2] == 0);
  std::printf(
      "      W2FF linked: 16 bad v2 launches -> cudaErrorInvalidValue (0 missed); opt-in probe rc "
      "pv2=%d "
      "fused=%d gdn=%d\n",
      rc[0], rc[1], rc[2]);
#endif
  std::printf(
      "      W2FF: SM75 dev/SASS/PTX-JIT -> 222, raw 222/700 uncached+silent, GDN eligible "
      "misaligned/null "
      "scratch -> 1, T=1 -> FP32, pv2 bad args/mode -> 1\n");
  return true;
}

#undef W2FF_REQUIRE

}  // namespace wave2ff_test
