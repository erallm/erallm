// Wave 4 QSA v2 contract edge cases: SM80 BF16 MMA capability probe (fake queries: cached verdicts,
// uncached query errors), V2-authoritative / V2=0 prefill routing, dense / sparse v2 plans, 64-bit
// split bounds, -inf / +inf / NaN online softmax across the union prefill, scalar prefill, GQA decode
// (split-S + reduce_v2) and GQA verify mirrors, two-plane P parity, and the finite-range union BF16 MMA
// Q@K^T and end-to-end parity vs the scalar FP32 kernel (tiny normal-range Q, skewed weights, masked
// rows). All parity checks here are host-FP32 CPU-model-only: they pin the accumulation order, not the
// hardware MMA's denormal handling (sm_80 / sm_89 mma.sync flushes BF16 subnormal operands to zero).
#pragma once

#include "test_prefill_fusion_ref.h"
#include "test_qsa_v2_ref.h"
#include "test_wave6b_ref.h"
#include "test_wave6c_ref.h"
#include "test_wave6d_ref.h"

namespace qsa_v2_test {

// probe_qsa_bf16_mma core with fake CUDA queries: completed verdicts cached per device, query errors
// (including a raw 222 == cudaErrorUnsupportedPtxVersion) propagated uncached with a non-null reason,
// `major < 8` decided without calling the function-attributes query.
inline bool test_mma_capability_probe() {
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  int major_calls = 0, vers_calls = 0, major = 8, ptx = 89, bin = 89, e_major = 0, e_vers = 0;
  auto get_major = [&](int, int* m) {
    ++major_calls;
    *m = major;
    return e_major;
  };
  auto get_vers = [&](int, int* p, int* b) {
    ++vers_calls;
    *p = ptx;
    *b = bin;
    return e_vers;
  };
  bool sup = true;
  const char* why = nullptr;
  auto probe = [&](int dev) {
    return probe_qsa_bf16_mma_impl(dev, cache, get_major, get_vers, &sup, &why);
  };
  // sm_75 device: completed "unsupported" before any function-attributes query; cached.
  major = 7;
  V2_CHECK(probe(0) == 0 && !sup && why != nullptr && std::strstr(why, "sm_80") != nullptr &&
           vers_calls == 0);
  V2_CHECK(probe(0) == 0 && !sup && why != nullptr && major_calls == 1 && vers_calls == 0);
  // A query failing with the raw value 222 is a query error: propagated, uncached, never "unsupported".
  major = 8;
  e_vers = kCudaErrorUnsupportedPtxVersion;
  V2_CHECK(probe(1) == kCudaErrorUnsupportedPtxVersion && !sup && why != nullptr &&
           vers_calls == 1);
  V2_CHECK(cache[1].load() == kQsaMmaUnknown);
  const char* log_why = "x";
  V2_CHECK(qsa_mma_require_verdict(kCudaErrorUnsupportedPtxVersion, sup, why, &log_why) == 222 &&
           log_why == nullptr);
  QsaPrefillKernel k = QsaPrefillKernel::kDenseMma;
  V2_CHECK(qsa_legacy_mma_resolve(kCudaErrorUnsupportedPtxVersion, false, &k) == 222 &&
           k == QsaPrefillKernel::kDenseMma);
  e_vers = 0;
  e_major = 2;  // cudaErrorMemoryAllocation from the device-attribute query: uncached
  V2_CHECK(probe(2) == 2 && cache[2].load() == kQsaMmaUnknown);
  e_major = 0;
  V2_CHECK(probe(1) == 0 && sup && why == nullptr && cache[1].load() == kQsaMmaSupported);
  // sm_75 SASS or sm_75 PTX JIT on an Ampere+ device: kernel-image verdict (cached).
  bin = 75;
  V2_CHECK(probe(3) == 0 && !sup && std::strstr(why, "SASS") != nullptr &&
           cache[3].load() == kQsaMmaNoImage);
  bin = 89;
  ptx = 75;
  V2_CHECK(probe(4) == 0 && !sup && std::strstr(why, "PTX") != nullptr);
  V2_CHECK(probe(-1) == 0 && !sup && why != nullptr);  // uncacheable device id still completes
  // require: completed "unsupported" -> 222 with a non-null log reason; supported / errors never log.
  V2_CHECK(qsa_mma_require_verdict(0, false, nullptr, &log_why) == 222 && log_why != nullptr);
  V2_CHECK(qsa_mma_require_verdict(0, true, nullptr, &log_why) == 0 && log_why == nullptr);
  V2_CHECK(qsa_legacy_mma_resolve(0, false, &k) == 0 && k == QsaPrefillKernel::kScalarHd256);
  return true;
}

// launch_qsa_prefill_sdpa_bf16 routing: V2 authoritative (MMA=0 / hd / alignment / nq rejected, sparse
// suffix always to the v2 launcher, all-dense requires SM80+), V2=0 keeps the baseline dense MMA path.
inline bool test_prefill_route() {
  V2_CHECK(qsa_mma_env_disabled("0") && qsa_mma_env_disabled("false"));
  V2_CHECK(!qsa_mma_env_disabled(nullptr) && !qsa_mma_env_disabled("1") &&
           !qsa_mma_env_disabled(""));
  using K = QsaPrefillKernel;
  auto r = [](bool v2, bool off, uint32_t hd, bool qkv, bool go, bool sel, uint32_t T,
              uint32_t pos0) {
    return qsa_prefill_route(v2, off, hd, qkv, go, sel, T, pos0, 256u, 32u);
  };
  QsaPrefillRoute x = r(true, true, 256u, true, true, true, 64u, 512u);  // V2=1 + MMA=0
  V2_CHECK(x.kernel == K::kReject && x.reject != nullptr &&
           std::strstr(x.reject, "ERALLM_CUDA_QSA_MMA") != nullptr);
  V2_CHECK(r(true, true, 256u, true, true, true, 8u, 0u).kernel == K::kReject);  // even all-dense
  V2_CHECK(r(true, false, 128u, true, true, true, 64u, 512u).kernel == K::kReject);
  V2_CHECK(r(true, false, 256u, false, true, true, 64u, 512u).kernel == K::kReject);
  V2_CHECK(r(true, false, 256u, true, false, true, 64u, 512u).kernel ==
           K::kV2Launcher);  // union uses scalar gate/out
  V2_CHECK(qsa_prefill_route(true, false, 256u, true, true, true, 64u, 512u, 256u, 65536u).kernel ==
           K::kReject);
  x = r(true, false, 256u, true, true, true, 64u, 512u);
  V2_CHECK(x.kernel == K::kV2Launcher && !x.require_mma && !x.probe_mma);
  V2_CHECK(r(true, false, 256u, true, true, false, 64u, 512u).kernel ==
           K::kV2Launcher);  // null sel: launcher rejects
  x = r(true, false, 256u, true, true, true, 16u, 0u);
  V2_CHECK(x.kernel == K::kDenseMma && x.require_mma && !x.probe_mma);
  x = r(true, false, 256u, true, false, false, 16u,
        0u);  // dense MMA uses scalar gate/out, null sel valid
  V2_CHECK(x.kernel == K::kDenseMma && x.require_mma && !x.probe_mma);
  x = r(true, false, 256u, true, true, true, 15u, 0u);
  V2_CHECK(x.kernel == K::kScalarHd256 && x.require_mma);  // SM75 + V2=1 fails fast even here
  x = r(true, false, 256u, true, false, false, 15u,
        0u);  // non-16B gate/out avoids vectorized scalar float4
  V2_CHECK(x.kernel == K::kGeneric && x.require_mma);
  V2_CHECK(r(true, false, 256u, true, true, true, 1u, 0xFFFFFFFFu).kernel ==
           K::kReject);  // end > INT32_MAX
  // V2=0 baseline: dense prefix T >= 16 probes for dense MMA; sparse / MMA=0 / short stay scalar.
  x = r(false, false, 256u, true, true, true, 16u, 0u);
  V2_CHECK(x.kernel == K::kDenseMma && x.probe_mma && !x.require_mma);
  V2_CHECK(r(false, false, 256u, true, true, false, 600u, 512u).kernel ==
           K::kDenseMma);  // no sel: dense
  V2_CHECK(r(false, true, 256u, true, true, true, 16u, 0u).kernel == K::kScalarHd256);
  V2_CHECK(r(false, false, 256u, true, true, true, 64u, 512u).kernel == K::kScalarHd256);
  V2_CHECK(r(false, false, 256u, true, true, true, 15u, 0u).kernel == K::kScalarHd256);
  V2_CHECK(r(false, false, 128u, true, true, true, 64u, 0u).kernel == K::kGeneric);
  V2_CHECK(r(false, false, 256u, true, false, true, 64u, 0u).kernel == K::kGeneric);
  return true;
}

// launch_qsa_prefill_sdpa_bf16_v2 argument contract: misaligned Q / K / V (base + 1 element = 2 bytes)
// or null gate / output / selection is cudaErrorInvalidValue before any CUDA call.
inline bool test_v2_prefill_args() {
  alignas(16) static uint16_t buf[64];
  alignas(16) static float fbuf[8];
  static int32_t sel[4];
  auto ok = [&](const void* q, const void* k, const void* v, const void* g, const void* sl,
                const void* o) {
    return qsa_v2_prefill_args_ok(q, k, v, g, sl, o, 16u, 8u, 1u, 4u, 16u);
  };
  V2_CHECK(ok(buf, buf + 8, buf + 16, fbuf, sel, fbuf));
  V2_CHECK(
      ok(buf, buf + 8, buf + 16, fbuf + 1, sel, fbuf + 1));  // naturally aligned gate/out accepted
  V2_CHECK(!ok(buf + 1, buf + 8, buf + 16, fbuf, sel, fbuf));
  V2_CHECK(!ok(buf, buf + 9, buf + 16, fbuf, sel, fbuf) &&
           !ok(buf, buf + 8, buf + 17, fbuf, sel, fbuf));
  V2_CHECK(!ok(buf, buf + 8, buf + 16, nullptr, sel, fbuf) &&
           !ok(buf, buf + 8, buf + 16, fbuf, sel, nullptr));
  V2_CHECK(!ok(buf, buf + 8, buf + 16, fbuf, nullptr, fbuf) &&
           !ok(nullptr, buf + 8, buf + 16, fbuf, sel, fbuf));
  V2_CHECK(!qsa_v2_prefill_args_ok(buf, buf + 8, buf + 16, fbuf, sel, fbuf, 16u, 8u, 1u, 4u, 3u));
  return true;
}

inline bool test_mma_capability_fail_fast() {
  if (!test_mma_capability_probe() || !test_prefill_route() || !test_v2_prefill_args())
    return false;
  // Routing once MMA is required (no all-scalar plan exists): pos0 = 0, budget = 16, T = 17.
  const QsaV2PrefillPlan mixed = qsa_v2_prefill_plan(17u, 0u, 16u);
  V2_CHECK(mixed.t_sp == 16u && mixed.prefix_dense_mma && mixed.suffix_union_mma);
  const QsaV2PrefillPlan short_prefix =
      qsa_v2_prefill_plan(17u, 5u, 16u);  // 11 rows < one MMA tile
  V2_CHECK(short_prefix.t_sp == 11u && !short_prefix.prefix_dense_mma &&
           short_prefix.suffix_union_mma);
  const QsaV2PrefillPlan dense = qsa_v2_prefill_plan(16u, 0u, 16u);
  V2_CHECK(dense.t_sp == 16u && dense.prefix_dense_mma && !dense.suffix_union_mma);
  const QsaV2PrefillPlan sparse = qsa_v2_prefill_plan(40u, 16u, 16u);
  V2_CHECK(sparse.t_sp == 0u && !sparse.prefix_dense_mma && sparse.suffix_union_mma);
  return true;
}

inline bool test_split_bound_64bit() {
  const uint32_t total_n = 131072u, split_s = 32768u;
  volatile uint32_t sp_last =
      split_s;  // the former 32-bit numerator wraps to 0 for the final bound
  V2_CHECK(static_cast<uint32_t>(total_n * sp_last) / split_s == 0u);
  V2_CHECK(qsa_split_bound(total_n, split_s - 1u, split_s) == 131068u);
  V2_CHECK(qsa_split_bound(total_n, split_s, split_s) == 131072u);
  uint32_t prev = 0u;
  uint64_t covered = 0u;
  for (uint32_t sp = 0u; sp < split_s; ++sp) {
    const uint32_t t0 = qsa_split_bound(total_n, sp, split_s),
                   t1 = qsa_split_bound(total_n, sp + 1u, split_s);
    V2_CHECK(t0 == prev && t1 >= t0);
    covered += t1 - t0;
    prev = t1;
  }
  V2_CHECK(prev == total_n && covered == total_n);
  V2_CHECK(qsa_split_bound(0xFFFFFFFFu, 65534u, 65535u) == 0xFFFEFFFEu);
  return true;
}

// Single-row tiles over cells 0..n-1 (16 per tile), every cell selected by query 0.
inline std::vector<UnionTile> row0_tiles(uint32_t n) {
  std::vector<UnionTile> tiles;
  for (uint32_t c = 0u; c < n; ++c) {
    if (c % 16u == 0u) tiles.emplace_back();
    UnionTile& t = tiles.back();
    t.cell[t.n] = c;
    t.mask[t.n] = 1u;
    ++t.n;
  }
  return tiles;
}

// Final gated output (gate = 0 -> sigmoid = 0.5) of the union mirror for query 0 over explicit scores.
inline float union_out(const std::vector<float>& s, const std::vector<float>& v,
                       UnionEmuOpts opt = {}) {
  std::vector<float> out;
  emu_union_block(
      row0_tiles(static_cast<uint32_t>(s.size())), 1u, 1u,
      [&](uint32_t, uint32_t c) { return s[c]; }, v, out, opt);
  return bf16r(bf16r(out[0]) * sigm(0.0f));
}

// GQA decode (split-S partials + reduce_v2, gate = 0) and GQA verify (double-round epilogue) mirrors.
inline void gqa_outs(const std::vector<float>& s, const std::vector<float>& v, uint32_t split_s,
                     float& dec, float& ver) {
  const uint32_t n = static_cast<uint32_t>(s.size());
  std::vector<float> vrow(256u * n);
  for (uint32_t i = 0u; i < n; ++i)
    std::fill(vrow.begin() + i * 256u, vrow.begin() + (i + 1u) * 256u, v[i]);
  auto reset = [](PartAcc& pa) {
    std::fill(pa.a, pa.a + 256, 0.0f);
    pa.m = -INFINITY;
    pa.l = 0.0f;
  };
  std::vector<PartAcc> parts(split_s);
  PartAcc whole;
  reset(whole);
  for (uint32_t sp = 0u; sp < split_s; ++sp) {
    PartAcc& pa = parts[sp];
    reset(pa);
    for (uint32_t i = qsa_split_bound(n, sp, split_s); i < qsa_split_bound(n, sp + 1u, split_s);
         ++i)
      emu_step_v2(pa, s[i], &vrow[i * 256u]);
  }
  for (uint32_t i = 0u; i < n; ++i) emu_step_v2(whole, s[i], &vrow[i * 256u]);
  float gate[256] = {}, out[256];
  emu_reduce(parts, gate, true, out);
  dec = out[0];
  ver = bf16r(bf16r(whole.a[0] * osm_inv_l(whole.l)) * sigm(0.0f));
}

// Final gated output of the scalar prefill mirror (`k_qsa_prefill_sdpa_bf16_hd256`) for query 0.
inline float scalar_out(const std::vector<float>& s, const std::vector<float>& v) {
  std::vector<uint32_t> keys(s.size());
  std::iota(keys.begin(), keys.end(), 0u);
  return bf16r(bf16r(emu_scalar_pre(
                   keys, 0u, [&](uint32_t, uint32_t c) { return s[c]; }, v, 1u, 0u)) *
               sigm(0.0f));
}

inline bool same_out(float got, float want) {
  return std::isnan(want) ? std::isnan(got) : (std::memcmp(&got, &want, sizeof(float)) == 0);
}

// The online-softmax mirrors (union prefill, scalar prefill, GQA decode, GQA verify) must agree on the
// expected value, for every split count. Non-finite V is outside the union MMA contract (`with_union`
// false): the scalar and GQA kernels still keep exact IEEE per-key semantics there.
inline bool check_osm_case(const std::vector<float>& s, const std::vector<float>& v, float want,
                           bool with_union = true) {
  if (with_union) V2_CHECK(same_out(union_out(s, v), want));
  V2_CHECK(same_out(scalar_out(s, v), want));
  for (uint32_t split_s : {1u, 2u, 3u, 7u, 32u}) {
    float dec = 0.0f, ver = 0.0f;
    gqa_outs(s, v, split_s, dec, ver);
    V2_CHECK(same_out(dec, want) && same_out(ver, want));
  }
  return true;
}

inline bool test_osm_ieee_edges() {
  const float ninf = -INFINITY, pinf = INFINITY, nan = std::numeric_limits<float>::quiet_NaN();
  V2_CHECK(check_osm_case({ninf, 0.0f}, {1.0f, 1.0f}, 0.5f));
  V2_CHECK(
      check_osm_case({0.0f, ninf}, {1.0f, nan}, 0.5f, false));  // -inf key's NaN V never touched
  std::vector<float> s17(17u, ninf), v17(17u, 1.0f), v17n(17u, nan);
  s17[16] = 0.0f;
  v17n[16] = 1.0f;
  V2_CHECK(check_osm_case(s17, v17, 0.5f));  // first 16-key tile all -inf, second tile [0]
  V2_CHECK(check_osm_case(s17, v17n, 0.5f, false));
  V2_CHECK(check_osm_case({ninf, ninf}, {1.0f, 1.0f}, 0.0f));
  V2_CHECK(check_osm_case({-1e38f, -1e38f}, {1.0f, 1.0f}, 0.5f));
  V2_CHECK(check_osm_case({-1e38f, -3e38f}, {1.0f, 1.0f}, 0.5f));
  // Scalar / GQA: p = expf(-100) > 0 underflows BF16 but not FP32, so exact p * +inf = +inf.
  V2_CHECK(std::exp(-100.0f) > 0.0f && bf16r(std::exp(-100.0f)) == 0.0f);
  V2_CHECK(check_osm_case({0.0f, -100.0f}, {1.0f, pinf}, pinf, false));
  V2_CHECK(check_osm_case({0.0f, -100.0f}, {1.0f, -pinf}, -pinf, false));
  V2_CHECK(check_osm_case({0.0f, -100.0f}, {1.0f, nan}, nan, false));
  V2_CHECK(check_osm_case({0.0f, ninf, -100.0f}, {1.0f, nan, 1.0f}, 0.5f, false));
  V2_CHECK(check_osm_case({nan, 0.0f}, {1.0f, 1.0f}, nan));
  V2_CHECK(check_osm_case({0.0f, nan}, {1.0f, 1.0f}, nan));
  std::vector<float> s18(18u, 0.0f);
  s18[3] = nan;
  V2_CHECK(
      check_osm_case(s18, std::vector<float>(18u, 1.0f), nan));  // NaN tile, then a finite tile
  V2_CHECK(check_osm_case({pinf, 0.0f}, {1.0f, 3.0f}, 0.5f));
  V2_CHECK(check_osm_case({pinf, pinf}, {1.0f, 3.0f}, 1.0f));
  std::vector<float> s20(20u, 0.0f), v20(20u, 3.0f);
  s20[19] = pinf;
  v20[19] = 1.0f;
  V2_CHECK(check_osm_case(s20, v20, 0.5f));  // finite tile, then a +inf tile
  return true;
}

inline bool test_two_plane_p_parity() {
  const std::vector<float> s = {0.0f, -0.625f}, v = {0.0f, 1.0f};
  const float two = union_out(s, v), one = union_out(s, v, UnionEmuOpts{false});
  const float sc = bf16r(bf16r(emu_scalar_pre(
                             {0u, 1u}, 0u, [&](uint32_t, uint32_t c) { return s[c]; }, v, 1u, 0u)) *
                         sigm(0.0f));
  std::printf("      two-plane P: union %.10g (single-plane %.10g), scalar %.10g\n", two, one, sc);
  V2_CHECK(sc == 0.1748046875f && two == sc);  // bit-for-bit with the scalar FP32 kernel
  V2_CHECK(one == 0.173828125f);               // the former single BF16 plane drifts by 1 ulp here
  return true;
}

// Union kernel Q@K^T: raw BF16 Q and K, two 128-wide head-dim halves (each MMA modeled as a sequential
// FP32 FMA chain), score = half0 * 1/16 + half1 * 1/16.
inline float union_qk(const uint16_t* q, const uint16_t* k) {
  float h[2] = {0.0f, 0.0f};
  for (uint32_t d = 0u; d < 256u; ++d) {
    h[d >> 7u] = std::fma(qsa_bits_f32(static_cast<uint32_t>(q[d]) << 16u),
                          qsa_bits_f32(static_cast<uint32_t>(k[d]) << 16u), h[d >> 7u]);
  }
  return h[0] * 0.0625f + h[1] * 0.0625f;
}

// Scalar kernel Q@K^T: q * (1/16) per element, per-lane 8-element FMA chain, xor-butterfly warp sum.
inline float scalar_qk(const uint16_t* q, const uint16_t* k) {
  float v[32];
  for (uint32_t l = 0u; l < 32u; ++l) {
    v[l] = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t d = l * 8u + i;
      v[l] = std::fma(qsa_bits_f32(static_cast<uint32_t>(q[d]) << 16u) * 0.0625f,
                      qsa_bits_f32(static_cast<uint32_t>(k[d]) << 16u), v[l]);
    }
  }
  for (uint32_t off = 16u; off > 0u; off >>= 1u) {
    float nx[32];
    for (uint32_t l = 0u; l < 32u; ++l) nx[l] = v[l] + v[l ^ off];
    std::copy(nx, nx + 32, v);
  }
  return v[0];
}

inline uint16_t f2bf(float x) {
  return static_cast<uint16_t>(qsa_f32_bits(bf16r(x)) >> 16u);
}

// Random tiny normal-range BF16 (|x| in [2^-126, 2^-119)), either sign: in the union MMA contract.
inline uint16_t bf16_tiny_normal(SplitMix64& rng) {
  const uint32_t r = static_cast<uint32_t>(rng.next_u64());
  return static_cast<uint16_t>(((r & 1u) << 15u) | ((1u + ((r >> 1u) % 7u)) << 7u) |
                               ((r >> 4u) & 127u));
}

// In-contract normal-range bounds (CPU model only): |Q|, |K| <= 2^58 never overflows a half; tiny normal
// Q (2^-122, 2^-121) with |K| <= 2^58 stays exact (1/16 applied after the MMA); random rows (incl. tiny
// normal Q elements) match the scalar order within the FP32 accumulation bound.
inline bool test_union_qk_finite_range() {
  uint16_t q[256], k[256];
  std::fill(q, q + 256, static_cast<uint16_t>(0x5C80u));  // 2^58
  std::fill(k, k + 256, static_cast<uint16_t>(0xDC80u));  // -2^58
  V2_CHECK(union_qk(q, k) == -0x1p120f && scalar_qk(q, k) == -0x1p120f);
  std::fill(q, q + 256, static_cast<uint16_t>(0u));
  std::fill(k, k + 256, static_cast<uint16_t>(0u));
  q[0] = 0x0280u;  // 2^-122 (smallest-exponent region of the normal-range contract)
  k[0] = 0x5C80u;  // 2^58
  V2_CHECK(union_qk(q, k) == 0x1p-68f && scalar_qk(q, k) == 0x1p-68f);
  q[200] = 0x8300u;  // -2^-121, second half
  k[200] = 0x5380u;  // 2^40
  const float want = static_cast<float>(0x1p-68 - 0x1p-85);
  V2_CHECK(union_qk(q, k) == want && scalar_qk(q, k) == want);
  SplitMix64 rng(4242u);
  double max_rel = 0.0;
  for (uint32_t it = 0u; it < 4000u; ++it) {
    double mag = 0.0;
    for (uint32_t d = 0u; d < 256u; ++d) {
      q[d] = (d % 17u == it % 17u) ? bf16_tiny_normal(rng) : f2bf(rng.next_f32(-4.0f, 4.0f));
      k[d] = f2bf(rng.next_f32(-4.0f, 4.0f));
      mag += std::fabs(static_cast<double>(qsa_bits_f32(static_cast<uint32_t>(q[d]) << 16u)) *
                       qsa_bits_f32(static_cast<uint32_t>(k[d]) << 16u)) /
             16.0;
    }
    const double diff = std::fabs(static_cast<double>(union_qk(q, k)) - scalar_qk(q, k));
    max_rel = std::max(max_rel, diff / mag);
    V2_CHECK(diff <= 0x1p-16 * mag);  // ~256 FP32 rounding steps of 2^-24 each
  }
  std::printf("      union Q@K^T vs scalar order: max |diff| / sum|q k|/16 = %.3g\n", max_rel);
  return true;
}

// End-to-end union (BF16 MMA scores, two-plane P, P@V MMA) vs scalar FP32 kernel, CPU model only, hd = 256:
// tiny normal-range Q elements, a skewed-weight row (|score| up to ~80), partially -inf rows and an all-masked row.
inline bool test_union_e2e_parity() {
  SplitMix64 rng(909u);
  constexpr uint32_t D = 256u;
  const uint32_t kpool = 4u, pos0 = 63u, q_len = 16u, top_m = 3u, n_cells = pos0 + q_len;
  const auto sel = make_sel_rows(rng, q_len, pos0, kpool, top_m);
  const auto tiles = emu_union_tiles(sel, 0u, q_len, pos0, kpool, top_m);
  std::vector<uint16_t> Q(q_len * D), K(n_cells * D);
  std::vector<float> V(n_cells * D);
  for (uint32_t r = 0u; r < q_len; ++r) {
    const float amp = (r == 2u) ? 12.0f : 2.0f;  // row 2: skewed softmax weights
    for (uint32_t d = 0u; d < D; ++d)
      Q[r * D + d] = (d % 11u == r % 11u) ? bf16_tiny_normal(rng) : f2bf(rng.next_f32(-amp, amp));
  }
  for (auto& x : K) x = f2bf(rng.next_f32(-2.0f, 2.0f));
  for (auto& x : V) x = bf16r(rng.next_f32(-1.0f, 1.0f));
  auto masked = [](uint32_t r, uint32_t c) { return r == 7u || (r == 9u && c % 3u == 0u); };
  auto su = [&](uint32_t r, uint32_t c) {
    return masked(r, c) ? -INFINITY : union_qk(&Q[r * D], &K[c * D]);
  };
  auto ss = [&](uint32_t r, uint32_t c) {
    return masked(r, c) ? -INFINITY : scalar_qk(&Q[r * D], &K[c * D]);
  };
  std::vector<float> got;
  emu_union_block(tiles, q_len, D, su, V, got);
  double max_err = 0.0;
  uint32_t n_diff = 0u, n_cmp = 0u;
  for (uint32_t r = 0u; r < q_len; ++r) {
    const auto keys = union_row_keys(tiles, r);
    for (uint32_t d = 0u; d < D; ++d) {
      const float pre = got[r * D + d], sc = emu_scalar_pre(keys, r, ss, V, D, d);
      if (r == 7u) V2_CHECK(pre == 0.0f && sc == 0.0f);  // all-masked row writes 0
      V2_CHECK(std::isfinite(pre));
      max_err = std::max(max_err, std::fabs(static_cast<double>(pre) - sc));
      const float ob = bf16r(bf16r(pre) * sigm(0.3f)), os = bf16r(bf16r(sc) * sigm(0.3f));
      ++n_cmp;
      if (ob != os) {  // near-zero outputs may cross several fine BF16 ulps for a ~1e-6 error
        ++n_diff;
        V2_CHECK(std::fabs(ob - os) <= std::fabs(os) * 0x1p-7f + 2e-6f);
      }
    }
  }
  std::printf("      union e2e hd256: max |o/l diff| vs scalar = %.3g, bf16 diffs = %u / %u\n",
              max_err, n_diff, n_cmp);
  V2_CHECK(max_err <= 1e-4 && n_diff * 50u <= n_cmp);
  return true;
}

inline bool run_qsa_v2_edge_tests() {
  return test_mma_capability_fail_fast() && test_split_bound_64bit() && test_osm_ieee_edges() &&
         test_two_plane_p_parity() && test_union_qk_finite_range() && test_union_e2e_parity() &&
         w6b_test::run_all_wave6b_tests() && w6c_test::run_all_wave6c_tests() &&
         w6d_test::run_all_wave6d_tests() && pfuse_test::run_all_prefill_fusion_tests();
}

}  // namespace qsa_v2_test
