// Wave 5A fused prefill HC4 CPU suite (`src/wave5_hc_prefill.{cuh,cu}`): env parser, SM80+ probe core with
// fake CUDA queries, launcher argument contracts, XOR-swizzle + 32-bank SMEM maps, the fused write + RMSNorm
// mirror vs the separate `hc_write_bf16_2d` + `hc_rms_norm_bf16_2d` mirrors (0 ULP), and lane-exact CPU
// models of the down + inj and up + mix MMA kernels (production swizzle / fragment helpers with host-mirror
// epilogues, m16n8k16 emulated with FP64 products summed then rounded to FP32 per MMA) vs FP64 references.
// Scope: CPU models pin the data movement, fragment maps, tails and epilogue formulas; they do not model
// the hardware MMA accumulation order or its BF16 subnormal flush (inputs stay in normal BF16 range).
#pragma once

// clang-format off
#include "wave5_hc_prefill.cuh"
#include "erallm_internal.h"
#include "test_qsa_gdn_ref.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
// clang-format on

namespace w5_test {
using namespace q4w5;
using erallm_test::SplitMix64;

#define W5_CHECK(cond)                                                       \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline uint16_t f2b(float f) {
  return erallm::f32_to_bf16_u16_rne(f);
}
inline float b2f(uint16_t u) {
  return erallm::bf16_u16_to_f32(u);
}
inline float bfr(float f) {
  return b2f(f2b(f));
}
inline float silu_h(float x) {
  return x / (1.0f + std::exp(-x));
}
inline float sig_h(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}
inline uint32_t lo16(uint32_t w) {
  return w & 0xFFFFu;
}
inline uint32_t hi16(uint32_t w) {
  return w >> 16u;
}
inline int32_t bf16_ord(uint16_t u) {
  return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}
inline uint32_t bf16_ulp(uint16_t a, uint16_t b) {
  const int32_t d = bf16_ord(a) - bf16_ord(b);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}
// Production epilogues (cuBLAS BF16 output rounding + elementwise kernels), host mirrors.
inline uint16_t epi_silu(float acc, float hc) {
  return f2b(silu_h(bfr(bfr(acc) / hc)));
}
inline uint16_t epi_2sig(float acc, float hc) {
  return f2b(2.0f * sig_h(bfr(bfr(acc) / hc)));
}
inline uint16_t epi_gate(float acc) {
  return f2b(sig_h(bfr(acc)));
}

// ---------------------------------------------------------------------------------------------------
// 1. Env parser, model dims, geometry
// ---------------------------------------------------------------------------------------------------
inline bool test_env_dims_geometry() {
  W5_CHECK(!parse_wave5_hc_prefill_env(nullptr) && !parse_wave5_hc_prefill_env("") &&
           !parse_wave5_hc_prefill_env("0"));
  W5_CHECK(parse_wave5_hc_prefill_env("1"));
  for (const char* bad : {"2", "true", "on", " 1", "1 ", "01", "00", "-1", "yes"}) {
    bool threw = false;
    try {
      (void)parse_wave5_hc_prefill_env(bad);
    } catch (const std::runtime_error& e) {
      threw = std::strstr(e.what(), "ERALLM_CUDA_WAVE5_HC_PREFILL") != nullptr;
    }
    W5_CHECK(threw);
  }
  W5_CHECK(wave5_hc_dims_ok(2048u, 4u, 256u) && wave5_hc_dims_ok(32u, 4u, 64u));
  W5_CHECK(!wave5_hc_dims_ok(2048u, 2u, 256u) && !wave5_hc_dims_ok(2048u, 8u, 256u) &&
           !wave5_hc_dims_ok(2080u, 4u, 256u));
  W5_CHECK(!wave5_hc_dims_ok(2047u, 4u, 256u) && !wave5_hc_dims_ok(2048u, 4u, 96u) &&
           !wave5_hc_dims_ok(0u, 4u, 64u));
  W5_CHECK(down_bm(1u) == 16u && down_bm(512u) == 16u && down_bm(513u) == 32u &&
           down_bm(2048u) == 32u);
  W5_CHECK(up_bm(true) == 64u && up_bm(false) == 32u);
  // 2-stage SMEM <= 48 KiB for every instantiation; epilogue scratch fits the reused stages.
  for (uint32_t bm : {16u, 32u}) {
    for (bool a8 : {true, false}) {
      W5_CHECK(2u * down_stage_bytes(bm, a8) <= 49152u &&
               4u * bm * 8u * 4u <= 2u * down_stage_bytes(bm, a8));
    }
  }
  W5_CHECK(2u * up_stage_bytes(64u, true) == 32768u && 2u * up_stage_bytes(32u, false) == 40960u);
  W5_CHECK(kUpHC * 64u * 64u <= 2u * up_stage_bytes(64u, true) &&
           kUpHC * 32u * 64u <= 2u * up_stage_bytes(32u, false));
  // Grid of the production shape: T = 2048, hc_lr = 256 -> 4 x 64 = 256 down CTAs.
  W5_CHECK((256u / kDownBN) * ((2048u + down_bm(2048u) - 1u) / down_bm(2048u)) == 256u);
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 2. SM80+ probe core (fake queries) + fail-fast verdict
// ---------------------------------------------------------------------------------------------------
inline bool test_probe() {
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  int major_calls = 0, vers_calls = 0, major = 8, ptx = 89, bin = 89, e_major = 0, e_vers = 0,
      fail_at = -1;
  auto get_major = [&](int, int* m) {
    ++major_calls;
    *m = major;
    return e_major;
  };
  auto get_vers = [&](int k, int* p, int* b) {
    ++vers_calls;
    if (k == fail_at) {
      *p = 99;
      *b = 99;
      return e_vers;
    }  // out-params garbage on failure
    *p = ptx;
    *b = bin;
    return 0;
  };
  bool sup = true;
  const char* why = nullptr;
  auto probe = [&](int dev) {
    return probe_mma_impl(dev, cache, kProbeKernels, get_major, get_vers, &sup, &why);
  };
  major = 7;  // sm_75 device: completed + cached before any function-attributes query
  W5_CHECK(probe(0) == 0 && !sup && why != nullptr && std::strstr(why, "sm_80") != nullptr &&
           vers_calls == 0);
  W5_CHECK(probe(0) == 0 && !sup && major_calls == 1 && vers_calls == 0 &&
           cache[0].load() == kMmaNoDevice);
  major = 8;
  fail_at = 3;  // raw 222 from the 4th image query: propagated, uncached, never "unsupported"
  e_vers = kCudaErrorUnsupportedPtxVersion;
  W5_CHECK(probe(1) == kCudaErrorUnsupportedPtxVersion && !sup && why != nullptr &&
           vers_calls == 4);
  W5_CHECK(cache[1].load() == kMmaUnknown);
  const char* log_why = "x";
  W5_CHECK(mma_require_verdict(kCudaErrorUnsupportedPtxVersion, sup, why, &log_why) == 222 &&
           log_why == nullptr);
  e_vers = 700;  // any other raw query error, also uncached
  W5_CHECK(probe(1) == 700 && cache[1].load() == kMmaUnknown);
  fail_at = -1;
  e_major = 2;
  W5_CHECK(probe(2) == 2 && !sup && why != nullptr && cache[2].load() == kMmaUnknown);
  e_major = 0;
  vers_calls = 0;
  W5_CHECK(probe(1) == 0 && sup && why == nullptr && cache[1].load() == kMmaSupported &&
           vers_calls == kProbeKernels);
  W5_CHECK(probe(1) == 0 && sup && vers_calls == kProbeKernels);  // cached
  bin = 75;                                                       // sm_75 SASS on an Ampere+ device
  W5_CHECK(probe(3) == 0 && !sup && std::strstr(why, "SASS") != nullptr &&
           cache[3].load() == kMmaNoImage);
  bin = 89;
  ptx = 75;  // sm_75 PTX JIT
  W5_CHECK(probe(4) == 0 && !sup && std::strstr(why, "PTX") != nullptr &&
           cache[4].load() == kMmaNoImage);
  ptx = 89;
  W5_CHECK(probe(-1) == 0 && sup && why == nullptr);  // uncacheable device id still completes
  W5_CHECK(mma_require_verdict(0, false, why, &log_why) == 222 && log_why != nullptr);
  W5_CHECK(mma_require_verdict(0, false, mma_unsupported_reason(kMmaNoDevice), &log_why) == 222 &&
           std::strstr(log_why, "sm_80") != nullptr);
  W5_CHECK(mma_require_verdict(0, true, nullptr, &log_why) == 0 && log_why == nullptr);
  W5_CHECK(mma_require_verdict(2, false, nullptr, &log_why) == 2 && log_why == nullptr);
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 3. Launcher argument contracts (portable validators used by the launchers before any CUDA call)
// ---------------------------------------------------------------------------------------------------
inline bool test_args() {
  alignas(16) static uint8_t buf[4096];
  const void* a = buf;
  const void* m1 = buf + 1;
  const void* m2 = buf + 2;
  const void* m4 = buf + 4;
  const uint16_t* scb = reinterpret_cast<const uint16_t*>(buf);
  const uint16_t* sc_odd = reinterpret_cast<const uint16_t*>(buf + 1);
  HcLinView dn{true, 256u, 8192u, a, scb, scb};
  W5_CHECK(down_args_ok(dn, a, a, a, a, 2048u, 4u) &&
           down_args_ok(dn, a, nullptr, a, nullptr, 1u, 4u));
  W5_CHECK(down_args_ok(dn, a, a, m4, m2, 17u, 4u));  // mix 4B, inj 2B
  W5_CHECK(!down_args_ok(dn, a, a, a, a, 17u, 8u));   // R1-M1: hc != 4 rejected
  W5_CHECK(!down_args_ok(dn, m2, a, a, a, 17u, 4u) && !down_args_ok(dn, a, m2, a, a, 17u, 4u));
  W5_CHECK(!down_args_ok(dn, a, a, m2, a, 17u, 4u) &&
           !down_args_ok(dn, a, a, a, m1, 17u, 4u));  // odd inj
  W5_CHECK(!down_args_ok(dn, nullptr, a, a, a, 17u, 4u) &&
           !down_args_ok(dn, a, a, nullptr, a, 17u, 4u));
  W5_CHECK(!down_args_ok(dn, a, a, a, nullptr, 17u, 4u) &&
           !down_args_ok(dn, a, nullptr, a, a, 17u, 4u));
  W5_CHECK(!down_args_ok(dn, a, a, a, a, 0u, 4u) && !down_args_ok(dn, a, a, a, a, 17u, 0u));
  HcLinView bad = dn;
  bad.R = 200u;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.K = 8160u;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.K = 64u;  // R1-M1: implied D = 16 (% 32 != 0)
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.K = 8320u;  // R1-M1: implied D = 2080 (> 2048)
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.w = m2;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.sc = sc_odd;  // R1-M3: odd sc / bi
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.bi = sc_odd;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.sc = nullptr;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad.is_a8 = false;  // BF16 weights ignore sc / bi
  W5_CHECK(down_args_ok(bad, a, a, a, a, 17u, 4u));
  bad = dn;
  bad.w = nullptr;
  W5_CHECK(!down_args_ok(bad, a, a, a, a, 17u, 4u));
  W5_CHECK(!down_args_ok(dn, a, a, a, a, 65536u * 32u + 1u, 4u));  // grid y > 65535
  W5_CHECK(!down_args_ok(dn, a, a, a, a, 0xFFFFFFFFu, 4u));        // R1-M2: no T + BM - 1 wrap
  HcLinView up{true, 8192u, 256u, a, scb, scb};
  W5_CHECK(up_args_ok(up, a, a, a, a, 2048u, 2048u, 4u) &&
           up_args_ok(up, a, m4, m4, buf + 8, 1u, 2048u, 4u));
  W5_CHECK(!up_args_ok(up, m2, a, a, a, 17u, 2048u, 4u) &&
           !up_args_ok(up, a, m2, a, a, 17u, 2048u, 4u));
  W5_CHECK(!up_args_ok(up, a, a, m2, a, 17u, 2048u, 4u) &&
           !up_args_ok(up, a, a, a, m4, 17u, 2048u, 4u));
  W5_CHECK(!up_args_ok(up, a, a, a, nullptr, 17u, 2048u, 4u) &&
           !up_args_ok(up, nullptr, a, a, a, 17u, 2048u, 4u));
  W5_CHECK(!up_args_ok(up, a, a, a, a, 17u, 2048u, 3u) &&
           !up_args_ok(up, a, a, a, a, 17u, 2016u, 4u));
  W5_CHECK(!up_args_ok(up, a, a, a, a, 0u, 2048u, 4u) &&
           !up_args_ok(up, a, a, a, a, 17u, 2040u, 4u));
  W5_CHECK(!up_args_ok(up, a, a, a, a, 0xFFFFFFFFu, 2048u, 4u));  // R1-M2: no T + BM - 1 wrap
  bad = up;
  bad.R = 8320u;  // R1-M1: D = 2080 (> 2048) rejected
  W5_CHECK(!up_args_ok(bad, a, a, a, a, 17u, 2080u, 4u));
  bad = up;
  bad.K = 200u;
  W5_CHECK(!up_args_ok(bad, a, a, a, a, 17u, 2048u, 4u));
  W5_CHECK(write_rms_args_ok(a, a, a, a, a, 2048u, 2048u, 4u) &&
           write_rms_args_ok(m2, m4, m2, m4, m2, 1u, 32u, 4u));
  W5_CHECK(!write_rms_args_ok(a, a, a, a, a, 1u, 1000u, 4u));  // R1-M1: D % 32 != 0 rejected
  W5_CHECK(!write_rms_args_ok(a, a, a, a, a, 1u, 2048u, 8u));  // R1-M1: hc != 4 rejected
  W5_CHECK(!write_rms_args_ok(m1, a, a, a, a, 1u, 2048u, 4u) &&
           !write_rms_args_ok(a, m2, a, a, a, 1u, 2048u, 4u));
  W5_CHECK(!write_rms_args_ok(a, a, m1, a, a, 1u, 2048u, 4u) &&
           !write_rms_args_ok(a, a, a, m2, a, 1u, 2048u, 4u));
  W5_CHECK(!write_rms_args_ok(a, a, a, a, m1, 1u, 2048u, 4u));  // R1-M3: misaligned BF16/FP32
  W5_CHECK(!write_rms_args_ok(a, a, a, a, a, 1u, 2049u, 4u) &&
           !write_rms_args_ok(a, a, a, a, a, 0u, 2048u, 4u));
  W5_CHECK(!write_rms_args_ok(a, a, nullptr, a, a, 1u, 2048u, 4u) &&
           !write_rms_args_ok(a, a, a, a, a, 1u, 2048u, 0u));
  W5_CHECK(!write_rms_args_ok(a, a, a, a, a, 0x40000000u, 2048u, 4u));
  return true;
}

// ---------------------------------------------------------------------------------------------------
// 4. XOR swizzles: row permutations, 32-bank maps of every SMEM access pattern, permuted-K fragment map
// ---------------------------------------------------------------------------------------------------
inline bool phase_conflict_free(const std::vector<uint32_t>& byte_addr, uint32_t words) {
  uint32_t mask = 0u;
  for (uint32_t ad : byte_addr) {
    for (uint32_t w = 0u; w < words; ++w) {
      const uint32_t bank = ((ad >> 2u) + w) & 31u;
      if (mask & (1u << bank)) return false;
      mask |= 1u << bank;
    }
  }
  return true;
}

inline bool test_swizzle_banks() {
  for (uint32_t r = 0u; r < 128u; ++r) {
    uint32_t m8 = 0u, m4 = 0u, m16 = 0u;
    for (uint32_t c = 0u; c < 8u; ++c) m8 |= 1u << swz128(r, c);
    for (uint32_t c = 0u; c < 4u; ++c) m4 |= 1u << swz64(r, c);
    for (uint32_t w = 0u; w < 16u; ++w)
      m16 |= 1u << (gs_word(0u, 64u, r % 64u, w) - (r % 64u) * 16u);
    W5_CHECK(m8 == 0xFFu && m4 == 0xFu && m16 == 0xFFFFu);
  }
  for (uint32_t p = 0u; p < 2u; ++p) {
    for (uint32_t base = 0u; base < 128u; base += 8u) {
      for (uint32_t ph = 0u; ph < 4u; ++ph) {  // lds.128: 4 phases x 8 lanes (A and BF16 B tiles)
        std::vector<uint32_t> ad;
        for (uint32_t lane = 8u * ph; lane < 8u * ph + 8u; ++lane) {
          ad.push_back(off128(base + (lane >> 2u), frag_chunk(p, lane & 3u)));
        }
        W5_CHECK(phase_conflict_free(ad, 4u));
      }
      for (uint32_t ph = 0u; ph < 2u; ++ph) {  // lds.64: 2 phases x 16 lanes (u8 B tiles)
        std::vector<uint32_t> ad;
        for (uint32_t lane = 16u * ph; lane < 16u * ph + 16u; ++lane) {
          ad.push_back(off64_c8(base + (lane >> 2u), frag_chunk(p, lane & 3u)));
        }
        W5_CHECK(phase_conflict_free(ad, 2u));
      }
    }
  }
  for (uint32_t i0 = 0u; i0 < 1024u; i0 += 8u) {  // cp.async 16B writers: 8-thread phases
    std::vector<uint32_t> a128, a64;
    for (uint32_t i = i0; i < i0 + 8u; ++i) {
      a128.push_back(off128(i >> 3u, i & 7u));
      a64.push_back((i >> 2u) * 64u + (swz64(i >> 2u, i & 3u) << 4u));
    }
    W5_CHECK(phase_conflict_free(a128, 4u) && phase_conflict_free(a64, 4u));
  }
  for (uint32_t bm : {32u, 64u}) {  // up epilogue gate tile: fragment writes + row-pair reads
    for (uint32_t s = 0u; s < kUpHC; ++s) {
      for (uint32_t base = 0u; base < bm; base += 8u) {
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          std::vector<uint32_t> ad;
          for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ad.push_back(4u * gs_word(s, bm, base + (lane >> 2u), nt * 4u + (lane & 3u)));
          }
          W5_CHECK(phase_conflict_free(ad, 1u));
        }
      }
      for (uint32_t r0 = 0u; r0 < bm; r0 += 2u) {
        std::vector<uint32_t> ad;
        for (uint32_t lane = 0u; lane < 32u; ++lane)
          ad.push_back(4u * gs_word(s, bm, r0 + (lane >> 4u), lane & 15u));
        W5_CHECK(phase_conflict_free(ad, 1u));
      }
    }
  }
  // Permuted-K map: each MMA (p, j) covers 16 distinct K in [32 p, 32 p + 32); (j = 0, 1) tile the pair;
  // lane q's 8 K values are the chunk it loads.
  for (uint32_t p = 0u; p < 2u; ++p) {
    uint32_t pair_mask = 0u;
    for (uint32_t j = 0u; j < 2u; ++j) {
      uint32_t mask = 0u;
      for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
          for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t k = frag_k(p, q, j, hi, i);
            W5_CHECK(k >= 32u * p && k < 32u * p + 32u && k / 8u == frag_chunk(p, q));
            mask |= 1u << (k - 32u * p);
          }
        }
      }
      uint32_t m = mask;
      m -= (m >> 1u) & 0x55555555u;
      m = (m & 0x33333333u) + ((m >> 2u) & 0x33333333u);
      const uint32_t bits = (((m + (m >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
      W5_CHECK(bits == 16u);
      W5_CHECK((pair_mask & mask) == 0u);
      pair_mask |= mask;
    }
    W5_CHECK(pair_mask == 0xFFFFFFFFu);
  }
  return true;
}

}  // namespace w5_test

// clang-format off
#include "test_wave5a_hc_prefill_mma_ref.h"
// clang-format on
