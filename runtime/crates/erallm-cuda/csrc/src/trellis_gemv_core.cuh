// Shared trellis-w15 (digest 37f72431, window=15) C++17 / CUDA core.
// Compiles identically for:
//   (1) RTX 4090 CUDA (`nvcc -arch=sm_89 -O3`, TF32 off, no --use_fast_math / -ftz=false)
//   (2) 0-GPU CPU SIMT emulation (`clang++`/`g++ -DTRELLIS_CPU_EMU=1 -std=c++17 -O2 -ffp-contract=off`)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "trellis_w15_table.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TRELLIS_HD __host__ __device__ __forceinline__
#define TRELLIS_D __device__ __forceinline__
#else
#define TRELLIS_HD inline
#define TRELLIS_D inline
#endif

// Canonical trellis-w15 rate set (mirrors `erallm::is_supported_stq_rate`); expand `X(rate)` once per
// rate so every rate-dispatch switch shares one list.
#define TRELLIS_FOR_EACH_STQ_RATE(X) X(32) X(42) X(48) X(52) X(56) X(64) X(72) X(80) X(96)

namespace trellis {

static constexpr float INV_SQRT128 = 0.08838834764831845f;
static constexpr uint32_t WINDOW_MASK = 0x7FFFu;
static constexpr uint32_t CHUNK_HBLK =
    16u;  // 16 * 128 = 2048 K-elements (8 KiB smem -> 1-pass K=2048!)
static constexpr uint32_t CHUNK_K = CHUNK_HBLK * 128u;
static constexpr uint32_t CHUNK_TK = CHUNK_K / 16u;  // 128 tiles of 16 rows

struct HashRow {
  uint32_t mult;
  uint32_t mask;
};

// Exact 57-row canonical trellis-w15 table (even n = 16..128, digest 37f72431).
TRELLIS_HD constexpr HashRow hash_row_at(uint32_t n) {
  switch (n) {
    case 16u:
      return {0x84D1CF89u, 0x8FE08947u};
    case 18u:
      return {0x84C1CF49u, 0x8FE48A47u};
    case 20u:
      return {0x84D1CFE9u, 0x8FE08A47u};
    case 22u:
      return {0x84D1CFC9u, 0x8FF08B67u};
    case 24u:
      return {0x84C1CF49u, 0x8FE08B47u};
    case 26u:
      return {0x84C1CF99u, 0x8FA08B66u};
    case 28u:
      return {0x862C1D37u, 0x8FF28C50u};
    case 30u:
      return {0x84641FB7u, 0x8FA08C40u};
    case 32u:
      return {0x846C1FA7u, 0x8FE08C80u};
    case 34u:
      return {0x844C1FD7u, 0x8FFE8C98u};
    case 36u:
      return {0x846C1FA7u, 0x8FFE8D10u};
    case 38u:
      return {0x845C1F77u, 0x8FFA8E10u};
    case 40u:
      return {0x843C1FA7u, 0x8FFE8E40u};
    case 42u:
      return {0x843C1FA7u, 0x8FFE8E40u};
    case 44u:
      return {0x842C1FC7u, 0x8FFF8F00u};
    case 46u:
      return {0x843C1FB7u, 0x8FFE8F10u};
    case 48u:
      return {0x84181FB5u, 0x8FE08F80u};
    case 50u:
      return {0x84081F75u, 0x8FFA8F72u};
    case 52u:
      return {0x84081F75u, 0x8FD68FD0u};
    case 54u:
      return {0x84241F27u, 0x8FFC8FC0u};
    case 56u:
      return {0x84081F73u, 0x8FE08F80u};
    case 58u:
      return {0x84081F75u, 0x8FBE8FF0u};
    case 60u:
      return {0x3FED4CEFu, 0x8FE08FE0u};
    case 62u:
      return {0x3FED4CEFu, 0x8FC18FF2u};
    case 64u:
      return {0x3FED4CEFu, 0x8FF08FF0u};
    case 66u:
      return {0x3FED4CEFu, 0x8FE28FF0u};
    case 68u:
      return {0x3FED4CEFu, 0x8FE08FE0u};
    case 70u:
      return {0x80081B7Bu, 0x8FF08FC8u};
    case 72u:
      return {0x80081B7Bu, 0x8FF48FC0u};
    case 74u:
      return {0x400036CBu, 0x8F448FFFu};
    case 76u:
      return {0x400036CBu, 0x8FE48FFFu};
    case 78u:
      return {0x400036CBu, 0x8F448FF9u};
    case 80u:
      return {0x8000387Bu, 0x8FE08FF7u};
    case 82u:
      return {0x8000387Bu, 0x8FC08FEEu};
    case 84u:
      return {0x80003779u, 0x8FE88FFEu};
    case 86u:
      return {0x80003779u, 0x8FC88FFCu};
    case 88u:
      return {0x80003779u, 0x8FCA8FFCu};
    case 90u:
      return {0x80003779u, 0x8FCC8FFEu};
    case 92u:
      return {0x80003879u, 0x8FFC8FEFu};
    case 94u:
      return {0x50003851u, 0x8FF98FFFu};
    case 96u:
      return {0xD0003751u, 0x8FF98FFFu};
    case 98u:
      return {0x50003851u, 0x8FF98FF6u};
    case 100u:
      return {0xD0003931u, 0x8FF98FFFu};
    case 102u:
      return {0xD0003931u, 0x8FF98FFAu};
    case 104u:
      return {0xD0003931u, 0x8FF48FFAu};
    case 106u:
      return {0x300031B1u, 0x8FFB8FFCu};
    case 108u:
      return {0x300031B1u, 0x8FFA8FFEu};
    case 110u:
      return {0x300031B1u, 0x8FFB8FFCu};
    case 112u:
      return {0xC00031F1u, 0x8FFE8FFAu};
    case 114u:
      return {0x400031F1u, 0x8FFE8FFEu};
    case 116u:
      return {0x400031F1u, 0x8FFE8FFEu};
    case 118u:
      return {0x40003931u, 0x8FFC8FFCu};
    case 120u:
      return {0x40003931u, 0x8FFC8FFCu};
    case 122u:
      return {0x40003931u, 0x8FF88FFEu};
    case 124u:
      return {0x40003931u, 0x8FF88FFCu};
    case 126u:
      return {0x80003811u, 0x8FFC8FFCu};
    case 128u:
      return {0x80003811u, 0x8FFC8FFCu};
    default:
      return {0u, 0u};
  }
}

// Compile-time zero-drift proof: every switch row above must equal the generated single source
// `trellis_w15_table.cuh` (scripts/gen_format.py from format/codecs/trellis-w15/table.json).
constexpr bool hash_rows_match_generated_table() {
  namespace fmt = ::erallm::format;
  for (size_t i = 0; i < fmt::kTrellisW15RowCount; ++i) {
    const HashRow r = hash_row_at(static_cast<uint32_t>(fmt::kTrellisW15RateLo + 2u * i));
    if (r.mult != fmt::kTrellisW15Table[i].mult || r.mask != fmt::kTrellisW15Table[i].mask) {
      return false;
    }
  }
  return hash_row_at(static_cast<uint32_t>(fmt::kTrellisW15RateHi + 2u)).mult == 0u;
}
static_assert(hash_rows_match_generated_table(),
              "trellis-w15 table drifted from trellis_w15_table.cuh");
static_assert(WINDOW_MASK == ::erallm::format::kTrellisW15WindowMask,
              "trellis-w15 window mask drift");

// Pure IEEE-754 binary16 <-> binary32 helpers for host/CPU emulation (round-to-nearest-even).
TRELLIS_HD float f16_u16_to_f32_host(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
  uint32_t e = (h >> 10u) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t u = 0u;
  if (e == 0u) {
    if (m == 0u) {
      u = s;
    } else {
      // Subnormal binary16 -> normal binary32
      int exp = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --exp;
      }
      m &= 0x03FFu;
      u = s | (static_cast<uint32_t>(exp + 127) << 23u) | (m << 13u);
    }
  } else if (e == 31u) {
    u = s | 0x7F800000u | (m << 13u);
  } else {
    u = s | ((e + 112u) << 23u) | (m << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

TRELLIS_HD uint16_t f32_to_f16_u16_host(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  const uint16_t s = static_cast<uint16_t>((u >> 16u) & 0x8000u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u >= 0x7F800000u) {
    // Inf or NaN
    const uint16_t nan_m =
        (abs_u > 0x7F800000u) ? static_cast<uint16_t>(0x0200u | ((u >> 13u) & 0x03FFu)) : 0u;
    return static_cast<uint16_t>(s | 0x7C00u | nan_m);
  }
  if (abs_u < 0x33000000u) {
    // < 2^-25 -> underflows to signed zero
    return s;
  }
  if (abs_u < 0x38800000u) {
    // Subnormal binary16 (exponent < -14)
    const int shift = 113 - static_cast<int>(abs_u >> 23u);
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    const uint32_t half_bit = 1u << (shift + 12);
    const uint32_t low_mask = (1u << (shift + 13)) - 1u;
    const uint32_t rem = mant & low_mask;
    uint32_t q = mant >> (shift + 13);
    if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
      ++q;
    }
    return static_cast<uint16_t>(s | q);
  }
  if (abs_u >= 0x47800000u) {
    // Overflow -> Inf
    return static_cast<uint16_t>(s | 0x7C00u);
  }
  // Normal binary16 with round-to-nearest-even
  const uint32_t exp = (abs_u >> 23u) - 112u;
  const uint32_t mant = abs_u & 0x007FFFFFu;
  const uint32_t round_bias = 0x00000FFFu + ((mant >> 13u) & 1u);
  const uint32_t rounded = (exp << 10u) + ((mant + round_bias) >> 13u);
  if (rounded >= 0x7C00u) {
    return static_cast<uint16_t>(s | 0x7C00u);
  }
  return static_cast<uint16_t>(s | rounded);
}

// Exact trellis-w15 single codeword decode -> unscaled float32 (multiply accumulated sum by 4096.0f once).
TRELLIS_HD float stq_decode_unscaled_f32_pair(uint32_t cw, uint32_t mult, uint32_t mask) {
  const uint32_t p = ((cw & WINDOW_MASK) * mult) & mask;
#if defined(__CUDA_ARCH__)
  const __half lo = __ushort_as_half(static_cast<uint16_t>(p & 0xFFFFu));
  const __half hi = __ushort_as_half(static_cast<uint16_t>(p >> 16u));
  return __half2float(__hadd(lo, hi));
#else
  const float lo = f16_u16_to_f32_host(static_cast<uint16_t>(p & 0xFFFFu));
  const float hi = f16_u16_to_f32_host(static_cast<uint16_t>(p >> 16u));
  const uint16_t s16 = f32_to_f16_u16_host(lo + hi);
  return f16_u16_to_f32_host(s16);
#endif
}

template <uint32_t N>
TRELLIS_HD float stq_decode_unscaled_f32(uint32_t cw) {
  constexpr HashRow r = hash_row_at(N);
  static_assert(r.mult != 0u, "trellis-w15 rate missing");
  return stq_decode_unscaled_f32_pair(cw, r.mult, r.mask);
}

struct F32x2 {
  float x, y;
};

// Packed 2-codeword decode -> packed IEEE FP16x2 in uint32_t (1 PRMT + 1 HADD2 on CUDA, 0-ULP exact).
template <uint32_t N>
TRELLIS_HD uint32_t stq_decode2_unscaled_h2(uint32_t cw0, uint32_t cw1) {
  constexpr HashRow r = hash_row_at(N);
  static_assert(r.mult != 0u, "trellis-w15 rate missing");
#if defined(__CUDA_ARCH__)
  const uint32_t p0 = ((cw0 & WINDOW_MASK) * r.mult) & r.mask;
  const uint32_t p1 = ((cw1 & WINDOW_MASK) * r.mult) & r.mask;
  const uint32_t lo_pair = __byte_perm(p0, p1, 0x5410u);
  const uint32_t hi_pair = __byte_perm(p0, p1, 0x7632u);
  __half2 h_lo, h_hi;
  std::memcpy(&h_lo, &lo_pair, sizeof(uint32_t));
  std::memcpy(&h_hi, &hi_pair, sizeof(uint32_t));
  const __half2 sum = __hadd2(h_lo, h_hi);
  uint32_t packed = 0u;
  std::memcpy(&packed, &sum, sizeof(uint32_t));
  return packed;
#else
  const uint32_t p0 = ((cw0 & WINDOW_MASK) * r.mult) & r.mask;
  const uint32_t p1 = ((cw1 & WINDOW_MASK) * r.mult) & r.mask;
  const float s0 = f16_u16_to_f32_host(static_cast<uint16_t>(p0 & 0xFFFFu)) +
                   f16_u16_to_f32_host(static_cast<uint16_t>(p0 >> 16u));
  const float s1 = f16_u16_to_f32_host(static_cast<uint16_t>(p1 & 0xFFFFu)) +
                   f16_u16_to_f32_host(static_cast<uint16_t>(p1 >> 16u));
  const uint16_t h0 = f32_to_f16_u16_host(s0);
  const uint16_t h1 = f32_to_f16_u16_host(s1);
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
#endif
}

// Packed 2-codeword decode: uses 1 PRMT + 1 HADD2 on CUDA (2x FP16 throughput, 0-ULP identical to scalar __hadd).
template <uint32_t N>
TRELLIS_HD F32x2 stq_decode2_unscaled_f32(uint32_t cw0, uint32_t cw1) {
  const uint32_t packed = stq_decode2_unscaled_h2<N>(cw0, cw1);
#if defined(__CUDA_ARCH__)
  __half2 h2;
  std::memcpy(&h2, &packed, sizeof(uint32_t));
  const float2 f2 = __half22float2(h2);
  return {f2.x, f2.y};
#else
  return {
      f16_u16_to_f32_host(static_cast<uint16_t>(packed & 0xFFFFu)),
      f16_u16_to_f32_host(static_cast<uint16_t>(packed >> 16u)),
  };
#endif
}

// Tail-biting trellis bit positions for 8-weight lane group g in [0..31], N even in [32..96].
TRELLIS_HD constexpr uint32_t stq_end(uint32_t N, uint32_t j) {
  return ((j + 1u) * N) >> 4u;
}
TRELLIS_HD constexpr uint32_t stq_lane_sh(uint32_t N, uint32_t j) {
  return (N >> 1u) - stq_end(N, j);
}

struct U32Pair {
  uint32_t x;
  uint32_t y;
};

// Pure 32-bit funnel shift of (early:high, late:low) right by s in [0..31].
TRELLIS_HD uint32_t stq_funnel32(uint32_t late, uint32_t early, uint32_t s) {
#if defined(__CUDA_ARCH__)
  return __funnelshift_r(late, early, s);
#else
  return (s == 0u) ? late : ((late >> s) | (early << (32u - s)));
#endif
}

// Extract codeword ending at bit offset SH within 64-bit window (x=low/late, y=high/early).
template <uint32_t SH>
TRELLIS_HD uint32_t stq_word_at(U32Pair bits) {
  if constexpr (SH == 0u) {
    return bits.x;
  } else if constexpr (SH <= 16u) {
    return bits.x >> SH;
  } else if constexpr (SH < 32u) {
    return stq_funnel32(bits.x, bits.y, SH);
  } else {
    return bits.y >> (SH - 32u);
  }
}

TRELLIS_HD uint32_t ld_u32_ro(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

// Wave 5B: evict-first streaming load (`ld.global.cs`) for single-use trellis words (same value as ld_u32_ro).
TRELLIS_HD uint32_t ld_u32_cs(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldcs(p);
#else
  return *p;
#endif
}

template <bool CS>
TRELLIS_HD uint32_t ld_u32_sel(const uint32_t* p) {
  if constexpr (CS) {
    return ld_u32_cs(p);
  } else {
    return ld_u32_ro(p);
  }
}

TRELLIS_HD float ld_f16_ro(const uint16_t* p) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(__ldg(p)));
#else
  return f16_u16_to_f32_host(*p);
#endif
}

// Read the 64-bit sliding window ending at lane `g`'s last weight (j=7) for any supported STQ rate N.
template <uint32_t N>
TRELLIS_HD U32Pair stq_lane_read(const uint32_t* words, uint32_t g) {
  constexpr uint32_t W = N >> 1u;
  constexpr uint32_t sh0 = stq_lane_sh(N, 0u);
  if constexpr (N == 64u) {
    return {ld_u32_ro(words + g), ld_u32_ro(words + ((g + 31u) & 31u))};
  } else if constexpr (N == 96u) {
    const uint32_t end = 48u * (g + 1u);
    const uint32_t last = (end - 1u) >> 5u;
    const uint32_t prev = (last == 0u) ? 47u : (last - 1u);
    if ((g & 1u) != 0u) {
      return {ld_u32_ro(words + last), ld_u32_ro(words + prev)};
    } else {
      const uint32_t third = (prev == 0u) ? 47u : (prev - 1u);
      const uint32_t a = ld_u32_ro(words + last);
      const uint32_t b = ld_u32_ro(words + prev);
      const uint32_t c = ld_u32_ro(words + third);
      return {stq_funnel32(a, b, 16u), stq_funnel32(b, c, 16u)};
    }
  } else if constexpr (sh0 + 16u <= 32u) {
    const uint32_t end = W * (g + 1u);
    const uint32_t last = (end - 1u) >> 5u;
    const uint32_t prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint32_t s = (0u - end) & 31u;
    return {stq_funnel32(ld_u32_ro(words + last), ld_u32_ro(words + prev), s), 0u};
  } else {
    constexpr uint32_t low = W & (0u - W);
    constexpr bool need_third = (sh0 + 16u) > (32u + (low < 32u ? low : 32u));
    const uint32_t end = W * (g + 1u);
    const uint32_t last = (end - 1u) >> 5u;
    const uint32_t prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint32_t s = (0u - end) & 31u;
    const uint32_t a = ld_u32_ro(words + last);
    const uint32_t b = ld_u32_ro(words + prev);
    const uint32_t w0 = stq_funnel32(a, b, s);
    if constexpr (need_third) {
      const uint32_t third = (prev == 0u) ? (W - 1u) : (prev - 1u);
      const uint32_t c = ld_u32_ro(words + third);
      return {w0, stq_funnel32(b, c, s)};
    } else {
      return {w0, b >> s};
    }
  }
}

// Loop-invariant lane address descriptor for STQ trellis reads (hoisted outside K-loop).
template <uint32_t N>
struct StqLaneAddr {
  uint32_t off0;
  uint32_t off1;
  uint32_t off2;
  uint32_t s;
  bool odd;
};

template <uint32_t N>
TRELLIS_HD StqLaneAddr<N> make_stq_lane_addr(uint32_t g) {
  constexpr uint32_t W = N >> 1u;
  StqLaneAddr<N> a{0u, 0u, 0u, 0u, false};
  if constexpr (N == 64u) {
    a.off0 = g;
    a.off1 = (g + 31u) & 31u;
  } else if constexpr (N == 96u) {
    const uint32_t end = 48u * (g + 1u);
    a.off0 = (end - 1u) >> 5u;
    a.off1 = (a.off0 == 0u) ? 47u : (a.off0 - 1u);
    a.off2 = (a.off1 == 0u) ? 47u : (a.off1 - 1u);
    a.odd = ((g & 1u) != 0u);
  } else {
    const uint32_t end = W * (g + 1u);
    a.off0 = (end - 1u) >> 5u;
    a.off1 = (a.off0 == 0u) ? (W - 1u) : (a.off0 - 1u);
    a.off2 = (a.off1 == 0u) ? (W - 1u) : (a.off1 - 1u);
    a.s = (0u - end) & 31u;
  }
  return a;
}

template <uint32_t N, bool CS = false>
TRELLIS_HD U32Pair stq_lane_read_hoisted(const uint32_t* words, const StqLaneAddr<N>& a) {
  constexpr uint32_t W = N >> 1u;
  constexpr uint32_t sh0 = stq_lane_sh(N, 0u);
  if constexpr (N == 64u) {
#if defined(__CUDA_ARCH__)
    const uint32_t cur = ld_u32_sel<CS>(words + a.off0);
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, cur, static_cast<int>(a.off1));
    return {cur, prev};
#else
    return {ld_u32_sel<CS>(words + a.off0), ld_u32_sel<CS>(words + a.off1)};
#endif
  } else if constexpr (N == 96u) {
    const uint32_t w0 = ld_u32_sel<CS>(words + a.off0);
    const uint32_t w1 = ld_u32_sel<CS>(words + a.off1);
    if (a.odd) {
      return {w0, w1};
    }
    const uint32_t w2 = ld_u32_sel<CS>(words + a.off2);
    return {stq_funnel32(w0, w1, 16u), stq_funnel32(w1, w2, 16u)};
  } else if constexpr (sh0 + 16u <= 32u) {
    return {stq_funnel32(ld_u32_sel<CS>(words + a.off0), ld_u32_sel<CS>(words + a.off1), a.s), 0u};
  } else {
    constexpr uint32_t low = W & (0u - W);
    constexpr bool need_third = (sh0 + 16u) > (32u + (low < 32u ? low : 32u));
    const uint32_t w0 = ld_u32_sel<CS>(words + a.off0);
    const uint32_t w1 = ld_u32_sel<CS>(words + a.off1);
    const uint32_t hi0 = stq_funnel32(w0, w1, a.s);
    if constexpr (need_third) {
      const uint32_t w2 = ld_u32_sel<CS>(words + a.off2);
      return {hi0, stq_funnel32(w1, w2, a.s)};
    } else {
      return {hi0, w1 >> a.s};
    }
  }
}

// Decode 1 STQ 16x16 tile's 8 lane weights straight into 4 packed FP16x2 registers:
//   r01 = (V[r0,   c0],   V[r0+1, c0]),   r23 = (V[r0+8, c0],   V[r0+9, c0])
//   r45 = (V[r0,   c0+8], V[r0+1, c0+8]), r67 = (V[r0+8, c0+8], V[r0+9, c0+8])
// Matches PTX `mma.m16n8k16.row.col.f32.f16.f16.f32` directly in BOTH orientations:
//   - Orientation A (weights as A = V^T): a = (r01, r45, r23, r67)
//   - Orientation B (weights as B = V):   left n8 b = (r01, r23), right n8 b = (r45, r67)
template <uint32_t N>
TRELLIS_HD void stq_decode_tile_h2(const uint32_t* words, const StqLaneAddr<N>& addr, uint32_t& r01,
                                   uint32_t& r23, uint32_t& r45, uint32_t& r67) {
  const U32Pair bits = stq_lane_read_hoisted<N>(words, addr);
  r01 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 0u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 1u)>(bits));
  r23 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 2u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 3u)>(bits));
  r45 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 4u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 5u)>(bits));
  r67 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 6u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 7u)>(bits));
}

// Exact FP32 -> (hi, lo) IEEE FP16 split: x ≈ fp16(hi) + fp16(lo) (~22-bit mantissa precision).
TRELLIS_HD void f32_split_f16_hilo(float x, uint16_t& hi_u16, uint16_t& lo_u16) {
#if defined(__CUDA_ARCH__)
  const __half h_hi = __float2half_rn(x);
  const float rem = x - __half2float(h_hi);
  const __half h_lo = __float2half_rn(rem);
  hi_u16 = __half_as_ushort(h_hi);
  lo_u16 = __half_as_ushort(h_lo);
#else
  hi_u16 = f32_to_f16_u16_host(x);
  const float rem = x - f16_u16_to_f32_host(hi_u16);
  lo_u16 = f32_to_f16_u16_host(rem);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
TRELLIS_D void mma_m16n8k16_f32_f16(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                    uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Exact CPU warp-level PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` emulator for 0-GPU verification.
TRELLIS_HD void cpu_mma_m16n8k16_warp(const uint32_t a_regs[32][4], const uint32_t b_regs[32][2],
                                      float c_regs[32][4]) {
  float A[16][16] = {};
  float B[16][8] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t tid = lane & 3u;
    const uint32_t k0 = tid * 2u;
    auto lo = [](uint32_t p) { return f16_u16_to_f32_host(static_cast<uint16_t>(p & 0xFFFFu)); };
    auto hi = [](uint32_t p) { return f16_u16_to_f32_host(static_cast<uint16_t>(p >> 16u)); };
    A[gid][k0] = lo(a_regs[lane][0]);
    A[gid][k0 + 1u] = hi(a_regs[lane][0]);
    A[gid + 8u][k0] = lo(a_regs[lane][1]);
    A[gid + 8u][k0 + 1u] = hi(a_regs[lane][1]);
    A[gid][k0 + 8u] = lo(a_regs[lane][2]);
    A[gid][k0 + 9u] = hi(a_regs[lane][2]);
    A[gid + 8u][k0 + 8u] = lo(a_regs[lane][3]);
    A[gid + 8u][k0 + 9u] = hi(a_regs[lane][3]);

    B[k0][gid] = lo(b_regs[lane][0]);
    B[k0 + 1u][gid] = hi(b_regs[lane][0]);
    B[k0 + 8u][gid] = lo(b_regs[lane][1]);
    B[k0 + 9u][gid] = hi(b_regs[lane][1]);
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t tid = lane & 3u;
    const uint32_t n0 = tid * 2u;
    float s0 = c_regs[lane][0], s1 = c_regs[lane][1], s2 = c_regs[lane][2], s3 = c_regs[lane][3];
    for (uint32_t k = 0u; k < 16u; ++k) {
      s0 = std::fma(A[gid][k], B[k][n0], s0);
      s1 = std::fma(A[gid][k], B[k][n0 + 1u], s1);
      s2 = std::fma(A[gid + 8u][k], B[k][n0], s2);
      s3 = std::fma(A[gid + 8u][k], B[k][n0 + 1u], s3);
    }
    c_regs[lane][0] = s0;
    c_regs[lane][1] = s1;
    c_regs[lane][2] = s2;
    c_regs[lane][3] = s3;
  }
}

struct F32x4 {
  float x, y, z, w;
};

#if defined(__CUDACC__)
// In-register 32-lane normalized H128 butterfly (4 elements/lane at +0, +32, +64, +96).
TRELLIS_D F32x4 stq_h128_warp(F32x4 v, uint32_t lane) {
#pragma unroll
  for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v.x, bit);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v.y, bit);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v.z, bit);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v.w, bit);
    const bool lower = (lane & bit) == 0u;
    v.x = lower ? (v.x + p0) : (p0 - v.x);
    v.y = lower ? (v.y + p1) : (p1 - v.y);
    v.z = lower ? (v.z + p2) : (p2 - v.z);
    v.w = lower ? (v.w + p3) : (p3 - v.w);
  }
  const float s0 = v.x + v.y, s1 = v.x - v.y;
  const float s2 = v.z + v.w, s3 = v.z - v.w;
  return {
      (s0 + s2) * INV_SQRT128,
      (s1 + s3) * INV_SQRT128,
      (s0 - s2) * INV_SQRT128,
      (s1 - s3) * INV_SQRT128,
  };
}
#endif

// Exact CPU simulation of the 32-lane warp H128 butterfly (identical op order to `stq_h128_warp`).
TRELLIS_HD void stq_h128_cpu_sim(const float in128[128], float out128[128]) {
  float v[4][32];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    v[0][lane] = in128[lane];
    v[1][lane] = in128[lane + 32u];
    v[2][lane] = in128[lane + 64u];
    v[3][lane] = in128[lane + 96u];
  }
  for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
    float nxt[4][32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t peer = lane ^ bit;
      const bool lower = (lane & bit) == 0u;
      for (int k = 0; k < 4; ++k) {
        nxt[k][lane] = lower ? (v[k][lane] + v[k][peer]) : (v[k][peer] - v[k][lane]);
      }
    }
    std::memcpy(v, nxt, sizeof(v));
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const float s0 = v[0][lane] + v[1][lane];
    const float s1 = v[0][lane] - v[1][lane];
    const float s2 = v[2][lane] + v[3][lane];
    const float s3 = v[2][lane] - v[3][lane];
    out128[lane] = (s0 + s2) * INV_SQRT128;
    out128[lane + 32u] = (s1 + s3) * INV_SQRT128;
    out128[lane + 64u] = (s0 - s2) * INV_SQRT128;
    out128[lane + 96u] = (s1 - s3) * INV_SQRT128;
  }
}

// Accumulate 1 output tile (16 cols) for one lane across one K-tile (16 rows) via packed HADD2.
template <uint32_t N>
TRELLIS_HD void stq_accum_1tile_bits(U32Pair bits, float x0, float x1, float x2, float x3,
                                     float& a0, float& a1, float& a2, float& a3) {
  const F32x2 w01 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 0u)>(bits),
                                                stq_word_at<stq_lane_sh(N, 1u)>(bits));
  const F32x2 w23 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 2u)>(bits),
                                                stq_word_at<stq_lane_sh(N, 3u)>(bits));
  const F32x2 w45 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 4u)>(bits),
                                                stq_word_at<stq_lane_sh(N, 5u)>(bits));
  const F32x2 w67 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 6u)>(bits),
                                                stq_word_at<stq_lane_sh(N, 7u)>(bits));
  a0 = fmaf(x0, w01.x, fmaf(x2, w23.x, a0));
  a1 = fmaf(x1, w01.y, fmaf(x3, w23.y, a1));
  a2 = fmaf(x0, w45.x, fmaf(x2, w67.x, a2));
  a3 = fmaf(x1, w45.y, fmaf(x3, w67.y, a3));
}

template <uint32_t N>
TRELLIS_HD void stq_accum_1tile_lane(const uint32_t* tile_words, uint32_t lane, float x0, float x1,
                                     float x2, float x3, float& a0, float& a1, float& a2,
                                     float& a3) {
  stq_accum_1tile_bits<N>(stq_lane_read<N>(tile_words, lane), x0, x1, x2, x3, a0, a1, a2, a3);
}

// 2-k-tile unrolled software-prefetched accumulation: issues BOTH tiles' trellis loads first (2x MLP!).
template <uint32_t N>
TRELLIS_HD void stq_accum_2tile_lane_hoisted(const uint32_t* wp0, size_t row_stride_w,
                                             const StqLaneAddr<N>& addr, float x0_a, float x1_a,
                                             float x2_a, float x3_a, float x0_b, float x1_b,
                                             float x2_b, float x3_b, float& a0, float& a1,
                                             float& a2, float& a3) {
  const U32Pair bits0 = stq_lane_read_hoisted<N>(wp0, addr);
  const U32Pair bits1 = stq_lane_read_hoisted<N>(wp0 + row_stride_w, addr);
  stq_accum_1tile_bits<N>(bits0, x0_a, x1_a, x2_a, x3_a, a0, a1, a2, a3);
  stq_accum_1tile_bits<N>(bits1, x0_b, x1_b, x2_b, x3_b, a0, a1, a2, a3);
}

// Wave 5B: identical arithmetic to `stq_accum_2tile_lane_hoisted`, trellis words via `ld.global.cs`.
template <uint32_t N>
TRELLIS_HD void stq_accum_2tile_lane_hoisted_cs(const uint32_t* wp0, size_t row_stride_w,
                                                const StqLaneAddr<N>& addr, float x0_a, float x1_a,
                                                float x2_a, float x3_a, float x0_b, float x1_b,
                                                float x2_b, float x3_b, float& a0, float& a1,
                                                float& a2, float& a3) {
  const U32Pair bits0 = stq_lane_read_hoisted<N, true>(wp0, addr);
  const U32Pair bits1 = stq_lane_read_hoisted<N, true>(wp0 + row_stride_w, addr);
  stq_accum_1tile_bits<N>(bits0, x0_a, x1_a, x2_a, x3_a, a0, a1, a2, a3);
  stq_accum_1tile_bits<N>(bits1, x0_b, x1_b, x2_b, x3_b, a0, a1, a2, a3);
}

#if defined(__CUDACC__)
// Shared warp/BF16/tile-reduction device helpers for trellis-w15 GEMV & prefill kernels.
TRELLIS_D float warp_sum_trellis(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

TRELLIS_D float bf16_round_f32_trellis(float f) {
  // IEEE round-to-nearest-even FP32 -> BF16 -> FP32 (bit-exact, no extra headers needed)
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u) return f;  // NaN/Inf
  const uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  u &= 0xFFFF0000u;
  return __uint_as_float(u);
}

// Warp-level 4-lane reduction of 1 output tile (16 cols) -> s_out[warp_id * 16 + ...]
TRELLIS_D void warp_reduce_1tile_to_smem(float a0, float a1, float a2, float a3, uint32_t warp_id,
                                         uint32_t lane, float* __restrict__ s_out) {
  float c0 = a0 + a1;
  float c1 = a2 + a3;
  c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 1u);
  c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 1u);
  c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 2u);
  c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 2u);
  if ((lane & 3u) == 0u) {
    const uint32_t pcol = lane >> 2u;
    const uint32_t wcol = warp_id * 16u;
    s_out[wcol + pcol] = c0 * 4096.0f;
    s_out[wcol + pcol + 8u] = c1 * 4096.0f;
  }
}
#endif

}  // namespace trellis
