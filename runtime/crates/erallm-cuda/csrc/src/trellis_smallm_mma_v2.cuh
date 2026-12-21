// TRELLIS small-M (M <= 8) verify STQ-MMA v2 (CUDA Wave 3, opt-in via ERALLM_CUDA_SMALLM_V2, default 0).
// Host-testable: planning + numerics helpers compile under plain g++ for the CPU parity tests
// (`tests/test_smallm_v2_mtp_ref.h`); device building blocks and launchers are nvcc-only.
//
// Launcher paths (`Ws::mode`, resolved once per engine by `trellis_smallm_path`; no runtime fallback):
//   0 = v1 baseline `trellis_smallm_mma.cu` (zero extra VRAM).
//   1 = adaptive split-K, 2-plane FP16 (hi, lo * 2^11) activations, 17.4 KiB static smem.
//   2 = adaptive split-K, 1-plane FP16 activations: half the LDS and MMA count of mode 1, 9.4 KiB smem.
//       Never used for verification logits (`head_verify_mode` maps the lm_head to mode 1).
// Every path needs an sm80+ GPU and sm80+ images of the kernels it launches (the v1 kernel also serves
// the non-FRT1 MTP draft head). Otherwise `trellis_smallm_path` prints one diagnostic and returns
// cudaErrorUnsupportedPtxVersion: no v2 -> v1 or per-row GEMV downgrade exists.
//
// Numerical contract (finite inputs, Tensor-Core MMA only, no scalar path in the hot loop):
//  - Values are normalized extended-exponent floats (v, e): v * 2^e with |v| in [1, 2) and e an exact
//    integer in FP32, (0, -inf) for zero, (NaN, NaN) for non-finite (inf * 0 included). Input: per lane
//    `xf_mul_f32(x, suh)` (exact exponent, one FP32 mantissa rounding), then the shared 7-stage H128
//    butterfly on (v, e) pairs (`xf_bfly` + `xf_h128_tail`; device `stq_h128_warp_xf`, CPU
//    `xf_h128_cpu_sim`) with `xf_fold` adds: no shared exponent before H128, no add over- or
//    underflows. Each add still rounds to a 24-bit FP32 mantissa ([2^32, 1, -2^32] loses the 1).
//  - Each (token, 16-row K-tile) is scaled by its OWN max exponent (`tile_scale_exp`): the tile max
//    maps to [2^14, 2^15) in FP16 operand units.
//    Range (FP32 side): no FP16 operand overflows, and 16 products with |w| <= 65504 stay < 2^35, so a
//    k16 MMA partial never overflows FP32; partials, split-K partials and the accumulator carry their
//    exponent separately as (v, e), so they never over- or underflow for finite inputs.
//    Accuracy (FP16 operand side, per tile, NOT range-free): operands of entries far below the tile
//    max do underflow FP16 (a mode 2 operand of 2^-30 units rounds to 0). Bounds, operand units:
//      mode 1: |error| <= 2^-22 relative (~21-bit mantissa) for operands >= 2^-3, i.e. within
//              CONTRACT_BINADES_HILO = 17 binades of the tile max, whether or not the MMA flushes FP16
//              subnormals (derivation at `LO_LIFT`);
//      mode 2: FP16 rounding (11-bit mantissa, 2^-11 relative) for operands >= 2^-14, i.e. within
//              CONTRACT_BINADES_SINGLE = 28 binades (FP16 normal range).
//    Deeper entries only keep an absolute operand error <= 2^-25 units (2^-39 of the tile max) when
//    FP16 subnormals are honored, < 2^-14 units (2^-28 of the tile max) if the MMA flushes them.
//    An entry far below its tile max is NOT kept to per-entry relative precision (by design: no
//    scalar fallback). One k16 MMA per plane forms fresh FP32 partials (mode 1: hi + lo * 2^-11),
//    folded with the tile exponent into the (v, e) accumulator by `xf_fold`.
//  - Tokens never share a scale, flag or branch: token t's output bits depend only on token t's
//    inputs (cross-token prefix invariance for any batch composition, M = 1..8).
//  - Output: the xf H128 on the 128 (v, e) entries of a token row, then v * svh * 2^(e + 12) exactly in
//    FP64 with one final FP32 rounding (`out_value`).
// Split-K reduction is deterministic and CUDA-Graph safe: every split stores its (v, e) partials to
// `ws`, fences, and bumps `ctrs[group]`; the CTA that observes `split_k - 1` folds splits
// 0..split_k-1 in fixed ascending order, applies output H128 + scales, and resets the counter.
#pragma once

#if defined(__CUDACC__)
// clang-format off
#include "erallm_internal.h"
// clang-format on
#endif
// clang-format off
#include "trellis_gemv_core.cuh"
#include "trellis_mma_prefill_v2.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
// clang-format on

namespace trellis {
namespace smv2 {

constexpr int MODE_OFF = 0;
constexpr int MODE_HILO = 1;
constexpr int MODE_SINGLE = 2;

constexpr uint32_t CHUNK_HBLK = 4u;              // 4 x H128 blocks per staged chunk
constexpr uint32_t CHUNK_K = CHUNK_HBLK * 128u;  // 512 K-elements
// x row stride: 520 u16 = 260 words = 4 banks per row, so the B-fragment LDS.32 at word
// row * 260 + tkl * 8 + (lane & 3) (row = lane >> 2) covers banks 4 * row + (lane & 3): all 32 distinct
// (`x_lds_word`). 516 (258 words) put lanes 2 and 4 (words 2, 258) on the same bank.
constexpr uint32_t STRIDE_U16 = CHUNK_K + 8u;
constexpr uint32_t M_TILE = 8u;                      // tokens per mma n8 column tile
constexpr uint32_t BLK_COLS = 128u;                  // output cols per CTA (8 warps x 16)
constexpr uint32_t PART_FLOATS = M_TILE * BLK_COLS;  // one split partial per (group, split)
constexpr uint32_t PART_STRIDE = 2u * PART_FLOATS;   // (v, e) partials per (group, split)
// smem `out.v` / `out.e` row stride: 132 floats = 4 banks per token row, so the C-fragment scatter
// (token (lane & 3) * 2 + {0, 1}, col warp * 16 + (lane >> 2) + {0, 8}) hits 32 distinct banks
// (`out_word`); stride 128 mapped the 4 token rows to one bank (4-way). Global partials keep 128.
constexpr uint32_t OUT_STRIDE = BLK_COLS + 4u;
constexpr uint32_t MAX_SPLIT_K = 8u;
constexpr uint32_t TARGET_CTAS = 128u;          // one wave on a 128-SM RTX 4090
constexpr uint32_t TILE_K = 16u;                // K rows per mma k16 step (one tile exponent)
constexpr uint32_t HBLK_TILES = 128u / TILE_K;  // 8 K-tiles per H128 block
constexpr uint32_t CHUNK_TILES = CHUNK_HBLK * HBLK_TILES;
// FP16 operand target: a K-tile's largest normalized |v| in [1, 2) maps to [2^14, 2^15) < 65504 (FP16
// max); 16 products with |w| <= 65504 stay < 2^35, far below FP32 overflow.
constexpr int OPERAND_BIAS = 14;
// Mode 1 lo plane lift: lo = fp16((op - hi) * 2^11); its MMA partial is scaled back by 2^-11. For an
// operand op in [2^k, 2^(k+1)), k >= -3: hi is FP16-normal, |op - hi| <= 2^(k-11) and the lifted residual
// is <= 2^k, but it can still be FP16-subnormal (op = 2^-3 + 2^-26 -> lifted 2^-15). Bounds on |op - hi -
// lo * 2^-11|: <= 2^(k-23) (2^-23 relative) when lo is normal; 0 when lo is subnormal and honored; when the
// MMA flushes a subnormal lo, the lost residual is < 2^-14 * 2^-11 = 2^-25 absolute, < 2^-22 relative
// for op >= 2^-3. Hence the mode 1 contract: <= 2^-22 relative within 17 binades, FTZ or not.
constexpr float LO_LIFT = 2048.0f;
constexpr float LO_UNLIFT = 1.0f / 2048.0f;
// Finite-range contract depth (binades below the tile max, see header; documentation + tests only, no
// runtime check): mode 1 operands stay >= 2^-3, so hi is FP16-normal and a flushed (subnormal) lifted
// residual loses < 2^-22 relative; mode 2 operands stay >= 2^-14 (FP16 normal).
constexpr int CONTRACT_BINADES_HILO = 17;
constexpr int CONTRACT_BINADES_SINGLE = 28;
constexpr int OUT_SCALE_EXP = 12;  // the STQ x4096 output scale
constexpr size_t WS_FLOATS = static_cast<size_t>(1u)
                             << 22u;  // 16 MiB (v, e) partials (opt-in only)
constexpr size_t CTR_SLOTS = static_cast<size_t>(1u) << 14u;  // 64 KiB arrival counters

// FP16 activation planes staged per chunk: (hi, lo) for mode 1, a single plane for mode 2.
TRELLIS_HD constexpr uint32_t planes(int mode) {
  return (mode == MODE_HILO) ? 2u : 1u;
}

// `sc` row stride (tokens per K-tile row padded 8 -> 9): gcd(9, 32) = 1, so the inactive-warp column
// store sc[hbi * 8 + lane][warp] (lane < 8) and the active-warp stores hit distinct banks.
constexpr uint32_t SC_STRIDE = M_TILE + 1u;

// Static smem bytes per CTA: union{x[planes][8][520] u16, (v, e)[8][132] f32} + sc[32][9] + last-CTA
// flag.
TRELLIS_HD constexpr uint32_t smem_bytes(int mode) {
  const uint32_t x = planes(mode) * M_TILE * STRIDE_U16 * 2u;
  const uint32_t out = 2u * M_TILE * OUT_STRIDE * 4u;
  return ((x > out) ? x : out) + CHUNK_TILES * SC_STRIDE * 4u + 4u;
}
static_assert(smem_bytes(MODE_HILO) <= 48u * 1024u, "mode 1 static smem must stay <= 48 KiB");
static_assert(smem_bytes(MODE_SINGLE) < 9700u, "mode 2 static smem must stay ~9.4 KiB");

// 32-bit word offsets (from the plane / array base) of the bank-sensitive smem accesses, shared by the
// kernels and the CPU bank-map test: B-fragment LDS.32 of `lane` for K-tile `tkl` (half = 0: k0, 1: k0 + 8)
// and the (v, e) output slot of (token, col).
TRELLIS_HD constexpr uint32_t x_lds_word(uint32_t lane, uint32_t tkl, uint32_t half) {
  return ((lane >> 2u) * STRIDE_U16 + tkl * TILE_K + (lane & 3u) * 2u + half * 8u) >> 1u;
}
TRELLIS_HD constexpr uint32_t out_word(uint32_t tok, uint32_t col) {
  return tok * OUT_STRIDE + col;
}

TRELLIS_HD constexpr uint32_t num_chunks(uint32_t K) {
  return ((K >> 7u) + CHUNK_HBLK - 1u) / CHUNK_HBLK;
}
TRELLIS_HD constexpr uint32_t chunks_per_split(uint32_t K, uint32_t split_k) {
  return (split_k <= 1u) ? num_chunks(K) : (num_chunks(K) + split_k - 1u) / split_k;
}
// Shrink `split_k` until every split owns >= 1 chunk (ceil-partitioned, no empty trailing split).
TRELLIS_HD constexpr uint32_t normalize_split_k(uint32_t K, uint32_t split_k) {
  const uint32_t nch = num_chunks(K);
  if (split_k <= 1u || nch <= 1u) return 1u;
  const uint32_t sk = (split_k < nch) ? split_k : nch;
  const uint32_t cps = (nch + sk - 1u) / sk;
  return (nch + cps - 1u) / cps;
}

// Smallest split count reaching TARGET_CTAS CTAs, capped by `max_sk` and by one full 512-col
// chunk per split (K / 512); 1 whenever the N-blocks alone already fill the GPU.
TRELLIS_HD constexpr uint32_t recommended_smallm_split_k(uint32_t total_n_blks, uint32_t K,
                                                         uint32_t max_sk = MAX_SPLIT_K) {
  if (total_n_blks == 0u || total_n_blks >= TARGET_CTAS) return 1u;
  const uint32_t full = K / CHUNK_K;
  uint32_t sk = (TARGET_CTAS + total_n_blks - 1u) / total_n_blks;
  if (sk > full) sk = full;
  if (sk > max_sk) sk = max_sk;
  return normalize_split_k(K, (sk == 0u) ? 1u : sk);
}

// Cap `split_k` by the allocated opt-in scratch: `groups * split_k * PART_STRIDE` partial floats and
// one counter per group. Without scratch (mode 0 / unallocated) every launch runs at split_k = 1.
TRELLIS_HD constexpr uint32_t clamp_split_k_to_scratch(uint32_t K, uint32_t split_k, size_t groups,
                                                       size_t ws_floats, size_t ctr_slots) {
  if (split_k <= 1u || groups == 0u || groups > ctr_slots) return 1u;
  uint32_t sk = split_k;
  while (sk > 1u && groups * sk * PART_STRIDE > ws_floats) --sk;
  return normalize_split_k(K, sk);
}

// Exponent-domain helpers. An exponent e is an exact integer stored in FP32; -inf marks a zero value /
// all-zero tile / inactive row (scale 0) and NaN a non-finite value (non-finite x or suh, inf * 0).
constexpr float EXP_ZERO = -std::numeric_limits<float>::infinity();
// Shift floor for `scale_to`: any finite FP32 value times 2^-400 is 0, and int math never overflows.
constexpr int SHIFT_FLOOR = -400;
// `xf_fold` drops an addend 2^-31 or more below the other (|v| in [1, 2)): it cannot change the FP32 sum.
constexpr int XF_GAP = 30;
TRELLIS_HD bool exp_is_nan(float e) {
  return e != e;
}
TRELLIS_HD bool finite_f32(float v) {
  return fabsf(v) <= FLT_MAX;
}  // false for NaN and +-inf

// Normalized extended-exponent product x * suh: (NaN, NaN) if either factor is non-finite (inf * 0
// included), (0, -inf) for an exact zero product, else v = mant(x) * mant(suh) (both in [1, 2), one FP32
// rounding) renormalized to [1, 2) and e = ilogb(x) + ilogb(suh) (+1): exact for subnormal x as well.
TRELLIS_HD void xf_mul_f32(float x, float suh, float& v, float& e) {
  if (!finite_f32(x) || !finite_f32(suh)) {
    v = NAN;
    e = NAN;
    return;
  }
  if (x == 0.0f || suh == 0.0f) {
    v = 0.0f;
    e = EXP_ZERO;
    return;
  }
  const int ex = ilogbf(x);
  const int es = ilogbf(suh);
  const float m = ldexpf(x, -ex) * ldexpf(suh, -es);  // [1, 4]
  const int k = ilogbf(m);
  v = ldexpf(m, -k);
  e = static_cast<float>(ex + es + k);
}
// Max of two scale exponents that propagates NaN (fmaxf would drop it).
TRELLIS_HD float exp_max(float a, float b) {
  if (exp_is_nan(a) || exp_is_nan(b)) return NAN;
  return (a > b) ? a : b;
}
// v * 2^(e - e_ref) for e <= e_ref, applied to v directly (one ldexpf, never a separately formed
// 2^gap); 0 for a zero entry / zero v, NaN propagates.
TRELLIS_HD float scale_to(float v, float e, float e_ref) {
  if (exp_is_nan(e) || exp_is_nan(e_ref)) return NAN;
  if (e == EXP_ZERO || v == 0.0f) return 0.0f;
  const float d = e - e_ref;  // exact: both are integers of magnitude < 2^24
  return ldexpf(v, (d < static_cast<float>(SHIFT_FLOOR)) ? SHIFT_FLOOR : static_cast<int>(d));
}

// Fold the partial p * 2^ep into the normalized extended-exponent accumulator (v, e): |v| in [1, 2) and
// e = its true exponent, (0, -inf) when empty, (NaN, NaN) once anything non-finite was folded. The
// partial is normalized first (pm in [1, 2), pe = ep + ilogb(p)), so a zero partial is a no-op whatever
// its nominal ep, and an exact cancellation resets to (0, -inf) instead of keeping a stale exponent.
// The smaller addend is shifted by d = e_small - e_big in [-30, 0] (one exact-range ldexpf, never a
// subnormal); below that it cannot change the FP32 sum and is dropped.
TRELLIS_HD void xf_fold(float& v, float& e, float p, float ep) {
  if (exp_is_nan(e) || exp_is_nan(ep) || !finite_f32(p)) {
    v = NAN;
    e = NAN;
    return;
  }
  if (p == 0.0f || ep == EXP_ZERO) return;
  const int pv = ilogbf(p);
  const float pm = ldexpf(p, -pv);
  const int pe = static_cast<int>(ep) + pv;
  if (v == 0.0f) {
    v = pm;
    e = static_cast<float>(pe);
    return;
  }
  const int ea = static_cast<int>(e);
  const bool p_big = pe > ea;
  const int be = p_big ? pe : ea;
  const int d = (p_big ? ea : pe) - be;
  const float big = p_big ? pm : v;
  const float sum = (d >= -XF_GAP) ? big + ldexpf(p_big ? v : pm, d) : big;
  if (sum == 0.0f) {
    v = 0.0f;
    e = EXP_ZERO;
    return;
  }
  const int sv = ilogbf(sum);
  v = ldexpf(sum, -sv);
  e = static_cast<float>(be + sv);
}

// Shared xf H128 butterfly (device `stq_h128_warp_xf`, CPU `xf_h128_cpu_sim`). Element j = lane + 32 q
// sits in lane `lane`, slot q; stages 1..16 cross lanes (`xf_bfly`), stages 32 / 64 stay in-lane
// (`xf_h128_tail`), with the op order of `stq_h128_warp`. Every add is `xf_fold`, the FP32-rounded sum
// with an unbounded exponent, so the result equals `stq_h128_warp` bit for bit wherever FP32 neither
// over- nor underflows, and exact cancellations give (0, -inf). The normalized (v, e) form removes
// shared-exponent over- / underflow across scales only: each sequential butterfly add still rounds to a
// 24-bit FP32 mantissa, so [2^32, 1, -2^32] loses the 1 exactly as in plain FP32 arithmetic.
// One lane stage: lower lane (self + peer), upper lane (peer - self); -x flips the sign of v only.
TRELLIS_HD void xf_bfly(float& v, float& e, float pv, float pe, bool lower) {
  if (lower) {
    xf_fold(v, e, pv, pe);
    return;
  }
  const float nv = -v;
  const float ne = e;
  v = pv;
  e = pe;
  xf_fold(v, e, nv, ne);
}
// (a, b) -> (a + b, a - b).
TRELLIS_HD void xf_pm(float& av, float& ae, float& bv, float& be) {
  float dv = av, de = ae;
  xf_fold(av, ae, bv, be);
  xf_fold(dv, de, -bv, be);
  bv = dv;
  be = de;
}
// x INV_SQRT128 (one FP32 rounding of the mantissa, |v * c| in [0.088, 0.177) is normal), renormalized.
TRELLIS_HD void xf_scale_inv_sqrt128(float& v, float& e) {
  if (v == 0.0f || exp_is_nan(e)) return;
  const float p = v * INV_SQRT128;
  const int k = ilogbf(p);
  v = ldexpf(p, -k);
  e += static_cast<float>(k);
}
// In-lane stages 32 / 64 + the 1/sqrt(128) scale: slots (s0 + s2, s1 + s3, s0 - s2, s1 - s3) with
// s0 / s1 = slot0 +- slot1 and s2 / s3 = slot2 +- slot3 (the `stq_h128_warp` output order).
TRELLIS_HD void xf_h128_tail(float (&v)[4], float (&e)[4]) {
  xf_pm(v[0], e[0], v[1], e[1]);
  xf_pm(v[2], e[2], v[3], e[3]);
  xf_pm(v[0], e[0], v[2], e[2]);
  xf_pm(v[1], e[1], v[3], e[3]);
  xf_scale_inv_sqrt128(v[0], e[0]);
  xf_scale_inv_sqrt128(v[1], e[1]);
  xf_scale_inv_sqrt128(v[2], e[2]);
  xf_scale_inv_sqrt128(v[3], e[3]);
}
// CPU mirror of `stq_h128_warp_xf` on 128 (v, e) pairs in place (identical per-lane op order).
TRELLIS_HD void xf_h128_cpu_sim(float (&v)[128], float (&e)[128]) {
  float lv[32][4], le[32][4], nv[32][4], ne[32][4];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    for (uint32_t q = 0u; q < 4u; ++q) {
      lv[lane][q] = v[lane + 32u * q];
      le[lane][q] = e[lane + 32u * q];
    }
  }
  for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t peer = lane ^ bit;
      for (uint32_t q = 0u; q < 4u; ++q) {
        nv[lane][q] = lv[lane][q];
        ne[lane][q] = le[lane][q];
        xf_bfly(nv[lane][q], ne[lane][q], lv[peer][q], le[peer][q], (lane & bit) == 0u);
      }
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      for (uint32_t q = 0u; q < 4u; ++q) {
        lv[lane][q] = nv[lane][q];
        le[lane][q] = ne[lane][q];
      }
    }
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    xf_h128_tail(lv[lane], le[lane]);
    for (uint32_t q = 0u; q < 4u; ++q) {
      v[lane + 32u * q] = lv[lane][q];
      e[lane + 32u * q] = le[lane][q];
    }
  }
}

// K-tile scale exponent from e_max = `exp_max` over the tile's 16 H128 outputs: NaN for a non-finite
// tile, -inf for an all-zero tile, else e_max - OPERAND_BIAS, so the operand `scale_to(v, e, sc)` of the
// largest entry lies in [2^14, 2^15) and v * 2^e = operand * 2^sc.
TRELLIS_HD float tile_scale_exp(float e_max) {
  if (exp_is_nan(e_max)) return NAN;
  if (e_max == EXP_ZERO) return EXP_ZERO;
  return e_max - static_cast<float>(OPERAND_BIAS);
}

// Mode 1 operand split: hi = fp16(op), lo = fp16((op - hi) * 2^11) (the lift is exact: op - hi is exact
// in FP32 and a power-of-two scale of a value <= 2^14 never overflows FP32 or FP16).
TRELLIS_HD void split_hilo_lift(float op, uint16_t& hi_u16, uint16_t& lo_u16) {
#if defined(__CUDA_ARCH__)
  const __half h_hi = __float2half_rn(op);
  hi_u16 = __half_as_ushort(h_hi);
  lo_u16 = __half_as_ushort(__float2half_rn((op - __half2float(h_hi)) * LO_LIFT));
#else
  hi_u16 = f32_to_f16_u16_host(op);
  lo_u16 = f32_to_f16_u16_host((op - f16_u16_to_f32_host(hi_u16)) * LO_LIFT);
#endif
}

// Exact 2^k in FP64 (k clamped to the normal range [-1022, 1023]).
TRELLIS_HD double pow2_f64(int k) {
  const int kc = (k < -1022) ? -1022 : ((k > 1023) ? 1023 : k);
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(kc + 1023) << 52);
#else
  return std::ldexp(1.0, kc);
#endif
}

// Output value of one xf H128 output (h, e_ref) (|h| in [1, 2) or 0): y = h * svh * 2^(e_ref + 12).
// h * svh is exact in FP64 (24 + 11 significant bits), the power-of-two scale is exact (|e_ref| < 600 for
// any finite input stays inside FP64's range), so the FP32 cast is the only rounding.
TRELLIS_HD float out_value(float h, float svh, float e_ref) {
  if (exp_is_nan(e_ref)) return NAN;
  if (e_ref == EXP_ZERO || !finite_f32(svh) || svh == 0.0f) return h * svh;
  const double prod = static_cast<double>(h) * static_cast<double>(svh);
  return static_cast<float>(prod * pow2_f64(static_cast<int>(e_ref) + OUT_SCALE_EXP));
}

TRELLIS_HD constexpr bool is_v2_mode(int mode) {
  return mode == MODE_HILO || mode == MODE_SINGLE;
}

// Launcher path from the env mode (1 | 2 = v2, any other value = v1) and the independent v1 / v2 image
// capability probes. Required: the verify kernel image (v1 for MODE_OFF, v2 for 1 | 2) and the v1 image,
// which also runs the non-FRT1 MTP draft head. Returns false when either lacks sm80 MMA (`out_path`
// untouched): the host fails fast, it never downgrades v2 -> v1 or to a per-row GEMV.
TRELLIS_HD bool resolve_smallm_path(int env_mode, bool v1_mma_ok, bool v2_mma_ok, int& out_path) {
  const int path = is_v2_mode(env_mode) ? env_mode : MODE_OFF;
  if (!v1_mma_ok || (path != MODE_OFF && !v2_mma_ok)) return false;
  out_path = path;
  return true;
}

// Probe order of `trellis_smallm_path` (host-only, CPU-tested with mocked probes). The mandatory v1 image
// goes first and a clean "no sm80 MMA" v1 result is final (PATH_UNSUPPORTED) before any v2 query, so a v2
// query error can never mask the v1 incompatibility. Each probe (`pv2::probe_sm80_mma_impl`) checks the
// device major (< 8 -> unsupported) before any kernel-image query. Returns 0 (out_path set),
// PATH_UNSUPPORTED, or the first non-zero query error; `v2_probed` tells whether the v2 probe ran.
constexpr int PATH_UNSUPPORTED = -1;
template <typename ProbeV1, typename ProbeV2>
inline int smallm_path_probe(int env_mode, ProbeV1 probe_v1, ProbeV2 probe_v2, bool& v1_ok,
                             bool& v2_ok, bool& v2_probed, int& out_path) {
  v1_ok = false;
  v2_ok = false;
  v2_probed = false;
  int err = probe_v1(&v1_ok);
  if (err != 0) return err;
  if (!v1_ok) return PATH_UNSUPPORTED;
  if (is_v2_mode(env_mode)) {
    v2_probed = true;
    err = probe_v2(&v2_ok);
    if (err != 0) return err;
  }
  return resolve_smallm_path(env_mode, v1_ok, v2_ok, out_path) ? 0 : PATH_UNSUPPORTED;
}

// Verification lm_head mode: single-plane FP16 (mode 2) could flip a greedy argmax, so the head keeps
// the 2-plane hi/lo mode 1 (~21-bit operands, see header); every other path is unchanged.
TRELLIS_HD constexpr int head_verify_mode(int path) {
  return (path == MODE_SINGLE) ? MODE_HILO : path;
}

// Opt-in scratch sizes allocated by the engine (ADR-0003 Gate 5: 0 elements, hence no cudaMalloc,
// for mode 0 / any non-v2 value).
TRELLIS_HD constexpr size_t ws_floats_for_mode(int mode) {
  return is_v2_mode(mode) ? WS_FLOATS : 0u;
}
TRELLIS_HD constexpr size_t ctr_slots_for_mode(int mode) {
  return is_v2_mode(mode) ? CTR_SLOTS : 0u;
}

// Opt-in scratch handed to every v2 launcher; `mode == MODE_OFF` forwards to the v1 launcher, any
// value other than 0 | 1 | 2 is rejected (cudaErrorInvalidValue).
struct Ws {
  int mode = MODE_OFF;
  float* ws = nullptr;
  uint32_t* ctrs = nullptr;
  size_t ws_floats = 0u;
  size_t ctr_slots = 0u;
};

TRELLIS_HD constexpr uint32_t plan_split_k(const Ws& w, uint32_t est_n_blks, size_t groups,
                                           uint32_t K) {
  return (w.ws == nullptr || w.ctrs == nullptr)
             ? 1u
             : clamp_split_k_to_scratch(K, recommended_smallm_split_k(est_n_blks, K), groups,
                                        w.ws_floats, w.ctr_slots);
}

}  // namespace smv2

#if defined(__CUDACC__)
// `trellis_smallm_path(env_mode, out_path)`: launcher path for the current device. `env_mode` is the calling
// engine's `kernel_env.smallm_v2`, passed explicitly: no env read and no function-local env cache here.
// ERALLM_CUDA_SMALLM_V2 is withdrawn: engine init (`w6env::env_check_withdrawn`) rejects every value but
// unset / "" / "0", so engines always pass MODE_OFF. A null `out_path` or an `env_mode` outside
// MODE_OFF..MODE_SINGLE returns cudaErrorInvalidValue before any CUDA call. The v1 and v2 kernel images
// are probed by `smv2::smallm_path_probe` (`pv2::probe_sm80_mma_impl`: cc_major >= 8 checked first, then
// ptxVersion >= 80 AND binaryVersion >= 80), v1 first: a v1 failure is final before v2 is queried.
// Unsupported: one stderr diagnostic and cudaErrorUnsupportedPtxVersion (no fallback). Init-time host
// queries only (no allocation); query errors propagate uncleared and never poison the per-device caches.
// The non-FRT1 MTP draft lm_head always runs MODE_OFF (v1), whose image this call has verified.
cudaError_t trellis_smallm_path(int env_mode, int* out_path);
// 0-GPU self-test for the linked CPU tests: calls every small-M launcher with arguments that must be
// rejected (m_stride 9, bad descriptor / pointers) and returns how many did NOT return
// cudaErrorInvalidValue. Every case fails validation before any CUDA call or launch.
int smallm_reject_selftest_0gpu();
// Address of the v1 dense small-M MMA kernel (`trellis_smallm_mma.cu`) for image capability probing.
const void* trellis_smallm_v1_kernel_ptr();

// v2 launchers: identical contracts to the v1 launchers in `erallm_internal.h` plus the opt-in
// scratch `w`; `w.mode == 0` forwards to v1 unchanged, an invalid mode returns cudaErrorInvalidValue.
cudaError_t launch_trellis_dense_smallm_v2(const smv2::Ws& w, int rate_n, const float* x_m,
                                           const uint32_t* trellis_u32, const uint16_t* suh_f16,
                                           const uint16_t* svh_f16, float* y_out_m, uint32_t M,
                                           uint32_t K, uint32_t N, cudaStream_t stream);

cudaError_t launch_trellis_batched_dense_smallm_v2(const smv2::Ws& w, int rate_n, const float* x_m,
                                                   const BatchedDenseDesc& desc, uint32_t M,
                                                   uint32_t K, cudaStream_t stream);

cudaError_t launch_trellis_moe_smallm_v2(
    const smv2::Ws& w, const float* xm_f, const int32_t* topk_ids_m, const float* topk_wts_m,
    const int32_t* gate_rates, const int64_t* gate_tr_p, const int64_t* gate_suh_p,
    const int64_t* gate_svh_p, const int32_t* up_rates, const int64_t* up_tr_p,
    const int64_t* up_suh_p, const int64_t* up_svh_p, const int32_t* down_rates,
    const int64_t* down_tr_p, const int64_t* down_suh_p, const int64_t* down_svh_p,
    uint32_t* d_u_count, int32_t* u_eids, uint32_t* u_tok_mask, float* u_tok_wt,
    int32_t* u_tok_slot, float* y_gate_u, float* y_up_u, float* down_x_u, float* y_dn_slots,
    float* moe_out_m, uint32_t M, uint32_t D, uint32_t I, uint32_t ne, uint32_t topk_total,
    uint32_t m_stride, uint32_t max_u, cudaStream_t stream);
#endif  // __CUDACC__

}  // namespace trellis
