// TRELLIS STQ-MMA Prefill v2 shared layout + PTX helpers (Wave 2B, default Auto on SM80+).
// Host-testable: every layout/address function compiles under plain g++ (CPU parity tests),
// while `cp.async` / `ldmatrix` / `mma.f16` PTX wrappers are device-only and guarded for
// `__CUDA_ARCH__ >= 800` (SM75 builds get `__trap()` bodies; host dispatch never launches them).
//
// Tile geometry: TILE_M=64 rows x TILE_N=128 cols x TILE_K=32 per cp.async stage, 3 stages,
// 256 threads (8 warps x 16 cols). Per stage: A = 64x32 FP16 (4 KiB, XOR-swizzled 16B chunks),
// B = 2 K-tiles x 8 N-tiles x W u32 trellis words (W = RATE_N/2, <= 3 KiB at RATE_N=96).
//
// FP16-acc numerics (mode 2): every trellis-w15 rate masks the decoded halves to exponent field
// <= 3, so |w_unscaled| < 2^-10 (`stq_unscaled_abs_bound`). One K=32 stage is bounded by
// 32 * 65504 * 2^-10 = 2047 < 65504 for ANY finite FP16 A, so the FP16 accumulator cannot
// overflow before the per-stage FP32 fold. Row scaling makes A scale-invariant for every row with
// ||x||_2 above the sc floor (1e-6 -> ||x|| > 1.81e-4 at K=2048); below it (e.g. ||x|| ~ 1e-7)
// partial sums enter FP16 subnormals: relative error rises to ~7e-3 but the post-H128+svh
// output-domain error stays < 1e-6. CPU model results: tests/test_trellis_prefill_v2_ref.h.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "wave2_failfast.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace trellis {
namespace pv2 {

constexpr uint32_t TILE_M = 64u;
constexpr uint32_t TILE_N = 128u;
constexpr uint32_t TILE_K = 32u;
constexpr uint32_t STAGES = 3u;
constexpr uint32_t THREADS = 256u;
constexpr uint32_t A_CHUNKS_PER_ROW = TILE_K / 8u;       // 4 x 16B chunks per row
constexpr uint32_t A_STAGE_HALVES = TILE_M * TILE_K;     // 2048 halves = 4096 B
constexpr uint32_t W_MAX = 48u;                          // RATE_N = 96
constexpr uint32_t B_STAGE_WORDS_MAX = 2u * 8u * W_MAX;  // 768 u32 = 3072 B
constexpr uint32_t PIPE_BYTES = STAGES * (A_STAGE_HALVES * 2u + B_STAGE_WORDS_MAX * 4u);
constexpr uint32_t OUT_BYTES = 16u * TILE_N * 4u;  // s_out[16][128] f32 overlay
static_assert(PIPE_BYTES == 21504u, "v2 pipeline smem must stay at 21 KiB");
static_assert(OUT_BYTES <= PIPE_BYTES, "s_out overlay must fit inside the pipeline union");
static_assert(TILE_M * A_CHUNKS_PER_ROW == THREADS, "one 16B A chunk per thread per stage");

// ---------------------------------------------------------------------------------------------
// A operand: XOR-swizzled 16B chunks. Row r (64 B = 4 chunks) stores logical chunk c at
// physical chunk c ^ ((r >> 1) & 3). Any 8 consecutive rows at the same logical chunk then hit
// 8 distinct 16B bank groups of a 128B line, so every ldmatrix 8-lane phase is conflict-free.
// ---------------------------------------------------------------------------------------------
TRELLIS_HD constexpr uint32_t a_swz_chunk(uint32_t r, uint32_t c) {
  return c ^ ((r >> 1u) & 3u);
}
TRELLIS_HD constexpr uint32_t a_smem_off_halves(uint32_t r, uint32_t c) {
  return r * TILE_K + a_swz_chunk(r, c) * 8u;
}
// cp.async writer mapping (256 threads -> 64 rows x 4 chunks).
TRELLIS_HD constexpr uint32_t a_load_row(uint32_t tid) {
  return tid >> 2u;
}
TRELLIS_HD constexpr uint32_t a_load_chunk(uint32_t tid) {
  return tid & 3u;
}
// ldmatrix.x4 row-address mapping: lane l supplies row (l & 7) of matrix (l >> 3):
//   matrix 0 = rows 0-7 / k 0-7 (a0), 1 = rows 8-15 / k 0-7 (a1),
//   matrix 2 = rows 0-7 / k 8-15 (a2), 3 = rows 8-15 / k 8-15 (a3).
TRELLIS_HD constexpr uint32_t ldm_row(uint32_t m, uint32_t lane) {
  return m * 16u + (lane & 7u) + ((lane >> 3u) & 1u) * 8u;
}
TRELLIS_HD constexpr uint32_t ldm_chunk(uint32_t k_sub, uint32_t lane) {
  return k_sub * 2u + (lane >> 4u);
}
// Bank group (16B unit within a 128B line) touched by chunk (r, c); used by the CPU conflict check.
TRELLIS_HD constexpr uint32_t a_bank_group(uint32_t r, uint32_t c) {
  return (a_smem_off_halves(r, c) * 2u / 16u) & 7u;
}

// ---------------------------------------------------------------------------------------------
// B operand (trellis): for stage ks (K rows ks*32 .. ks*32+31) and block n_blk, the block owns
// 8 consecutive N-tiles per K-tile -> 8*W contiguous words per K-tile (16*RATE_N bytes, always a
// multiple of 32 B). Stage smem layout is [kk][warp][W] words, i.e. 16B chunk q lands at word 4q.
// ---------------------------------------------------------------------------------------------
template <uint32_t N>
TRELLIS_HD constexpr uint32_t b_stage_words() {
  return 16u * (N >> 1u);
}
template <uint32_t N>
TRELLIS_HD constexpr uint32_t b_stage_chunks() {
  return 4u * (N >> 1u);
}

template <uint32_t N>
TRELLIS_HD size_t b_word_src(uint32_t ks, uint32_t w, uint32_t ot_total, uint32_t n_blk) {
  constexpr uint32_t W = N >> 1u;
  const uint32_t kk = w / (8u * W);
  const uint32_t wi = w - kk * 8u * W;
  return (static_cast<size_t>(ks * 2u + kk) * ot_total + static_cast<size_t>(n_blk) * 8u) * W + wi;
}
template <uint32_t N>
TRELLIS_HD size_t b_chunk_src_word(uint32_t ks, uint32_t q, uint32_t ot_total, uint32_t n_blk) {
  return b_word_src<N>(ks, q * 4u, ot_total, n_blk);
}
template <uint32_t N>
TRELLIS_HD constexpr uint32_t b_tile_word_off(uint32_t kk, uint32_t warp) {
  return kk * 8u * (N >> 1u) + warp * (N >> 1u);
}

// Shared-memory trellis lane read (same bit semantics as `stq_lane_read_hoisted`, plain loads;
// N=64 reads both words directly instead of a warp shuffle so CPU and GPU paths are identical).
template <uint32_t N>
TRELLIS_HD U32Pair stq_lane_read_smem(const uint32_t* s_words, const StqLaneAddr<N>& a) {
  constexpr uint32_t W = N >> 1u;
  constexpr uint32_t sh0 = stq_lane_sh(N, 0u);
  if constexpr (N == 64u) {
    return {s_words[a.off0], s_words[a.off1]};
  } else if constexpr (N == 96u) {
    const uint32_t w0 = s_words[a.off0];
    const uint32_t w1 = s_words[a.off1];
    if (a.odd) {
      return {w0, w1};
    }
    const uint32_t w2 = s_words[a.off2];
    return {stq_funnel32(w0, w1, 16u), stq_funnel32(w1, w2, 16u)};
  } else if constexpr (sh0 + 16u <= 32u) {
    return {stq_funnel32(s_words[a.off0], s_words[a.off1], a.s), 0u};
  } else {
    constexpr uint32_t low = W & (0u - W);
    constexpr bool need_third = (sh0 + 16u) > (32u + (low < 32u ? low : 32u));
    const uint32_t w0 = s_words[a.off0];
    const uint32_t w1 = s_words[a.off1];
    const uint32_t hi0 = stq_funnel32(w0, w1, a.s);
    if constexpr (need_third) {
      return {hi0, stq_funnel32(w1, s_words[a.off2], a.s)};
    } else {
      return {hi0, w1 >> a.s};
    }
  }
}

template <uint32_t N>
TRELLIS_HD void stq_decode_tile_h2_smem(const uint32_t* s_words, const StqLaneAddr<N>& addr,
                                        uint32_t& r01, uint32_t& r23, uint32_t& r45,
                                        uint32_t& r67) {
  const U32Pair bits = stq_lane_read_smem<N>(s_words, addr);
  r01 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 0u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 1u)>(bits));
  r23 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 2u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 3u)>(bits));
  r45 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 4u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 5u)>(bits));
  r67 = stq_decode2_unscaled_h2<N>(stq_word_at<stq_lane_sh(N, 6u)>(bits),
                                   stq_word_at<stq_lane_sh(N, 7u)>(bits));
}

// Upper bound of |unscaled trellis-w15 weight| for rate N: |fp16(lo & mask)| + |fp16(hi & mask)|
// with every mantissa/exponent bit the mask allows set. Used by the FP16-acc overflow proof.
TRELLIS_HD float stq_unscaled_abs_bound(uint32_t N) {
  const HashRow r = hash_row_at(N);
  const float lo = f16_u16_to_f32_host(static_cast<uint16_t>(r.mask & 0x7FFFu));
  const float hi = f16_u16_to_f32_host(static_cast<uint16_t>((r.mask >> 16u) & 0x7FFFu));
  return lo + hi;
}

// Env mode values for `ERALLM_CUDA_TRELLIS_PREFILL_V2`.
constexpr int MODE_V1 = 0;
constexpr int MODE_V2_F32ACC = 1;
constexpr int MODE_V2_F16ACC = 2;

// Strict env parser: unset/""/"0" -> 0, "1".."max_v" (single digit) -> value, else -1 (invalid).
TRELLIS_HD int parse_mode_value(const char* s, int max_v) {
  if (s == nullptr || s[0] == '\0') return 0;
  if (s[1] != '\0' || s[0] < '0' || s[0] > '9') return -1;
  const int v = s[0] - '0';
  return (v <= max_v) ? v : -1;
}

// Host capability probe with per-device cache (shared with CPU unit tests and Wave 2A / Wave 3):
// cc_major >= 8 first, then ptxVersion >= 80 AND binaryVersion >= 80; query errors propagate uncached.
using wave2ff::probe_sm80_mma_impl;

#if defined(__CUDACC__)
// ---------------------------------------------------------------------------------------------
// Device PTX wrappers (SM80+ only). SM75 / pre-Ampere JIT gets `__trap()`.
// ---------------------------------------------------------------------------------------------
TRELLIS_D uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16B cp.async (L2-only .cg) with zero-fill when `valid == false` (src-size 0, no global read).
TRELLIS_D void cp_async_16_zfill(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem),
               "r"(src_size)
               : "memory");
#elif defined(__CUDA_ARCH__)
  (void)smem;
  (void)gmem;
  (void)valid;
  __trap();
#endif
}

// 4B cp.async (.ca) fallback for trellis pointers that are only 4B aligned.
TRELLIS_D void cp_async_4(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(smem)), "l"(gmem)
               : "memory");
#elif defined(__CUDA_ARCH__)
  (void)smem;
  (void)gmem;
  __trap();
#endif
}

TRELLIS_D void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#elif defined(__CUDA_ARCH__)
  __trap();
#endif
}

template <int N_PENDING>
TRELLIS_D void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING) : "memory");
#elif defined(__CUDA_ARCH__)
  __trap();
#endif
}

TRELLIS_D void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                           const void* smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(smem))
               : "memory");
#elif defined(__CUDA_ARCH__)
  (void)smem;
  r0 = r1 = r2 = r3 = 0u;
  __trap();
#else
  (void)smem;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

// FP16-accumulate tensor-core MMA (2x the FP32-acc rate on sm_89 GeForce parts).
TRELLIS_D void mma_m16n8k16_f16acc(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1,
                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  d0 = d1 = 0u;
  __trap();
#else
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  d0 = d1 = 0u;
#endif
}

TRELLIS_D void mma_m16n8k16_f32acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                   uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                   uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
#elif defined(__CUDA_ARCH__)
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  __trap();
#else
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
#endif
}

// Fold one packed FP16x2 accumulator into two FP32 accumulators.
TRELLIS_D void fold_h2_into_f32(uint32_t h2, float& lo, float& hi) {
  __half2 h;
  std::memcpy(&h, &h2, sizeof(uint32_t));
  const float2 f = __half22float2(h);
  lo += f.x;
  hi += f.y;
}
#endif  // __CUDACC__

}  // namespace pv2
}  // namespace trellis
