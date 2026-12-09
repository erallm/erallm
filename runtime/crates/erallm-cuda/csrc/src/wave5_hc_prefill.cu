// Wave 5A fused prefill HC4 kernels (`ERALLM_CUDA_WAVE5_HC_PREFILL=1`, SM80+ BF16 mma.sync, 0 spills):
// site-boundary write + RMSNorm, fused down + inj (affine-8b or BF16 weights), fused up + gate + stream
// mean. Geometry, swizzles, fragment maps and argument contracts live in `wave5_hc_prefill.cuh`.
// clang-format off
#include "wave5_hc_prefill.cuh"
#include "q4_device_math.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
// clang-format on

namespace q4w5 {
namespace {
using namespace q4math;

// ---- Device PTX wrappers: SM80+ only; pre-Ampere images get `__trap()` (host dispatch never launches
// them: the SM80 probe rejects sm_75 devices, sm_75 SASS and sm_75 PTX JIT first). -------------------
// 16B cp.async (L2-only .cg); `valid == false` zero-fills (src-size 0, no global read).
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int src_size = valid ? 16 : 0;
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem),
               "r"(src_size)
               : "memory");
#else
  (void)smem;
  (void)gmem;
  (void)valid;
  __trap();
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
  __trap();
#endif
}

template <int N_PENDING>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING) : "memory");
#else
  __trap();
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

// 4 u8 weights (bytes of `w4`, ascending K) -> 2 BF16x2 B registers, bit-identical to
// `k_dequant_affine8_bf16`: `bf16_rn(fmaf(float(u8), sc, bi))`.
__device__ __forceinline__ void deq4(uint32_t w4, float sc, float bi, uint32_t& b0, uint32_t& b1) {
  b0 = pack_bf16x2(f32_to_bf16_rn(fmaf(static_cast<float>(w4 & 0xFFu), sc, bi)),
                   f32_to_bf16_rn(fmaf(static_cast<float>((w4 >> 8u) & 0xFFu), sc, bi)));
  b1 = pack_bf16x2(f32_to_bf16_rn(fmaf(static_cast<float>((w4 >> 16u) & 0xFFu), sc, bi)),
                   f32_to_bf16_rn(fmaf(static_cast<float>(w4 >> 24u), sc, bi)));
}

// cuBLAS BF16 output rounding + `k_div_silu_bf16_inplace` / `k_div_2sigmoid_bf16_inplace`.
__device__ __forceinline__ uint16_t epi_div_silu(float acc, float hc_f) {
  return f32_to_bf16_rn(silu_f32(bf16_round_f32(bf16_round_f32(acc) / hc_f)));
}
__device__ __forceinline__ uint16_t epi_div_2sigmoid(float acc, float hc_f) {
  return f32_to_bf16_rn(2.0f * sigmoid_f32(bf16_round_f32(bf16_round_f32(acc) / hc_f)));
}
// cuBLAS BF16 output rounding + the gate of `k_hc_mix_mean_bf16_2d`: `bf16(sigmoid(bf16(up)))`.
__device__ __forceinline__ uint16_t epi_gate(float acc) {
  return f32_to_bf16_rn(sigmoid_f32(bf16_round_f32(acc)));
}

// Packed BF16 (sc | bi << 16) of affine row `n`, group `g`.
__device__ __forceinline__ uint32_t ld_scbi(const uint16_t* __restrict__ sc,
                                            const uint16_t* __restrict__ bi, size_t idx) {
  return static_cast<uint32_t>(__ldg(sc + idx)) | (static_cast<uint32_t>(__ldg(bi + idx)) << 16u);
}

}  // namespace

// =============================================================================
// 1. Site-boundary fusion: `hc_write_bf16_2d` + next `hc_rms_norm_bf16_2d` (grid T * hc, block 256).
//    Per-thread element order (i = tid + 256 j), fmaf chain, warp butterfly and 8-warp sum order are
//    those of `k_hc_rms_norm_bf16_2d`, and the written BF16 `h` is reused from registers -> 0-ULP.
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_hc_write_and_rms_norm_bf16_2d(
    uint16_t* __restrict__ h_bf16,          // [T, hc * D] updated in place
    const float* __restrict__ branch_f32,   // [T, D]
    const uint16_t* __restrict__ inj_bf16,  // [T, hc]
    const float* __restrict__ w_norm,       // [hc * D] (next site)
    uint16_t* __restrict__ normed_bf16,     // [T, hc * D]
    uint32_t D, uint32_t hc, float eps) {
  const uint32_t gi = blockIdx.x;
  const uint32_t t = gi / hc;
  const uint32_t s = gi - t * hc;
  const uint32_t tid = threadIdx.x;
  const size_t row_base = (static_cast<size_t>(t) * hc + s) * D;
  const uint32_t w_base = s * D;
  const float* br = branch_f32 + static_cast<size_t>(t) * D;
  const float inj = bf16_to_f32(inj_bf16[static_cast<size_t>(t) * hc + s]);
  __shared__ float s_w[8];

  float v[8];
  float sq = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 8u; ++j) {
    const uint32_t i = tid + 256u * j;
    v[j] = 0.0f;
    if (i < D) {
      const float term = bf16_round_f32(bf16_round_f32(br[i]) * inj);
      const uint16_t hn = f32_to_bf16_rn(bf16_to_f32(h_bf16[row_base + i]) + term);
      h_bf16[row_base + i] = hn;
      v[j] = bf16_to_f32(hn);
      sq = fmaf(v[j], v[j], sq);
    }
  }
  sq = warp_sum(sq);
  if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
  const float r = rsqrtf(tot / static_cast<float>(D) + eps);
#pragma unroll
  for (uint32_t j = 0u; j < 8u; ++j) {
    const uint32_t i = tid + 256u * j;
    if (i < D) normed_bf16[row_base + i] = f32_to_bf16_rn(v[j] * r * w_norm[w_base + i]);
  }
}

// =============================================================================
// 2. Fused down + inj: `mix[T, R] = silu(bf16(bf16(normed @ w_dn^T) / hc))` (+ `inj[T, hc]`).
//    Grid (R / 64, ceil(T / BM)), block 128 (warp w owns columns [16 w, 16 w + 16) x all BM rows).
//    2-stage cp.async: A `normed [BM, 64]` (zero-filled rows t >= T), B `w_dn [64, 64]` (u8 or BF16),
//    w_inj `[8, 64]` (rows >= hc zero-filled, n_blk == 0 only). Affine sc / bi `[R, K / 64]` are
//    strided per row (no 16B granule), so each lane prefetches its 2 rows' pairs one stage ahead.
//    w_inj: warp w accumulates MMA (p, j) = (w >> 1, w & 1) of every K tile with the A fragments it
//    already holds; the 4 partial sums are reduced through SMEM in the epilogue. Its lds.64 B reads
//    (one per warp per K tile, n_blk == 0 only) are 2-way bank conflicted; A / B tile reads are conflict-free.
// =============================================================================
template <uint32_t BM, bool IS_A8>
__global__ __launch_bounds__(128, 4) void k_hc_prefill_down_inj_mma(
    const uint16_t* __restrict__ normed,  // [T, K]
    const uint8_t* __restrict__ w_u8,     // [R, K] (IS_A8)
    const uint16_t* __restrict__ w_bf,    // [R, K] (!IS_A8)
    const uint16_t* __restrict__ sc,      // [R, K / 64] (IS_A8)
    const uint16_t* __restrict__ bi,      // [R, K / 64] (IS_A8)
    const uint16_t* __restrict__ w_inj,   // [hc, K] or nullptr
    uint16_t* __restrict__ mix,           // [T, R]
    uint16_t* __restrict__ inj,           // [T, hc] or nullptr
    uint32_t T, uint32_t R, uint32_t K, uint32_t hc) {
  constexpr uint32_t MT = BM / 16u;
  constexpr uint32_t A_BYTES = BM * 128u;
  constexpr uint32_t B_BYTES = kDownBN * (IS_A8 ? 64u : 128u);
  constexpr uint32_t STAGE = A_BYTES + B_BYTES + kMaxInjHc * 128u;
  static_assert(STAGE == down_stage_bytes(BM, IS_A8), "stage bytes");
  static_assert(2u * STAGE <= 48u * 1024u, "<= 48 KiB static smem");
  static_assert(4u * BM * 8u * 4u <= 2u * STAGE, "inj reduction fits the reused stages");
  __shared__ __align__(16) uint8_t smem[2u * STAGE];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2u;
  const uint32_t q = lane & 3u;
  const uint32_t n0 = blockIdx.x * kDownBN;
  const uint32_t m0 = blockIdx.y * BM;
  const bool do_inj = (w_inj != nullptr) && (blockIdx.x == 0u);
  const uint32_t nk = K / kBK;
  const uint32_t ngroups = K / 64u;

  auto load_stage = [&](uint32_t st, uint32_t kt) {
    uint8_t* sA = smem + st * STAGE;
    uint8_t* sB = sA + A_BYTES;
    const uint32_t k0 = kt * kBK;
#pragma unroll
    for (uint32_t it = 0u; it < (BM * 8u) / kDownThreads; ++it) {
      const uint32_t i = tid + it * kDownThreads;
      const uint32_t r = i >> 3u, c = i & 7u;
      const bool v = (m0 + r) < T;
      cp16(sA + off128(r, c), normed + static_cast<size_t>(v ? (m0 + r) : 0u) * K + k0 + c * 8u, v);
    }
    if constexpr (IS_A8) {
#pragma unroll
      for (uint32_t it = 0u; it < (kDownBN * 4u) / kDownThreads; ++it) {
        const uint32_t i = tid + it * kDownThreads;
        const uint32_t r = i >> 2u, c = i & 3u;
        cp16(sB + r * 64u + (swz64(r, c) << 4u),
             w_u8 + static_cast<size_t>(n0 + r) * K + k0 + c * 16u, true);
      }
    } else {
#pragma unroll
      for (uint32_t it = 0u; it < (kDownBN * 8u) / kDownThreads; ++it) {
        const uint32_t i = tid + it * kDownThreads;
        const uint32_t r = i >> 3u, c = i & 7u;
        cp16(sB + off128(r, c), w_bf + static_cast<size_t>(n0 + r) * K + k0 + c * 8u, true);
      }
    }
    if (do_inj && tid < kMaxInjHc * 8u) {
      const uint32_t r = tid >> 3u, c = tid & 7u;
      const bool v = r < hc;
      cp16(sB + B_BYTES + off128(r, c), w_inj + static_cast<size_t>(v ? r : 0u) * K + k0 + c * 8u,
           v);
    }
  };

  float acc[MT][2][4];
  float acc_i[MT][4];
#pragma unroll
  for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      acc[mt][0][e] = 0.0f;
      acc[mt][1][e] = 0.0f;
      acc_i[mt][e] = 0.0f;
    }
  }
  const uint32_t nl = warp * 16u + g;  // local B row of n-tile 0 (n-tile 1: + 8)
  uint32_t scbi[2] = {0u, 0u};
  uint32_t scbi_nxt[2] = {0u, 0u};
  if constexpr (IS_A8) {
    scbi[0] = ld_scbi(sc, bi, static_cast<size_t>(n0 + nl) * ngroups);
    scbi[1] = ld_scbi(sc, bi, static_cast<size_t>(n0 + nl + 8u) * ngroups);
  }
  load_stage(0u, 0u);
  cp_commit();

  for (uint32_t kt = 0u; kt < nk; ++kt) {
    if (kt + 1u < nk) {
      load_stage((kt + 1u) & 1u, kt + 1u);
      if constexpr (IS_A8) {
        scbi_nxt[0] = ld_scbi(sc, bi, static_cast<size_t>(n0 + nl) * ngroups + kt + 1u);
        scbi_nxt[1] = ld_scbi(sc, bi, static_cast<size_t>(n0 + nl + 8u) * ngroups + kt + 1u);
      }
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const uint8_t* sA = smem + (kt & 1u) * STAGE;
    const uint8_t* sB = sA + A_BYTES;
    float scf[2], bif[2];
#pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
      scf[nt] = bf16_to_f32(static_cast<uint16_t>(scbi[nt] & 0xFFFFu));
      bif[nt] = bf16_to_f32(static_cast<uint16_t>(scbi[nt] >> 16u));
    }
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t ch = frag_chunk(p, q);
      uint4 a[MT][2];
#pragma unroll
      for (uint32_t mt = 0u; mt < MT; ++mt) {
        a[mt][0] = *reinterpret_cast<const uint4*>(sA + off128(mt * 16u + g, ch));
        a[mt][1] = *reinterpret_cast<const uint4*>(sA + off128(mt * 16u + g + 8u, ch));
      }
      uint32_t b[2][2][2];  // [nt][j][reg]
#pragma unroll
      for (uint32_t nt = 0u; nt < 2u; ++nt) {
        if constexpr (IS_A8) {
          const uint2 w8 = *reinterpret_cast<const uint2*>(sB + off64_c8(nl + 8u * nt, ch));
          deq4(w8.x, scf[nt], bif[nt], b[nt][0][0], b[nt][0][1]);
          deq4(w8.y, scf[nt], bif[nt], b[nt][1][0], b[nt][1][1]);
        } else {
          const uint4 wb = *reinterpret_cast<const uint4*>(sB + off128(nl + 8u * nt, ch));
          b[nt][0][0] = wb.x;
          b[nt][0][1] = wb.y;
          b[nt][1][0] = wb.z;
          b[nt][1][1] = wb.w;
        }
      }
#pragma unroll
      for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
          const uint32_t a0 = j ? a[mt][0].z : a[mt][0].x, a2 = j ? a[mt][0].w : a[mt][0].y;
          const uint32_t a1 = j ? a[mt][1].z : a[mt][1].x, a3 = j ? a[mt][1].w : a[mt][1].y;
          mma_bf16(acc[mt][0], a0, a1, a2, a3, b[0][j][0], b[0][j][1]);
          mma_bf16(acc[mt][1], a0, a1, a2, a3, b[1][j][0], b[1][j][1]);
        }
      }
      if (do_inj && (warp >> 1u) == p) {
        const uint32_t j = warp & 1u;
        const uint2 wi = *reinterpret_cast<const uint2*>(sB + B_BYTES + off128(g, ch) + 8u * j);
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
          const uint32_t a0 = j ? a[mt][0].z : a[mt][0].x, a2 = j ? a[mt][0].w : a[mt][0].y;
          const uint32_t a1 = j ? a[mt][1].z : a[mt][1].x, a3 = j ? a[mt][1].w : a[mt][1].y;
          mma_bf16(acc_i[mt], a0, a1, a2, a3, wi.x, wi.y);
        }
      }
    }
    __syncthreads();
    scbi[0] = scbi_nxt[0];
    scbi[1] = scbi_nxt[1];
  }
  cp_wait<0>();

  const float hc_f = static_cast<float>(hc);
#pragma unroll
  for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
      const uint32_t col = n0 + warp * 16u + nt * 8u + 2u * q;
#pragma unroll
      for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t t = m0 + mt * 16u + g + 8u * h;
        if (t < T) {
          *reinterpret_cast<uint32_t*>(mix + static_cast<size_t>(t) * R + col) =
              pack_bf16x2(epi_div_silu(acc[mt][nt][2u * h], hc_f),
                          epi_div_silu(acc[mt][nt][2u * h + 1u], hc_f));
        }
      }
    }
  }
  if (do_inj) {
    float* red =
        reinterpret_cast<float*>(smem);  // [4 warps][BM][8]; stages are dead after the loop
#pragma unroll
    for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
      for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t row = mt * 16u + g + 8u * h;
        red[(warp * BM + row) * 8u + 2u * q] = acc_i[mt][2u * h];
        red[(warp * BM + row) * 8u + 2u * q + 1u] = acc_i[mt][2u * h + 1u];
      }
    }
    __syncthreads();
    for (uint32_t i = tid; i < BM * hc; i += kDownThreads) {
      const uint32_t row = i / hc;
      const uint32_t c = i - row * hc;
      const uint32_t t = m0 + row;
      if (t < T) {
        const float sum =
            ((red[row * 8u + c] + red[(BM + row) * 8u + c]) + red[(2u * BM + row) * 8u + c]) +
            red[(3u * BM + row) * 8u + c];
        inj[static_cast<size_t>(t) * hc + c] = epi_div_2sigmoid(sum, hc_f);
      }
    }
  }
}

// =============================================================================
// 3. Fused up + gate + stream mean. Grid (D / 32, ceil(T / BM)), block 256: warp (wm = w & 1, s = w >> 1)
//    owns rows [wm BM / 2, +BM / 2) x the 32 `d` columns of stream s (w_up rows s D + d0 + [0, 32)).
//    K = hc_lr in 64-wide stages (2-stage cp.async); after the K loop the stages are reused for the
//    BF16 gate tile `Gs[4][BM][32]`, then each (t, d) pair reads `normed` once and applies the exact
//    `k_hc_mix_mean_bf16_2d` stream order -> `mixed_bf16` + `mixed_f32` (no `up_out_bf16` traffic).
// =============================================================================
template <uint32_t BM, bool IS_A8>
__global__ __launch_bounds__(256, 2) void k_hc_prefill_up_mix_mma(
    const uint16_t* __restrict__ mixv,    // [T, K]
    const uint8_t* __restrict__ w_u8,     // [4 D, K] (IS_A8)
    const uint16_t* __restrict__ w_bf,    // [4 D, K] (!IS_A8)
    const uint16_t* __restrict__ sc,      // [4 D, K / 64] (IS_A8)
    const uint16_t* __restrict__ bi,      // [4 D, K / 64] (IS_A8)
    const uint16_t* __restrict__ normed,  // [T, 4 D]
    uint16_t* __restrict__ mixed_bf16,    // [T, D]
    float* __restrict__ mixed_f32,        // [T, D]
    uint32_t T, uint32_t D, uint32_t K) {
  constexpr uint32_t MT = BM / 32u;
  constexpr uint32_t A_BYTES = BM * 128u;
  constexpr uint32_t B_ROWS = kUpHC * kUpBD;
  constexpr uint32_t B_BYTES = B_ROWS * (IS_A8 ? 64u : 128u);
  constexpr uint32_t STAGE = A_BYTES + B_BYTES;
  static_assert(STAGE == up_stage_bytes(BM, IS_A8), "stage bytes");
  static_assert(2u * STAGE <= 48u * 1024u, "<= 48 KiB static smem");
  static_assert(kUpHC * BM * 16u * 4u <= 2u * STAGE, "gate tile fits the reused stages");
  __shared__ __align__(16) uint8_t smem[2u * STAGE];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2u;
  const uint32_t q = lane & 3u;
  const uint32_t wm = warp & 1u;
  const uint32_t s = warp >> 1u;
  const uint32_t d0 = blockIdx.x * kUpBD;
  const uint32_t m0 = blockIdx.y * BM;
  const uint32_t nk = K / kBK;
  const uint32_t ngroups = K / 64u;

  auto load_stage = [&](uint32_t st, uint32_t kt) {
    uint8_t* sA = smem + st * STAGE;
    uint8_t* sB = sA + A_BYTES;
    const uint32_t k0 = kt * kBK;
#pragma unroll
    for (uint32_t it = 0u; it < (BM * 8u) / kUpThreads; ++it) {
      const uint32_t i = tid + it * kUpThreads;
      const uint32_t r = i >> 3u, c = i & 7u;
      const bool v = (m0 + r) < T;
      cp16(sA + off128(r, c), mixv + static_cast<size_t>(v ? (m0 + r) : 0u) * K + k0 + c * 8u, v);
    }
    if constexpr (IS_A8) {
#pragma unroll
      for (uint32_t it = 0u; it < (B_ROWS * 4u) / kUpThreads; ++it) {
        const uint32_t i = tid + it * kUpThreads;
        const uint32_t r = i >> 2u, c = i & 3u;
        const size_t grow = static_cast<size_t>(r >> 5u) * D + d0 + (r & 31u);
        cp16(sB + r * 64u + (swz64(r, c) << 4u), w_u8 + grow * K + k0 + c * 16u, true);
      }
    } else {
#pragma unroll
      for (uint32_t it = 0u; it < (B_ROWS * 8u) / kUpThreads; ++it) {
        const uint32_t i = tid + it * kUpThreads;
        const uint32_t r = i >> 3u, c = i & 7u;
        const size_t grow = static_cast<size_t>(r >> 5u) * D + d0 + (r & 31u);
        cp16(sB + off128(r, c), w_bf + grow * K + k0 + c * 8u, true);
      }
    }
  };

  float acc[MT][4][4];
#pragma unroll
  for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) acc[mt][nt][e] = 0.0f;
    }
  }
  const uint32_t nl = s * kUpBD + g;                         // local B row of n-tile 0 (+ 8 nt)
  const size_t grow0 = static_cast<size_t>(s) * D + d0 + g;  // global w_up row of n-tile 0
  uint32_t scbi[4] = {0u, 0u, 0u, 0u};
  uint32_t scbi_nxt[4] = {0u, 0u, 0u, 0u};
  if constexpr (IS_A8) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) scbi[nt] = ld_scbi(sc, bi, (grow0 + 8u * nt) * ngroups);
  }
  load_stage(0u, 0u);
  cp_commit();

  for (uint32_t kt = 0u; kt < nk; ++kt) {
    if (kt + 1u < nk) {
      load_stage((kt + 1u) & 1u, kt + 1u);
      if constexpr (IS_A8) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          scbi_nxt[nt] = ld_scbi(sc, bi, (grow0 + 8u * nt) * ngroups + kt + 1u);
        }
      }
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const uint8_t* sA = smem + (kt & 1u) * STAGE;
    const uint8_t* sB = sA + A_BYTES;
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t ch = frag_chunk(p, q);
      uint4 a[MT][2];
#pragma unroll
      for (uint32_t mt = 0u; mt < MT; ++mt) {
        const uint32_t r = wm * (BM / 2u) + mt * 16u + g;
        a[mt][0] = *reinterpret_cast<const uint4*>(sA + off128(r, ch));
        a[mt][1] = *reinterpret_cast<const uint4*>(sA + off128(r + 8u, ch));
      }
      uint32_t braw[4][4];  // [nt][u32]: u8 -> 2 words (j = 0, 1); BF16 -> 4 words
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        if constexpr (IS_A8) {
          const uint2 w8 = *reinterpret_cast<const uint2*>(sB + off64_c8(nl + 8u * nt, ch));
          braw[nt][0] = w8.x;
          braw[nt][1] = w8.y;
          braw[nt][2] = 0u;
          braw[nt][3] = 0u;
        } else {
          const uint4 wb = *reinterpret_cast<const uint4*>(sB + off128(nl + 8u * nt, ch));
          braw[nt][0] = wb.x;
          braw[nt][1] = wb.y;
          braw[nt][2] = wb.z;
          braw[nt][3] = wb.w;
        }
      }
#pragma unroll
      for (uint32_t j = 0u; j < 2u; ++j) {
        uint32_t b[4][2];
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          if constexpr (IS_A8) {
            deq4(braw[nt][j], bf16_to_f32(static_cast<uint16_t>(scbi[nt] & 0xFFFFu)),
                 bf16_to_f32(static_cast<uint16_t>(scbi[nt] >> 16u)), b[nt][0], b[nt][1]);
          } else {
            b[nt][0] = braw[nt][2u * j];
            b[nt][1] = braw[nt][2u * j + 1u];
          }
        }
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
          const uint32_t a0 = j ? a[mt][0].z : a[mt][0].x, a2 = j ? a[mt][0].w : a[mt][0].y;
          const uint32_t a1 = j ? a[mt][1].z : a[mt][1].x, a3 = j ? a[mt][1].w : a[mt][1].y;
#pragma unroll
          for (uint32_t nt = 0u; nt < 4u; ++nt)
            mma_bf16(acc[mt][nt], a0, a1, a2, a3, b[nt][0], b[nt][1]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) scbi[nt] = scbi_nxt[nt];
  }
  cp_wait<0>();

  uint32_t* gs = reinterpret_cast<uint32_t*>(smem);  // stages are dead after the trailing barrier
#pragma unroll
  for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
      for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t row = wm * (BM / 2u) + mt * 16u + g + 8u * h;
        gs[gs_word(s, BM, row, nt * 4u + q)] =
            pack_bf16x2(epi_gate(acc[mt][nt][2u * h]), epi_gate(acc[mt][nt][2u * h + 1u]));
      }
    }
  }
  __syncthreads();
  const uint32_t dp = tid & 15u;
  const size_t hD = static_cast<size_t>(kUpHC) * D;
  for (uint32_t row = tid >> 4u; row < BM; row += kUpThreads / 16u) {
    const uint32_t t = m0 + row;
    if (t >= T) break;
    const uint16_t* nrow = normed + static_cast<size_t>(t) * hD + d0 + 2u * dp;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (uint32_t s2 = 0u; s2 < kUpHC; ++s2) {
      const uint32_t gw = gs[gs_word(s2, BM, row, dp)];
      const uint32_t nw = *reinterpret_cast<const uint32_t*>(nrow + static_cast<size_t>(s2) * D);
      a0 += bf16_round_f32(bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)) *
                           bf16_to_f32(static_cast<uint16_t>(nw & 0xFFFFu)));
      a1 += bf16_round_f32(bf16_to_f32(static_cast<uint16_t>(gw >> 16u)) *
                           bf16_to_f32(static_cast<uint16_t>(nw >> 16u)));
    }
    const uint16_t o0 = f32_to_bf16_rn(a0 / static_cast<float>(kUpHC));
    const uint16_t o1 = f32_to_bf16_rn(a1 / static_cast<float>(kUpHC));
    const size_t oi = static_cast<size_t>(t) * D + d0 + 2u * dp;
    *reinterpret_cast<uint32_t*>(mixed_bf16 + oi) = pack_bf16x2(o0, o1);
    *reinterpret_cast<float2*>(mixed_f32 + oi) = make_float2(bf16_to_f32(o0), bf16_to_f32(o1));
  }
}

// =============================================================================
// Host: SM80+ probe + launchers (argument contracts first, then the probe, then the launch).
// =============================================================================
namespace {
std::atomic<int> g_w5_mma_cache[64];  // completed per-device verdicts; query failures never cached

int w5_query_err(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return static_cast<int>(err);
}
}  // namespace

cudaError_t probe_wave5_hc_mma(bool* out_supported, const char** out_reason) {
  *out_supported = false;
  *out_reason = kMmaQueryFailed;
  int dev = 0;
  const int e_dev = w5_query_err(cudaGetDevice(&dev));
  if (e_dev != 0) return static_cast<cudaError_t>(e_dev);
  const void* fns[kProbeKernels] = {
      reinterpret_cast<const void*>(k_hc_prefill_down_inj_mma<16u, true>),
      reinterpret_cast<const void*>(k_hc_prefill_down_inj_mma<32u, true>),
      reinterpret_cast<const void*>(k_hc_prefill_down_inj_mma<16u, false>),
      reinterpret_cast<const void*>(k_hc_prefill_down_inj_mma<32u, false>),
      reinterpret_cast<const void*>(k_hc_prefill_up_mix_mma<64u, true>),
      reinterpret_cast<const void*>(k_hc_prefill_up_mix_mma<32u, false>)};
  return static_cast<cudaError_t>(probe_mma_impl(
      dev, g_w5_mma_cache, kProbeKernels,
      [](int d, int* major) {
        return w5_query_err(cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [&fns](int kernel, int* ptx, int* bin) {
        cudaFuncAttributes attr{};
        const int e = w5_query_err(cudaFuncGetAttributes(&attr, fns[kernel]));
        if (e != 0) return e;
        *ptx = attr.ptxVersion;
        *bin = attr.binaryVersion;
        return 0;
      },
      out_supported, out_reason));
}

cudaError_t require_wave5_hc_mma(const char* caller) {
  bool supported = false;
  const char* reason = nullptr;
  const char* log_reason = nullptr;
  const cudaError_t perr = probe_wave5_hc_mma(&supported, &reason);
  const int err = mma_require_verdict(static_cast<int>(perr), supported, reason, &log_reason);
  if (log_reason != nullptr) {
    std::fprintf(stderr,
                 "erallm-cuda: %s: ERALLM_CUDA_WAVE5_HC_PREFILL=1 requires SM80+ BF16 MMA: %s\n",
                 (caller != nullptr) ? caller : "Wave 5A HC prefill", log_reason);
  }
  return static_cast<cudaError_t>(err);
}

cudaError_t launch_hc_write_and_rms_norm_bf16_2d(uint16_t* h_bf16, const float* branch_f32,
                                                 const uint16_t* inj_bf16, const float* w_norm,
                                                 uint16_t* normed_bf16, uint32_t T, uint32_t D,
                                                 uint32_t hc, float eps, cudaStream_t stream) {
  if (!write_rms_args_ok(h_bf16, branch_f32, inj_bf16, w_norm, normed_bf16, T, D, hc))
    return cudaErrorInvalidValue;
  const cudaError_t cap = require_wave5_hc_mma("launch_hc_write_and_rms_norm_bf16_2d");
  if (cap != cudaSuccess) return cap;
  k_hc_write_and_rms_norm_bf16_2d<<<dim3(T * hc), dim3(256u), 0, stream>>>(
      h_bf16, branch_f32, inj_bf16, w_norm, normed_bf16, D, hc, eps);
  return cudaGetLastError();
}

cudaError_t launch_hc_prefill_down_inj_mma(const HcLinView& w_dn, const uint16_t* normed_bf16,
                                           const uint16_t* w_inj_bf16, uint16_t* mix_bf16,
                                           uint16_t* inj_bf16, uint32_t T, uint32_t hc,
                                           cudaStream_t stream) {
  if (!down_args_ok(w_dn, normed_bf16, w_inj_bf16, mix_bf16, inj_bf16, T, hc))
    return cudaErrorInvalidValue;
  const cudaError_t cap = require_wave5_hc_mma("launch_hc_prefill_down_inj_mma");
  if (cap != cudaSuccess) return cap;
  const uint32_t bm = down_bm(T);
  const dim3 grid(w_dn.R / kDownBN, grid_rows(T, bm));
  const uint8_t* wu8 = w_dn.is_a8 ? static_cast<const uint8_t*>(w_dn.w) : nullptr;
  const uint16_t* wbf = w_dn.is_a8 ? nullptr : static_cast<const uint16_t*>(w_dn.w);
  if (bm == 32u) {
    if (w_dn.is_a8) {
      k_hc_prefill_down_inj_mma<32u, true><<<grid, dim3(kDownThreads), 0, stream>>>(
          normed_bf16, wu8, wbf, w_dn.sc, w_dn.bi, w_inj_bf16, mix_bf16, inj_bf16, T, w_dn.R,
          w_dn.K, hc);
    } else {
      k_hc_prefill_down_inj_mma<32u, false><<<grid, dim3(kDownThreads), 0, stream>>>(
          normed_bf16, wu8, wbf, w_dn.sc, w_dn.bi, w_inj_bf16, mix_bf16, inj_bf16, T, w_dn.R,
          w_dn.K, hc);
    }
  } else if (w_dn.is_a8) {
    k_hc_prefill_down_inj_mma<16u, true><<<grid, dim3(kDownThreads), 0, stream>>>(
        normed_bf16, wu8, wbf, w_dn.sc, w_dn.bi, w_inj_bf16, mix_bf16, inj_bf16, T, w_dn.R, w_dn.K,
        hc);
  } else {
    k_hc_prefill_down_inj_mma<16u, false><<<grid, dim3(kDownThreads), 0, stream>>>(
        normed_bf16, wu8, wbf, w_dn.sc, w_dn.bi, w_inj_bf16, mix_bf16, inj_bf16, T, w_dn.R, w_dn.K,
        hc);
  }
  return cudaGetLastError();
}

cudaError_t launch_hc_prefill_up_mix_mma(const HcLinView& w_up, const uint16_t* mix_bf16,
                                         const uint16_t* normed_bf16, uint16_t* mixed_bf16,
                                         float* mixed_f32, uint32_t T, uint32_t D, uint32_t hc,
                                         cudaStream_t stream) {
  if (!up_args_ok(w_up, mix_bf16, normed_bf16, mixed_bf16, mixed_f32, T, D, hc))
    return cudaErrorInvalidValue;
  const cudaError_t cap = require_wave5_hc_mma("launch_hc_prefill_up_mix_mma");
  if (cap != cudaSuccess) return cap;
  const uint32_t bm = up_bm(w_up.is_a8);
  const dim3 grid(D / kUpBD, grid_rows(T, bm));
  if (w_up.is_a8) {
    k_hc_prefill_up_mix_mma<64u, true><<<grid, dim3(kUpThreads), 0, stream>>>(
        mix_bf16, static_cast<const uint8_t*>(w_up.w), nullptr, w_up.sc, w_up.bi, normed_bf16,
        mixed_bf16, mixed_f32, T, D, w_up.K);
  } else {
    k_hc_prefill_up_mix_mma<32u, false><<<grid, dim3(kUpThreads), 0, stream>>>(
        mix_bf16, nullptr, static_cast<const uint16_t*>(w_up.w), nullptr, nullptr, normed_bf16,
        mixed_bf16, mixed_f32, T, D, w_up.K);
  }
  return cudaGetLastError();
}

}  // namespace q4w5
