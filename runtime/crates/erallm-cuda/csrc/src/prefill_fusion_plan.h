// portable host argument validation for the bit-identical kernel fusions (CPU-tested; no CUDA include).
// Every check runs before any pointer arithmetic or launch: null pointers, alignment, shapes, grid limits and the
// byte extents each kernel indexes (<= PTRDIFF_MAX, overflow-checked 64-bit arithmetic via `w6d::span_ok`).
#pragma once

#include <cstddef>
#include <cstdint>

#include "wave6d_plan.h"  // span_ok

#if defined(__CUDACC__)
#define PFUSE_HD __host__ __device__
#else
#define PFUSE_HD
#endif

namespace pfuse {

// ---- GDN gated RMSNorm fused into the out-projection STQ input prep (`prefill_gdn_norm_prep.cu`) ----
// One CTA (256 threads) per token row t. Head h of the row is one 128-wide H128 block (dv == 128), so the row is
// K = nv * 128 elements, cached in a 16 KB FP32 shared row (K <= kGnpMaxK).
constexpr uint32_t kGnpThreads = 256u;
constexpr uint32_t kGnpDv = 128u;
constexpr uint32_t kGnpMaxK = 4096u;

// Element of the row held by warp-of-head h, lane `lane`, slot q (q < 4): the former 128-thread gated-norm CTA's
// thread 32 q + lane, and the former prep pass-2 H128 lane mapping of block h (col + lane + 32 q).
PFUSE_HD inline uint32_t gnp_head_elem(uint32_t h, uint32_t lane, uint32_t q) {
  return h * kGnpDv + lane + 32u * q;
}
// Element accumulated by thread `tid` at step j of the row-scale pass (former prep pass 1: i = tid + 256 j).
PFUSE_HD inline uint32_t gnp_n2_elem(uint32_t tid, uint32_t j) {
  return tid + kGnpThreads * j;
}
// Row base of token t (64-bit: t * K never wraps).
PFUSE_HD inline size_t gnp_row_base(uint32_t t, uint32_t K) {
  return static_cast<size_t>(t) * K;
}

enum class GnpVerdict : uint8_t {
  launch,           // fused kernel: grid T, block 256
  null_ptr,         // y, z, norm_w, suh, out or row_scales is null
  misaligned,       // y / z / norm_w / row_scales not 4-byte or suh / out not 2-byte aligned
  bad_shape,        // T == 0, nv == 0, dv != 128, nv * 128 > kGnpMaxK or k_out != nv * dv
  grid_overflow,    // T > 2^31 - 1
  extent_overflow,  // a y / z / out / row_scales byte extent exceeds PTRDIFF_MAX
};

inline GnpVerdict gdn_norm_prep_plan(const float* y, const float* z, const float* norm_w,
                                     const uint16_t* suh, const uint16_t* out_f16,
                                     const float* row_scales, uint32_t T, uint32_t nv, uint32_t dv,
                                     uint32_t k_out) {
  if (y == nullptr || z == nullptr || norm_w == nullptr || suh == nullptr || out_f16 == nullptr ||
      row_scales == nullptr) {
    return GnpVerdict::null_ptr;
  }
  const auto al = [](const void* p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
  };
  if (!al(y, 4u) || !al(z, 4u) || !al(norm_w, 4u) || !al(row_scales, 4u) || !al(suh, 2u) ||
      !al(out_f16, 2u)) {
    return GnpVerdict::misaligned;
  }
  if (T == 0u || nv == 0u || dv != kGnpDv || nv > kGnpMaxK / kGnpDv ||
      static_cast<uint64_t>(k_out) != static_cast<uint64_t>(nv) * dv) {
    return GnpVerdict::bad_shape;
  }
  if (T > 0x7FFFFFFFu) return GnpVerdict::grid_overflow;
  if (!w6d::span_ok(T, k_out, 0u, sizeof(float)) || !w6d::span_ok(T, k_out, 0u, sizeof(uint16_t)) ||
      !w6d::span_ok(T, 1u, 0u, sizeof(float))) {
    return GnpVerdict::extent_overflow;
  }
  return GnpVerdict::launch;
}

// ---- MoE m-adaptive multi-N-block STQ-MMA, FP32-accumulate pv2 mode (`trellis_moe_multi_nblock.cu`) ----
// Grid (N / 128, max_tiles, projections), block 256, as trellis pv2. A tile of m = ceil(t_len / 16) <= 4 subtiles
// is computed by the CTAs with n_blk % nb == 0, each covering column blocks [n_blk, n_blk + nb) with ms = 4 / nb
// subtile slots; accumulator slot (m, b) is acc[m * nb + b].
constexpr uint32_t kNbTileRows = 64u;
constexpr uint32_t kNbMaxDim =
    65536u;  // K and N (tight: every u32 stage / column product stays < 2^31)

// Column blocks per CTA: 1 subtile -> 4, 2 -> 2, else 1; halved until it divides n_blocks (>= 1).
PFUSE_HD inline uint32_t moe_nb_for(uint32_t m_tiles, uint32_t n_blocks) {
  uint32_t nb = (m_tiles <= 1u) ? 4u : ((m_tiles == 2u) ? 2u : 1u);
  while (nb > 1u && (n_blocks % nb) != 0u) nb >>= 1u;
  return nb;
}
// Subtile slots per CTA for `nb` column blocks (ms * nb == 4, ms >= m_tiles for every m_tiles <= 4).
PFUSE_HD inline uint32_t moe_ms_for(uint32_t nb) {
  return 4u / nb;
}
// Accumulator slot of subtile m, column block b (bijection onto [0, 4) for m < ms, b < nb).
PFUSE_HD inline uint32_t moe_nb_slot(uint32_t m, uint32_t b, uint32_t nb) {
  return m * nb + b;
}

enum class MoeNbVerdict : uint8_t {
  launch,    // kernel: grid (N / 128, max_tiles, projections), block 256
  null_ptr,  // a tile-plan, operand or (scatter) permutation pointer is null
  misaligned,  // A not 16-byte, trellis / svh pointer tables not 8-byte, other operands not 4-byte aligned
  bad_shape,  // K or N not a positive multiple of 128 <= kNbMaxDim, max_tiles outside [1, 65535], topk == 0
  extent_overflow,  // an A / y / row-scale byte extent over max_tiles * 64 rows exceeds PTRDIFF_MAX
};

struct MoeNbTiles {  // device tile plan from `launch_moe_prefill_route_tile_plan`
  const void* d_num_tiles;
  const void* tile_e;
  const void* tile_start;
  const void* tile_len;
};
struct
    MoeNbOperand {  // one projection: A [rows, K] FP16, row scales [rows], rates / trellis / svh per expert, y
  const void* a_f16;
  const void* row_scales;
  const void* rates;
  const void* trellis_p;
  const void* svh_p;
  const void* y_out;
};
struct MoeNbScatter {  // down projection: y row = perm_tok * topk + perm_slot, weighted by perm_wt
  const void* perm_tok;
  const void* perm_slot;
  const void* perm_wt;
};

// `scatter` == nullptr: contiguous y [rows, N] (gate / up); else the scattered down projection.
inline MoeNbVerdict moe_nb_plan(const MoeNbTiles& tl, const MoeNbOperand& op,
                                const MoeNbScatter* scatter, uint32_t max_tiles, uint32_t K,
                                uint32_t N, uint32_t topk) {
  // 4-byte operands (u32 / i32 / FP32); the scatter slots repeat d_num_tiles when there is no scatter.
  const void* p4[] = {tl.d_num_tiles,
                      tl.tile_e,
                      tl.tile_start,
                      tl.tile_len,
                      op.row_scales,
                      op.rates,
                      op.y_out,
                      scatter != nullptr ? scatter->perm_tok : tl.d_num_tiles,
                      scatter != nullptr ? scatter->perm_slot : tl.d_num_tiles,
                      scatter != nullptr ? scatter->perm_wt : tl.d_num_tiles};
  const void* p8[] = {op.trellis_p, op.svh_p};  // int64 device-pointer tables
  for (const void* p : p4) {
    if (p == nullptr) return MoeNbVerdict::null_ptr;
  }
  if (op.a_f16 == nullptr || p8[0] == nullptr || p8[1] == nullptr) return MoeNbVerdict::null_ptr;
  const auto al = [](const void* p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
  };
  for (const void* p : p4) {
    if (!al(p, 4u)) return MoeNbVerdict::misaligned;
  }
  if (!al(op.a_f16, 16u) || !al(p8[0], 8u) || !al(p8[1], 8u)) return MoeNbVerdict::misaligned;
  const auto dim_ok = [](uint32_t x) { return x >= 128u && x <= kNbMaxDim && (x & 127u) == 0u; };
  if (!dim_ok(K) || !dim_ok(N) || max_tiles == 0u || max_tiles > 65535u ||
      (scatter != nullptr && topk == 0u)) {
    return MoeNbVerdict::bad_shape;
  }
  // Every row index (tile_start + r, or perm_tok * topk + perm_slot) is < T * topk <= max_tiles * 64.
  const uint64_t rows = static_cast<uint64_t>(max_tiles) * kNbTileRows;
  if (!w6d::span_ok(rows, K, 0u, sizeof(uint16_t)) || !w6d::span_ok(rows, N, 0u, sizeof(float)) ||
      !w6d::span_ok(rows, 1u, 0u, sizeof(float))) {
    return MoeNbVerdict::extent_overflow;
  }
  return MoeNbVerdict::launch;
}

// Mode-1 route of the pv2 MoE launcher, decided before its prep launch: the multi-N-block kernels when every
// projection plan (gate / up K = D, N = I; down K = I, N = D) accepts, else the former pv2 FP32 kernels.
inline bool moe_nb_route_ok(const MoeNbTiles& tl, const MoeNbOperand& gate, const MoeNbOperand& up,
                            const MoeNbOperand& down, const MoeNbScatter& scatter,
                            uint32_t max_tiles, uint32_t D, uint32_t I, uint32_t topk) {
  return moe_nb_plan(tl, gate, nullptr, max_tiles, D, I, 1u) == MoeNbVerdict::launch &&
         moe_nb_plan(tl, up, nullptr, max_tiles, D, I, 1u) == MoeNbVerdict::launch &&
         moe_nb_plan(tl, down, &scatter, max_tiles, I, D, topk) == MoeNbVerdict::launch;
}

}  // namespace pfuse
