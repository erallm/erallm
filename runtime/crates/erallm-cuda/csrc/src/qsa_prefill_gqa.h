// Wave 6B GQA-shared BF16 Tensor-Core QSA prefill SDPA (hd == 256): portable launch-plan helpers (plain C++17,
// CPU-tested) plus the CUDA launcher declarations. One CTA covers 16 query rows x `hpb` query heads of one KV head:
// every K / V tile and (sparse) union cell list is loaded once per CTA instead of once per query head.
// Bit-identity contract: every (query, head) output equals the per-head kernels it replaces (`dense` = the
// pre-Wave-6B `k_qsa_prefill_sdpa_bf16_mma_hd256`, `union` = `k_qsa_prefill_sdpa_sparse_union_mma_hd256`):
// same 16-cell tiles, same per-element mma.m16n8k16 chains, same softmax reduction trees and update order.
#pragma once

// clang-format off
#include "qsa_v2_kernels.cuh"

#include <cstddef>
#include <cstdint>
// clang-format on

namespace q4qsa2 {

constexpr uint32_t kGqaMaxHpb = 8u;  // query heads per CTA (2 warps per head -> up to 512 threads)
constexpr uint32_t kGqaTileBytes = 8192u;  // one 16-row x 256-col BF16 tile (swizzled, no padding)
constexpr uint32_t kUnionChunkPools = 4096u;  // union-build smem bitmap span (pools per pass)

// Largest divisor of `gqa` that is <= kGqaMaxHpb (>= 1); 0 when gqa == 0.
inline uint32_t gqa_heads_per_cta(uint32_t gqa) {
  if (gqa == 0u) return 0u;
  for (uint32_t h = kGqaMaxHpb; h >= 1u; --h) {
    if (gqa % h == 0u) return h;
  }
  return 0u;
}

// Heads per CTA for a grid of `blocks` (16-row query blocks x nkv) CTA columns: the largest divisor of gqa <= 8
// whose grid reaches kGqaMinCtas CTAs, else the smallest divisor (1). Per-head math is identical for every
// choice, so this only trades redundant K / V tile loads against SM fill on short prefills.
constexpr uint64_t kGqaMinCtas = 256u;
inline uint32_t gqa_pick_hpb(uint32_t gqa, uint64_t blocks) {
  uint32_t hpb = gqa_heads_per_cta(gqa);
  while (hpb > 1u && blocks * (gqa / hpb) < kGqaMinCtas) {
    uint32_t next = hpb - 1u;
    while (next > 1u && gqa % next != 0u) --next;
    hpb = next;
  }
  return hpb;
}

// Dynamic smem bytes of one CTA: Q[hpb] + K + V tiles, the S-half exchange [hpb][2][32 lanes][8] floats and the
// double-buffered 16-cell union cells + masks [2][2][16].
inline size_t gqa_smem_bytes(uint32_t hpb) {
  return static_cast<size_t>(hpb) * kGqaTileBytes + 2u * kGqaTileBytes +
         static_cast<size_t>(hpb) * 2048u + 256u;
}

// Union-build scratch partition (u32 elements): per batch of `nb` query blocks, [nb] counts then [nb][stride]
// pools then [nb][stride] masks. Returns the largest nb <= n_qb that fits `cap`, 0 when not even one fits.
inline uint32_t union_batch_blocks(size_t cap, uint64_t stride, uint32_t n_qb) {
  const uint64_t per = 2u * stride + 1u;
  const uint64_t nb = static_cast<uint64_t>(cap) / per;
  if (nb == 0u) return 0u;
  return (nb < n_qb) ? static_cast<uint32_t>(nb) : n_qb;
}

// Sparse-suffix scratch contract of `launch_qsa_prefill_sdpa_bf16_v2`, checked before the capability probe and
// before any dense-prefix launch: positions inside `qsa_v2_prefill_pos_ok` (every V2 call, dense or sparse); an
// all-dense call (pos0 + T <= budget) needs no scratch; a sparse suffix needs a non-null scratch with room for
// >= 1 block's union (a large cap never excuses a null pointer).
inline bool qsa_v2_union_scratch_ok(const void* scratch, size_t cap, uint32_t T, uint32_t pos0,
                                    uint32_t kpool, uint32_t budget) {
  if (!qsa_v2_prefill_pos_ok(T, pos0)) return false;
  const uint64_t end = static_cast<uint64_t>(pos0) + T;
  if (end <= budget) return true;
  return scratch != nullptr && kpool != 0u && union_batch_blocks(cap, end / kpool, 1u) != 0u;
}

// `cudaFuncAttributeMaxDynamicSharedMemorySize` plan for one GQA kernel instantiation on one device. `current` =
// the function's attribute, `dev_optin` = cudaDevAttrMaxSharedMemoryPerBlockOptin, `need` = this CTA's bytes.
// The attribute is a per-(device, function) global shared by every engine on the GPU, so it is only ever raised,
// to the fixed ceiling min(dev_optin, gqa_smem_bytes(kGqaMaxHpb)) (never lowered: a concurrent launch needing
// more must not lose its limit). ok = false (reject before launch) when need exceeds dev_optin or the ceiling.
struct GqaSmemAttrPlan {
  bool ok;
  bool set;   // call cudaFuncSetAttribute(value)
  int value;  // >= current when set
};
inline GqaSmemAttrPlan gqa_smem_attr_plan(int current, int dev_optin, size_t need) {
  if (dev_optin <= 0 || need > static_cast<size_t>(dev_optin)) return {false, false, 0};
  const size_t kmax = gqa_smem_bytes(kGqaMaxHpb);
  const size_t ceil =
      (static_cast<size_t>(dev_optin) < kmax) ? static_cast<size_t>(dev_optin) : kmax;
  if (need > ceil) return {false, false, 0};
  if (current >= 0 && static_cast<size_t>(current) >= need) return {true, false, current};
  const int target = static_cast<int>(ceil);
  return {true, target > current, (target > current) ? target : current};
}

// Union-build bitmap bounds, 64-bit: `n_hi` = pools of a block's last (longest) row with pos0 + q_start + q_len
// summed without u32 wrap, so the chunk loop `for (uint64_t base = 0; base < n_hi; base += kUnionChunkPools)`
// always terminates (a u32 base wraps 0xfffff000 + 4096 -> 0 when n_hi > 0xfffff000). `union_chunk_slot` = bitmap
// slot of selection `raw` in the chunk at pool `base`; >= kUnionChunkPools (skip) when raw is negative (never
// aliases a large base) or outside [base, base + kUnionChunkPools); raw < base returns kUnionChunkPools without
// relying on unsigned subtraction wrap.
QSA2_HD uint64_t union_build_n_hi(uint32_t pos0, uint32_t q_start, uint32_t q_len, uint32_t kpool) {
  return (static_cast<uint64_t>(pos0) + q_start + q_len) / kpool;
}
QSA2_HD uint64_t union_chunk_slot(int32_t raw, uint64_t base) {
  if (raw < 0) return static_cast<uint64_t>(kUnionChunkPools);
  const uint64_t u = static_cast<uint64_t>(raw);
  return (u < base) ? static_cast<uint64_t>(kUnionChunkPools) : (u - base);
}

// Union-build walk over one block's q_len x top_m selections (row-major), 64-bit so q_len * top_m never wraps
// (16 * 2^28 would wrap a u32 to 0 and publish an empty union). Entry `idx` is row r, column j, element offset
// r * top_m + j (== idx) from the block's first row.
struct UnionSelIdx {
  uint32_t r, j;
};
QSA2_HD uint64_t union_sel_entries(uint32_t q_len, uint32_t top_m) {
  return static_cast<uint64_t>(q_len) * static_cast<uint64_t>(top_m);
}
QSA2_HD UnionSelIdx union_sel_index(uint64_t idx, uint32_t top_m) {
  if (idx <= 0xFFFFFFFFull) {  // 32-bit division fast path (every realistic block)
    const uint32_t i = static_cast<uint32_t>(idx);
    const uint32_t r = i / top_m;
    return {r, i - r * top_m};
  }
  return {static_cast<uint32_t>(idx / top_m), static_cast<uint32_t>(idx % top_m)};
}
QSA2_HD size_t union_sel_offset(UnionSelIdx ix, uint32_t top_m) {
  return static_cast<size_t>(ix.r) * top_m + ix.j;
}

// One 16-row block's union cell stream: n_sel ascending pools (`pool` / `mask` from the union build, kpool cells
// each, npc = n_sel * kpool) then the causal tail [tail_lo, qbase + q_len). Stream offset `off` < total maps to
// its cell and query mask; consecutive 16-offset tiles reproduce the warp-0 merge tiles of the per-head kernel.
struct UnionBlk {
  const uint32_t* pool;
  const uint32_t* mask;
  uint32_t npc, tail_lo, qbase, q_len, kpool;
};
QSA2_HD uint32_t union_stream_total(const UnionBlk& u) {
  const uint32_t tail_end = u.qbase + u.q_len;
  return u.npc + ((tail_end > u.tail_lo) ? (tail_end - u.tail_lo) : 0u);
}
QSA2_HD uint32_t union_stream_cell(const UnionBlk& u, uint32_t off, uint32_t* mask) {
  if (off < u.npc) {
    const uint32_t pi = off / u.kpool;
    *mask = u.mask[pi];
    return u.pool[pi] * u.kpool + (off - pi * u.kpool);
  }
  const uint32_t c = u.tail_lo + (off - u.npc);
  *mask = union_tail_qmask(c, u.qbase, u.q_len, u.kpool);
  return c;
}

// longest-first issue order of one union batch of n >= 1 blocks: CTA blockIdx.x `bid` < n runs batch slot
// n - 1 - bid, so later query blocks (longer causal prefix, larger pool union) start in the grid's first wave.
// A bijection on [0, n): each slot still reads only its own u_n / u_pool / u_mask row (element offset
// slot * stride, formed in 64 bits), so every block's output is unchanged bit for bit.
QSA2_HD uint32_t union_lpt_slot(uint32_t n, uint32_t bid) {
  return n - 1u - bid;
}
QSA2_HD size_t union_slot_offset(uint32_t slot, uint32_t stride) {
  return static_cast<size_t>(slot) * stride;
}

// Self-validation of the direct launcher `launch_qsa_prefill_union_gqa` (before any CUDA call): every pointer
// non-null and Q / K / V 16-byte aligned for the 16-byte cp.async (`ptrs_ok`), top_m > 0 with the selection byte
// extent T * top_m * 4 within PTRDIFF_MAX, T, kpool, nq, nkv > 0, nq % nkv == 0 (gqa = nq / nkv), nq <= 65535, positions inside
// `qsa_v2_prefill_pos_ok`, the union stride (pos0 + T) / kpool within u32, the scratch byte extent
// (scratch_cap * 4) within PTRDIFF_MAX and room for at least one block's union.
inline bool union_gqa_args_ok(bool ptrs_ok, size_t scratch_cap, uint32_t T, uint32_t pos0,
                              uint32_t nq, uint32_t nkv, uint32_t kpool, uint32_t top_m) {
  if (!ptrs_ok || T == 0u || kpool == 0u || nq == 0u || nkv == 0u || nq % nkv != 0u || nq > 65535u)
    return false;
  if (top_m == 0u ||
      union_sel_entries(T, top_m) > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(int32_t))
    return false;
  if (!qsa_v2_prefill_pos_ok(T, pos0)) return false;
  if (static_cast<uint64_t>(scratch_cap) > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(uint32_t))
    return false;
  const uint64_t stride = (static_cast<uint64_t>(pos0) + T) / kpool;
  return stride <= 0xFFFFFFFFull && union_batch_blocks(scratch_cap, stride, (T + 15u) / 16u) != 0u;
}

}  // namespace q4qsa2

#if defined(ERALLM_HAS_CUDA)
// clang-format off
#include <cuda_runtime.h>
// clang-format on

namespace q4qsa2 {
// Sparse-suffix union SDPA for rows [0, T) at absolute position pos0 (every row pos0 + t + 1 > budget):
// builds each 16-row block's ascending pool union into `scratch` (reinterpreted u32, `scratch_cap` elements,
// batched when it cannot hold every block) and runs the shared-KV union MMA kernel. Arguments are pre-validated
// by `launch_qsa_prefill_sdpa_bf16_v2`; cudaErrorInvalidValue (before any launch) when the scratch cannot hold
// one block or pos0 + T is outside `qsa_v2_prefill_pos_ok`.
cudaError_t launch_qsa_prefill_union_gqa(const uint16_t* q_rot_bf16, const uint16_t* k_cache_bf16,
                                         const uint16_t* v_cache_bf16, const float* qp_gate,
                                         const int32_t* sel_pools, float* o_flat, uint32_t* scratch,
                                         size_t scratch_cap, uint32_t T, uint32_t pos0, uint32_t nq,
                                         uint32_t nkv, uint32_t kpool, uint32_t top_m,
                                         cudaStream_t stream);
const void* qsa_prefill_union_mma_kernel();  // capability probe target (union instantiation)
}  // namespace q4qsa2
#endif
