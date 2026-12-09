// Host-side argument checks shared by the v1 (`trellis_smallm_mma.cu`) and v2 (`trellis_smallm_mma_v2.cu`)
// small-M launchers. Plain C++ (no CUDA types), so the CPU unit tests exercise the same predicates.
// Every failed check maps to cudaErrorInvalidValue before any kernel launch or CUDA call.
#pragma once

#include <cstddef>
#include <cstdint>

namespace trellis {
namespace smallm_check {

constexpr uint32_t M_MAX =
    8u;  // tokens per n8 MMA column tile; dedup `s_wt` / `s_slot` rows are [8]

// MoE token rows: 1 <= M <= m_stride <= 8. The dedup kernel indexes `s_wt[e][t]` / `s_slot[e][t]` and the
// gate-up / down kernels test mask bit t for every t < m_stride, so m_stride > 8 reads past a [.][8] row.
inline bool moe_rows_ok(uint32_t M, uint32_t m_stride) {
  return M > 0u && M <= m_stride && m_stride <= M_MAX;
}

// Non-null and aligned to the element type. The small-M kernels only issue scalar element loads / stores
// (trellis LDG.32 via `ld_u32_ro`, x / y FP32, suh / svh 16-bit `ld_f16_ro`): no vector access needs more.
template <typename T>
inline bool elem_ptr_ok(const T* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) % alignof(T)) == 0u;
}

// One projection: N > 0, N % 128 == 0, all four operand pointers valid.
inline bool proj_ok(uint32_t N, const uint32_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    const float* y) {
  return N > 0u && (N & 127u) == 0u && elem_ptr_ok(trellis) && elem_ptr_ok(suh) &&
         elem_ptr_ok(svh) && elem_ptr_ok(y);
}

// Shape shared by every dense small-M launch: 1 <= M <= 8, K > 0, K % 128 == 0, x_m valid.
inline bool dense_shape_ok(const float* x_m, uint32_t M, uint32_t K) {
  return M > 0u && M <= M_MAX && K > 0u && (K & 127u) == 0u && elem_ptr_ok(x_m);
}

// Batched descriptor (`BatchedDenseDesc`, templated so CPU tests can use a layout mirror): 1 <= n_projs <=
// capacity, blk_offsets[0] == 0, blk_offsets[p + 1] == blk_offsets[p] + n_cols[p] / 128 for every live p,
// and every live projection passes `proj_ok`. The kernels map grid block g to the last p with
// g >= blk_offsets[p] and read / write 128 columns at (g - blk_offsets[p]) * 128 < n_cols[p], so these
// conditions are exactly what keeps every scale read and output write in bounds.
template <class Desc>
inline bool batched_desc_ok(const float* x_m, const Desc& d, uint32_t M, uint32_t K) {
  constexpr uint32_t cap = static_cast<uint32_t>(sizeof(Desc::n_cols) / sizeof(uint32_t));
  if (!dense_shape_ok(x_m, M, K) || d.n_projs == 0u || d.n_projs > cap || d.blk_offsets[0] != 0u)
    return false;
  for (uint32_t p = 0u; p < d.n_projs; ++p) {
    if (!proj_ok(d.n_cols[p], d.trellis_p[p], d.suh_p[p], d.svh_p[p], d.y_out_p[p])) return false;
    if (d.blk_offsets[p + 1u] != d.blk_offsets[p] + (d.n_cols[p] >> 7u)) return false;
  }
  return true;
}

// Split-K scratch: when split_k > 1 both `ws` (float) and `ctrs` (uint32_t) must be non-null and aligned.
inline bool split_ws_ok(uint32_t sk, const float* ws, const uint32_t* ctrs) {
  return sk <= 1u || (elem_ptr_ok(ws) && elem_ptr_ok(ctrs));
}

// MoE dedup entry arguments (shared by `launch_trellis_moe_smallm_dedup` and top-level v1 / v2 MoE launchers).
inline bool moe_dedup_args_ok(const int32_t* topk_ids_m, const float* topk_wts_m,
                              const uint32_t* d_u_count, const int32_t* u_eids,
                              const uint32_t* u_tok_mask, const float* u_tok_wt,
                              const int32_t* u_tok_slot, uint32_t M, uint32_t ne,
                              uint32_t topk_total, uint32_t m_stride, uint32_t max_u) {
  return moe_rows_ok(M, m_stride) && ne > 0u && ne <= 256u && topk_total > 0u && max_u > 0u &&
         max_u <= 65535u && elem_ptr_ok(topk_ids_m) && elem_ptr_ok(topk_wts_m) &&
         elem_ptr_ok(d_u_count) && elem_ptr_ok(u_eids) && elem_ptr_ok(u_tok_mask) &&
         elem_ptr_ok(u_tok_wt) && elem_ptr_ok(u_tok_slot);
}

// Top-level MoE small-M arguments (shared by v1 `launch_trellis_moe_smallm` and v2 `launch_trellis_moe_smallm_v2`).
inline bool moe_args_ok(const float* xm_f, const int32_t* topk_ids_m, const float* topk_wts_m,
                        const int32_t* gate_rates, const int64_t* gate_tr_p,
                        const int64_t* gate_suh_p, const int64_t* gate_svh_p,
                        const int32_t* up_rates, const int64_t* up_tr_p, const int64_t* up_suh_p,
                        const int64_t* up_svh_p, const int32_t* down_rates,
                        const int64_t* down_tr_p, const int64_t* down_suh_p,
                        const int64_t* down_svh_p, const uint32_t* d_u_count, const int32_t* u_eids,
                        const uint32_t* u_tok_mask, const float* u_tok_wt,
                        const int32_t* u_tok_slot, const float* y_gate_u, const float* y_up_u,
                        const float* down_x_u, const float* y_dn_slots, const float* moe_out_m,
                        uint32_t M, uint32_t D, uint32_t I, uint32_t ne, uint32_t topk_total,
                        uint32_t m_stride, uint32_t max_u) {
  return moe_dedup_args_ok(topk_ids_m, topk_wts_m, d_u_count, u_eids, u_tok_mask, u_tok_wt,
                           u_tok_slot, M, ne, topk_total, m_stride, max_u) &&
         D > 0u && (D & 127u) == 0u && I > 0u && (I & 127u) == 0u && elem_ptr_ok(xm_f) &&
         elem_ptr_ok(gate_rates) && elem_ptr_ok(gate_tr_p) && elem_ptr_ok(gate_suh_p) &&
         elem_ptr_ok(gate_svh_p) && elem_ptr_ok(up_rates) && elem_ptr_ok(up_tr_p) &&
         elem_ptr_ok(up_suh_p) && elem_ptr_ok(up_svh_p) && elem_ptr_ok(down_rates) &&
         elem_ptr_ok(down_tr_p) && elem_ptr_ok(down_suh_p) && elem_ptr_ok(down_svh_p) &&
         elem_ptr_ok(y_gate_u) && elem_ptr_ok(y_up_u) && elem_ptr_ok(down_x_u) &&
         elem_ptr_ok(y_dn_slots) && elem_ptr_ok(moe_out_m);
}

}  // namespace smallm_check
}  // namespace trellis
