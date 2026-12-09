// Persistent zero-malloc Prefill Scratch Arena (256-byte aligned sub-allocations, interval-colored).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace erallm {

// Align byte size up to 256-byte CUDA memory transaction boundary.
inline size_t align_up_256(size_t nbytes) {
  constexpr size_t kMask = 255u;
  if (nbytes > (static_cast<size_t>(-1) - kMask)) {
    throw std::runtime_error("align_up_256 overflow");
  }
  return (nbytes + kMask) & ~kMask;
}

// Single-launch gate for opt-in GDN Chunk-64 WY Ozaki-2 (R9-B1): only allow chunked GDN when starting
// at pos0 == 0 and the entire prefill_all fits in one launch (n_tokens <= max_chunk), guaranteeing
// per-call error <= 2e-3 via rewind to untouched S_0. Resumed calls (pos0 > 0) run exact FP32 from
// the prior state (which may carry <= 1e-3 WY rounding; use default =0 for bit-exact continuation).
inline constexpr bool gdn_chunk_prefill_allowed(int32_t pos0, size_t n_tokens,
                                                size_t max_chunk) noexcept {
  return pos0 == 0 && n_tokens <= max_chunk;
}

// Single source of truth shared by arena sizing (`compute_prefill_arena_layout`, `ensure_prefill_arena`)
// and kernel dispatch (`launch_gdn_prefill_dispatch`) so FP32-routed shapes (e.g. HV > 65535 or HV % HK != 0)
// never reserve WY chunk scratch (R12-M1).
inline constexpr bool gdn_chunk_shape_eligible(uint32_t T, uint32_t hk, uint32_t hv, uint32_t dk,
                                               uint32_t dv) noexcept {
  return T >= 64u && (dk == 64u || dk == 128u) && dv >= 64u && (dv % 64u) == 0u && hk != 0u &&
         hv != 0u && (hv % hk) == 0u && hv <= 65535u;
}

// Compute exact byte offsets for one prefill chunk `T` using interval coloring:
//   - Persistent layer lifetime: `h_bf16`, `hc_normed`, `hc_mix`, `hc_up_out`, `xa_bf`, `inj_bf`, `xa_f`, `ba_f`, `emb_dev`, `ple_embs`
//   - Shared transient slab (`transient_off..total_bytes`), reused disjointly across:
//       (A) Layer-1 PLE prefill (`ple_keys_bf`, `ple_vals_bf`, `ple_gated`, `ple_normed`)
//       (B) GDN attention (`mixed_qkv`, `conv_out`, `z_buf`, `yc_buf`, `g_buf`, `beta_buf`, `a_bf`, `b_bf`, `out_in`)
//       (C) QSA attention (`qp`, `kp`, `vp`, `idx_qk`, `q_rot_bf16`, `idx_q_rot`, `sel_pools`, `o_flat`)
//       (D) Fused STQ-MMA MoE (`r_logits_bf`, `sh_logits_bf`, `r_idx`, `r_sc`, `sh_g`, routing plan,
//           `a_gate_f16`, `a_up_f16`, `sc_gate`, `sc_up`, `y_gate_f32`, `y_up_f32`, `a_dn_f16`, `sc_dn`,
//           `y_moe_slots` [aliased over dead `a_gate/a_up`!], shared expert `sg/su/smid/sd`)
//   - Separate `stq_scratch` sub-slab (`stq_x_prep_f16`, `stq_row_scales`, `stq_y_pre_f16`) live during dense STQ GEMM calls.
struct PrefillArenaLayout {
  uint32_t cap_t = 0u;
  uint32_t max_moe_tiles = 0u;

  // Persistent across layer loop
  size_t h_bf16_off = 0u;
  size_t emb_dev_off = 0u;
  size_t ple_embs_off = 0u;
  size_t hc_normed_off = 0u;
  size_t hc_mix_off = 0u;
  size_t hc_up_out_off = 0u;
  size_t xa_bf_off = 0u;
  size_t inj_bf_off = 0u;
  size_t xa_f_off = 0u;
  size_t ba_f_off = 0u;

  // Dense STQ prefill scratch (never aliases active attention/shared outputs)
  size_t stq_x_prep_off = 0u;
  size_t stq_row_scales_off = 0u;
  size_t stq_y_pre_off = 0u;

  // Shared transient slab start
  size_t transient_base = 0u;

  // (A) PLE prefill
  size_t ple_keys_off = 0u;
  size_t ple_vals_off = 0u;
  size_t ple_gated_off = 0u;
  size_t ple_normed_off = 0u;

  // (B) GDN prefill
  size_t gdn_mixed_qkv_off = 0u;
  size_t gdn_z_off = 0u;
  size_t gdn_a_bf_off = 0u;
  size_t gdn_b_bf_off = 0u;
  size_t gdn_conv_out_off = 0u;
  size_t gdn_g_off = 0u;
  size_t gdn_beta_off = 0u;
  size_t gdn_yc_off = 0u;
  size_t gdn_out_in_off = 0u;
  // Chunk-64 WY scratch, reserved only when enabled & eligible (T >= 64), aliased over dead
  // `mixed_qkv`/`a_bf`/`b_bf` and not-yet-live `out_in`
  bool gdn_ck_enabled = false;
  size_t gdn_ck_gcum_off = 0u;
  size_t gdn_ck_uv_off = 0u;
  size_t gdn_ck_w_off = 0u;   // [2, HV, Tpad, DK] FP16 Ozaki-2 hi + lo planes of W
  size_t gdn_ck_sc_off = 0u;  // [2, HV, n_chunks, DV, DK] FP16 Ozaki-2 hi + lo chunk-start states
  size_t gdn_ck_norms_off = 0u;  // f32 [HV, n_chunks, 4] Stage-1 norms {q2, k2, w2, kd_frob}
  size_t gdn_ck_flag_off = 0u;   // u8 [HV, n_chunks] Stage-1 FP32-fallback chunk flags
  size_t gdn_ck_done_off = 0u;   // u8 [HV, DV / 32, n_chunks] Stage-2 FP32-fallback tile flags

  // (C) QSA prefill
  size_t qsa_qp_off = 0u;
  size_t qsa_kp_off = 0u;
  size_t qsa_vp_off = 0u;
  size_t qsa_idx_qk_off = 0u;
  size_t qsa_q_rot_off = 0u;
  size_t qsa_idx_q_rot_off = 0u;
  size_t qsa_sel_pools_off = 0u;
  size_t qsa_o_flat_off = 0u;

  // (D) MoE prefill (zero-sync GPU routing + fused STQ-MMA)
  size_t moe_r_logits_off = 0u;
  size_t moe_sh_logits_off = 0u;
  size_t moe_r_idx_off = 0u;
  size_t moe_r_sc_off = 0u;
  size_t moe_sh_g_off = 0u;
  size_t moe_num_tiles_off = 0u;
  size_t moe_tile_e_off = 0u;
  size_t moe_tile_start_off = 0u;
  size_t moe_tile_len_off = 0u;
  size_t moe_perm_tok_off = 0u;
  size_t moe_perm_slot_off = 0u;
  size_t moe_perm_wt_off = 0u;
  size_t moe_plan_cnt_off =
      0u;  // u32 [ceil(total_assign / 256) * 256] routing-plan chunk histograms
  size_t moe_sc_gate_off = 0u;
  size_t moe_sc_up_off = 0u;
  size_t moe_sc_dn_off = 0u;
  // Phase D1: a_gate_f16 + a_up_f16 -> Phase D2: aliased by y_moe_slots!
  size_t moe_a_gate_off = 0u;
  size_t moe_a_up_off = 0u;
  size_t moe_y_slots_off = 0u;
  // Live across D1->D2 (disjoint from a_gate/a_up/y_moe_slots): y_gate_f32, y_up_f32, a_dn_f16
  size_t moe_y_gate_off = 0u;
  size_t moe_y_up_off = 0u;
  size_t moe_a_dn_off = 0u;
  // Phase D3 (shared expert, disjoint from every routed MoE buffer: overlapped on the Wave 6C side stream)
  size_t moe_sh_gate_off = 0u;
  size_t moe_sh_up_off = 0u;
  size_t moe_sh_mid_off = 0u;
  size_t moe_sh_dn_off = 0u;

  // (E) MTP prefill input prep (aliased over transient_base after main layers finish)
  size_t mtp_en_off = 0u;
  size_t mtp_hs_off = 0u;
  size_t mtp_pe_off = 0u;
  size_t mtp_ph_off = 0u;
  size_t mtp_h_f32_off = 0u;

  size_t total_bytes = 0u;
};

struct PrefillArenaDims {
  uint32_t d = 0u, hc = 0u, h_dim = 0u, hc_lr = 0u;
  uint32_t moe_i = 0u, ne = 0u, topk = 0u;
  uint32_t gdn_nk = 1u, gdn_nv = 0u, gdn_val_dim = 0u, gdn_conv_dim = 0u, gdn_dk = 0u;
  uint32_t qsa_nq = 0u, qsa_nkv = 0u, qsa_hd = 0u, qsa_q_dim = 0u, qsa_kv_dim = 0u, qsa_o_dim = 0u;
  uint32_t idx_nh = 0u, idx_hd = 0u, idx_qk_dim = 0u, idx_top_m = 1u;
  uint32_t ple_dim = 0u;
  bool has_ple_any = false;
  bool enable_gdn_chunk = false;
};

inline size_t arena_bump(size_t& cur, size_t elems, size_t elem_bytes) {
  if (elems > 0u && elem_bytes > (static_cast<size_t>(-1) / elems)) {
    throw std::runtime_error("PrefillArena byte size overflow");
  }
  const size_t nbytes = elems * elem_bytes;
  const size_t off = cur;
  const size_t step = align_up_256(nbytes > 0u ? nbytes : 1u);
  if (cur > static_cast<size_t>(-1) - step) {
    throw std::runtime_error("PrefillArena offset overflow");
  }
  cur += step;
  return off;
}

inline PrefillArenaLayout compute_prefill_arena_layout(const PrefillArenaDims& g, uint32_t T) {
  if (T == 0u) throw std::runtime_error("PrefillArena requires T > 0");
  PrefillArenaLayout L{};
  L.cap_t = T;
  const size_t ts = static_cast<size_t>(T);
  const size_t total_assign = ts * static_cast<size_t>(g.topk);
  L.max_moe_tiles = static_cast<uint32_t>((total_assign + 63u) / 64u) + g.ne;

  size_t cur = 0u;
  L.h_bf16_off = arena_bump(cur, ts * g.h_dim, sizeof(uint16_t));
  L.emb_dev_off = arena_bump(cur, ts * g.d, sizeof(uint16_t));
  L.ple_embs_off = arena_bump(cur, g.has_ple_any ? (ts * g.ple_dim) : 1u, sizeof(uint16_t));
  L.hc_normed_off = arena_bump(cur, ts * g.h_dim, sizeof(uint16_t));
  L.hc_mix_off = arena_bump(cur, ts * g.hc_lr, sizeof(uint16_t));
  L.hc_up_out_off = arena_bump(cur, ts * g.h_dim, sizeof(uint16_t));
  L.xa_bf_off = arena_bump(cur, ts * g.d, sizeof(uint16_t));
  L.inj_bf_off = arena_bump(cur, ts * g.hc, sizeof(uint16_t));
  L.xa_f_off = arena_bump(cur, ts * g.d, sizeof(float));
  L.ba_f_off = arena_bump(cur, ts * g.d, sizeof(float));

  const uint32_t max_stq_k = std::max({g.d, g.gdn_val_dim, g.qsa_o_dim, g.moe_i});
  const uint32_t max_stq_n =
      std::max({g.d, g.gdn_conv_dim, g.gdn_val_dim, g.qsa_q_dim, g.idx_qk_dim, g.moe_i});
  L.stq_x_prep_off = arena_bump(cur, ts * max_stq_k, sizeof(uint16_t));
  L.stq_row_scales_off = arena_bump(cur, ts, sizeof(float));
  L.stq_y_pre_off = arena_bump(cur, ts * max_stq_n, sizeof(uint16_t));

  L.transient_base = cur;
  size_t peak = cur;

  // (A) PLE prefill
  if (g.has_ple_any) {
    size_t p = L.transient_base;
    L.ple_keys_off = arena_bump(p, ts * g.h_dim, sizeof(uint16_t));
    L.ple_vals_off = arena_bump(p, ts * g.d, sizeof(uint16_t));
    L.ple_gated_off = arena_bump(p, ts * g.h_dim, sizeof(float));
    L.ple_normed_off = arena_bump(p, ts * g.h_dim, sizeof(float));
    peak = std::max(peak, p);
  }

  // (B) GDN prefill: buffers live across the recurrence first, then one aliased slot holding
  //     {mixed_qkv, a_bf, b_bf} (dead after prep) | chunk-64 WY scratch (recurrence only) | out_in (after).
  {
    size_t p = L.transient_base;
    L.gdn_z_off = arena_bump(p, ts * g.gdn_val_dim, sizeof(float));
    L.gdn_conv_out_off = arena_bump(p, ts * g.gdn_conv_dim, sizeof(float));
    L.gdn_g_off = arena_bump(p, ts * g.gdn_nv, sizeof(float));
    L.gdn_beta_off = arena_bump(p, ts * g.gdn_nv, sizeof(float));
    L.gdn_yc_off = arena_bump(p, ts * g.gdn_val_dim, sizeof(float));
    const size_t slot = p;
    size_t p_in = slot;
    L.gdn_mixed_qkv_off = arena_bump(p_in, ts * g.gdn_conv_dim, sizeof(float));
    L.gdn_a_bf_off = arena_bump(p_in, ts * g.gdn_nv, sizeof(uint16_t));
    L.gdn_b_bf_off = arena_bump(p_in, ts * g.gdn_nv, sizeof(uint16_t));
    size_t p_ck = slot;
    const uint32_t gdn_dv =
        (g.gdn_nv > 0u && (g.gdn_val_dim % g.gdn_nv) == 0u) ? (g.gdn_val_dim / g.gdn_nv) : 0u;
    const bool ck_eligible =
        g.enable_gdn_chunk && gdn_chunk_shape_eligible(T, g.gdn_nk, g.gdn_nv, g.gdn_dk, gdn_dv);
    if (ck_eligible) {
      const size_t tpad = ((ts + 63u) / 64u) * 64u;
      const size_t n_chunks = tpad / 64u;
      L.gdn_ck_enabled = true;
      L.gdn_ck_gcum_off = arena_bump(p_ck, tpad * g.gdn_nv, sizeof(double));
      L.gdn_ck_uv_off = arena_bump(p_ck, tpad * g.gdn_val_dim, sizeof(float));
      L.gdn_ck_w_off = arena_bump(p_ck, 2u * tpad * g.gdn_nv * g.gdn_dk, sizeof(uint16_t));
      L.gdn_ck_sc_off =
          arena_bump(p_ck, 2u * n_chunks * g.gdn_nv * gdn_dv * g.gdn_dk, sizeof(uint16_t));
      L.gdn_ck_norms_off = arena_bump(p_ck, n_chunks * g.gdn_nv * 4u, sizeof(float));
      L.gdn_ck_flag_off = arena_bump(p_ck, n_chunks * g.gdn_nv, sizeof(uint8_t));
      L.gdn_ck_done_off =
          arena_bump(p_ck, n_chunks * g.gdn_nv * ((gdn_dv + 31u) / 32u), sizeof(uint8_t));
    }
    size_t p_out = slot;
    L.gdn_out_in_off = arena_bump(p_out, ts * g.gdn_val_dim, sizeof(float));
    p = std::max({p_in, p_ck, p_out});
    peak = std::max(peak, p);
  }

  // (C) QSA prefill
  {
    size_t p = L.transient_base;
    L.qsa_qp_off = arena_bump(p, ts * g.qsa_q_dim, sizeof(float));
    L.qsa_kp_off = arena_bump(p, ts * g.qsa_kv_dim, sizeof(float));
    L.qsa_vp_off = arena_bump(p, ts * g.qsa_kv_dim, sizeof(float));
    L.qsa_idx_qk_off = arena_bump(p, ts * g.idx_qk_dim, sizeof(float));
    L.qsa_q_rot_off = arena_bump(p, ts * g.qsa_o_dim, sizeof(uint16_t));
    L.qsa_idx_q_rot_off = arena_bump(p, ts * g.idx_nh * g.idx_hd, sizeof(float));
    L.qsa_sel_pools_off = arena_bump(p, ts * g.idx_top_m, sizeof(int32_t));
    L.qsa_o_flat_off = arena_bump(p, ts * g.qsa_o_dim, sizeof(float));
    peak = std::max(peak, p);
  }

  // (D) MoE prefill: persistent routing metadata + aliased big activation slabs
  {
    size_t p = L.transient_base;
    L.moe_sh_g_off = arena_bump(p, ts, sizeof(float));
    L.moe_r_logits_off = arena_bump(p, ts * g.ne, sizeof(uint16_t));
    L.moe_sh_logits_off = arena_bump(p, ts, sizeof(uint16_t));
    L.moe_r_idx_off = arena_bump(p, total_assign, sizeof(int32_t));
    L.moe_r_sc_off = arena_bump(p, total_assign, sizeof(float));
    L.moe_num_tiles_off = arena_bump(p, 1u, sizeof(uint32_t));
    L.moe_tile_e_off = arena_bump(p, L.max_moe_tiles, sizeof(int32_t));
    L.moe_tile_start_off = arena_bump(p, L.max_moe_tiles, sizeof(uint32_t));
    L.moe_tile_len_off = arena_bump(p, L.max_moe_tiles, sizeof(uint32_t));
    L.moe_perm_tok_off = arena_bump(p, total_assign, sizeof(int32_t));
    L.moe_perm_slot_off = arena_bump(p, total_assign, sizeof(int32_t));
    L.moe_perm_wt_off = arena_bump(p, total_assign, sizeof(float));
    L.moe_plan_cnt_off = arena_bump(p, (total_assign + 255u) / 256u * 256u, sizeof(uint32_t));
    L.moe_sc_gate_off = arena_bump(p, total_assign, sizeof(float));
    L.moe_sc_up_off = arena_bump(p, total_assign, sizeof(float));
    L.moe_sc_dn_off = arena_bump(p, total_assign, sizeof(float));

    // Slot 1: `a_gate_f16` + `a_up_f16` (both FP16 [total_assign, D]) aliased with `y_moe_slots` (FP32 [total_assign, D])!
    // Note: sizeof(uint16_t) * 2 == sizeof(float), so exact 1:1 overlap with ZERO wasted bytes!
    const size_t slot1_start = p;
    size_t p_gu_in = slot1_start;
    L.moe_a_gate_off = arena_bump(p_gu_in, total_assign * g.d, sizeof(uint16_t));
    L.moe_a_up_off = arena_bump(p_gu_in, total_assign * g.d, sizeof(uint16_t));
    size_t p_slots = slot1_start;
    L.moe_y_slots_off = arena_bump(p_slots, total_assign * g.d, sizeof(float));
    p = std::max(p_gu_in, p_slots);

    // Slot 2: routed intermediate (`y_gate_f32`, `y_up_f32`, `a_dn_f16`).
    size_t p_routed = p;
    L.moe_y_gate_off = arena_bump(p_routed, total_assign * g.moe_i, sizeof(float));
    L.moe_y_up_off = arena_bump(p_routed, total_assign * g.moe_i, sizeof(float));
    L.moe_a_dn_off = arena_bump(p_routed, total_assign * g.moe_i, sizeof(uint16_t));

    // Slot 3: shared expert (`sg, su, smid, sd`) disjoint from every routed buffer: Wave 6C runs it on the side
    // stream concurrently with the routed MoE.
    size_t p_shared = p_routed;
    L.moe_sh_gate_off = arena_bump(p_shared, ts * g.moe_i, sizeof(float));
    L.moe_sh_up_off = arena_bump(p_shared, ts * g.moe_i, sizeof(float));
    L.moe_sh_mid_off = arena_bump(p_shared, ts * g.moe_i, sizeof(float));
    L.moe_sh_dn_off = arena_bump(p_shared, ts * g.d, sizeof(float));

    peak = std::max(peak, p_shared);
  }

  // (E) MTP prefill input prep (en [T,D], hs [T,H], pe [T,D], ph [T,H], h_f32 [T,H])
  {
    size_t p = L.transient_base;
    L.mtp_en_off = arena_bump(p, ts * g.d, sizeof(float));
    L.mtp_hs_off = arena_bump(p, ts * g.h_dim, sizeof(float));
    L.mtp_pe_off = arena_bump(p, ts * g.d, sizeof(float));
    L.mtp_ph_off = arena_bump(p, ts * g.h_dim, sizeof(float));
    L.mtp_h_f32_off = arena_bump(p, ts * g.h_dim, sizeof(float));
    peak = std::max(peak, p);
  }

  L.total_bytes = peak;
  return L;
}

}  // namespace erallm
