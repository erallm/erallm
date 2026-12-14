// Per-layer prefill bodies shared by `prefill_chunk` (main model) and `run_mtp_prefill` (MTP layer):
// Layer-1 PLE, GDN attention, QSA attention, and the HC-write + MLP HC + router + MoE + shared-expert MLP block.
// Kernel sequence is unchanged from the former inline copies; `W6M` marks are no-ops unless ERALLM_CUDA_PROFILE=1.
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "qsa_v2_kernels.cuh"
#include "prefill_fusion_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
// clang-format on

using erallm::chk_cuda;
using erallm::LayerWeightsGpu;

namespace {

template <typename T>
inline T* arena_ptr(uint8_t* base, size_t off) noexcept {
  return reinterpret_cast<T*>(base + off);
}

// Wave 6C side-stream gate: STQ GEMMs may run on `side` only on the fused STQ path (custom kernels: no cuBLAS
// handle, no shared `prefill_v_f16` unpack) and for T > 1 (T == 1 GEMVs share `dense_ws` / `dense_ctrs`). The side
// branch then shares only read-only inputs and the persistent STQ x-prep scratch, which the main stream leaves
// untouched until the join. Pure scheduling: kernels, buffers and arguments are unchanged (bit-identical).
bool prefill_side_ok(bool fused_all_t_env, uint32_t T) {
  bool fused = false;
  chk_cuda(trellis::trellis_dense_fused_all_t(fused_all_t_env, &fused),
           "trellis_dense_fused_all_t");
  return fused && T > 1u;
}

}  // namespace

size_t ErallmCudaEngine::ple_a8_dequant_elems() const {
  size_t n = 0u;
  for (const LayerWeightsGpu& lw : layers) {
    if (!lw.has_ple) continue;
    for (const erallm::HcLinearGpu* w : {&lw.ple_key_proj, &lw.ple_value_proj}) {
      if (w->is_a8) n = std::max<size_t>(n, static_cast<size_t>(w->R) * w->K);
    }
  }
  return n;
}

const uint16_t* ErallmCudaEngine::dequant_ple_w_bf16(const erallm::HcLinearGpu& w,
                                                     cudaStream_t stream) {
  if (!w.is_a8) return w.weight_bf16.ptr();
  if (static_cast<size_t>(w.R) * w.K > prefill_v_f16.count()) {
    throw std::logic_error("dequant_ple_w_bf16: affine-8 PLE projection exceeds prefill_v_f16");
  }
  chk_cuda(
      ple_a8::launch_affine8_dequant_bf16(affine8_view(w), prefill_v_f16.ptr(), w.R, w.K, stream),
      "launch_affine8_dequant_bf16(ple)");
  return prefill_v_f16.ptr();
}

void ErallmCudaEngine::run_prefill_ple(const LayerWeightsGpu& lw, uint32_t T,
                                       const uint16_t* ple_embs) {
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  uint16_t* h_bf16 = arena_ptr<uint16_t>(ab, L.h_bf16_off);
  uint16_t* ple_keys_bf = arena_ptr<uint16_t>(ab, L.ple_keys_off);
  uint16_t* ple_vals_bf = arena_ptr<uint16_t>(ab, L.ple_vals_off);
  float* ple_gated = arena_ptr<float>(ab, L.ple_gated_off);
  float* ple_normed = arena_ptr<float>(ab, L.ple_normed_off);

  // Both affine-8 projections share the `prefill_v_f16` dequant scratch: stream order keeps key's GEMM before
  // value's dequant.
  cublas_linear_bf16(ple_embs, dequant_ple_w_bf16(lw.ple_key_proj, compute_stream), ple_keys_bf, T,
                     h_dim, ple_dim, compute_stream);
  cublas_linear_bf16(ple_embs, dequant_ple_w_bf16(lw.ple_value_proj, compute_stream), ple_vals_bf,
                     T, d, ple_dim, compute_stream);
  chk_cuda(q4pre::launch_ple_gate_norm_prefill(h_bf16, ple_keys_bf, ple_vals_bf,
                                               lw.ple_norm_key.ptr(), lw.ple_norm_query.ptr(),
                                               lw.ple_norm_conv.ptr(), ple_gated, ple_normed, T, d,
                                               hc, cfg.rms_norm_eps, compute_stream),
           "launch_ple_gate_norm_prefill");
  chk_cuda(q4pre::launch_ple_dilated_conv_prefill(h_bf16, ple_gated, ple_normed,
                                                  ple_conv_state.ptr(), lw.ple_conv1d.ptr(), T,
                                                  h_dim, ple_ck, ple_dil, compute_stream),
           "launch_ple_dilated_conv_prefill");
  W6M("ple", compute_stream);
}

void ErallmCudaEngine::run_prefill_gdn_attn(const LayerWeightsGpu& lw, uint32_t l_idx, uint32_t T,
                                            bool allow_gdn_chunk) {
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  uint16_t* xa_bf = arena_ptr<uint16_t>(ab, L.xa_bf_off);
  float* xa_f = arena_ptr<float>(ab, L.xa_f_off);
  float* ba_f = arena_ptr<float>(ab, L.ba_f_off);
  float* mixed_qkv = arena_ptr<float>(ab, L.gdn_mixed_qkv_off);
  float* z_buf = arena_ptr<float>(ab, L.gdn_z_off);
  uint16_t* a_bf = arena_ptr<uint16_t>(ab, L.gdn_a_bf_off);
  uint16_t* b_bf = arena_ptr<uint16_t>(ab, L.gdn_b_bf_off);
  float* conv_out = arena_ptr<float>(ab, L.gdn_conv_out_off);
  float* g_buf = arena_ptr<float>(ab, L.gdn_g_off);
  float* beta_buf = arena_ptr<float>(ab, L.gdn_beta_off);
  float* yc_buf = arena_ptr<float>(ab, L.gdn_yc_off);
  float* out_in = arena_ptr<float>(ab, L.gdn_out_in_off);

  // Wave 6C: `z` feeds only `gdn_norm`. On the side stream its GEMM starts after prep (an earlier fork starves the
  // cuBLAS a / b GEMMs), overlaps the latency-bound recurrence and is joined before `gdn_norm`; `z_buf` lies outside
  // the aliased GDN slot and nothing on the main stream writes `xa_f` in between.
  stq_prefill_gemm(xa_f, lw.gdn_in_proj_qkv, mixed_qkv, T, compute_stream);
  // The dense (non-STQ) GEMM pair reuses one `dense_x_hilo` scratch: never on the side stream.
  const bool z_on_side =
      lw.gdn_in_proj_z.is_stq() && prefill_side_ok(kernel_env.trellis_dense_fused_all_t, T);
  if (!z_on_side) stq_prefill_gemm(xa_f, lw.gdn_in_proj_z, z_buf, T, compute_stream);
  W6M("gdn_in", compute_stream);
  cublas_linear_bf16(xa_bf, lw.gdn_in_proj_a.ptr(), a_bf, T, gdn_nv, d, compute_stream);
  cublas_linear_bf16(xa_bf, lw.gdn_in_proj_b.ptr(), b_bf, T, gdn_nv, d, compute_stream);
  W6M("gdn_ab", compute_stream);

  chk_cuda(q4pre::launch_gdn_conv_prep(mixed_qkv, gdn_conv_states[l_idx].ptr(), lw.gdn_conv1d.ptr(),
                                       conv_out, a_bf, b_bf, lw.gdn_A_log.ptr(),
                                       lw.gdn_dt_bias.ptr(), g_buf, beta_buf, T, gdn_conv_dim,
                                       gdn_ck, gdn_nk, gdn_nv, gdn_dk, gdn_dv, compute_stream),
           "launch_gdn_conv_prep");
  W6M("gdn_conv", compute_stream);
  // Fork after prep, enqueue `z` after the recurrence so the recurrence is first in line for SMs.
  // Any throw between the fork and the join drains `side.s` before unwinding (`w6c::SideDrainGuard`).
  w6c::SideDrainGuard z_drain{w6c::SideSync{&side}};
  if (z_on_side) {
    chk_cuda(side.fork_from(compute_stream), "w6c::SideStream::fork_from(gdn z)");
    z_drain.arm();
  }
  q4pre::GdnChunkScratch ck{};
  if (allow_gdn_chunk && L.gdn_ck_enabled) {
    ck.gcum = arena_ptr<double>(ab, L.gdn_ck_gcum_off);
    ck.uv = arena_ptr<float>(ab, L.gdn_ck_uv_off);
    ck.w_h = arena_ptr<uint16_t>(ab, L.gdn_ck_w_off);
    ck.sc_h = arena_ptr<uint16_t>(ab, L.gdn_ck_sc_off);
    ck.norms = arena_ptr<float>(ab, L.gdn_ck_norms_off);
    ck.flag = arena_ptr<uint8_t>(ab, L.gdn_ck_flag_off);
    ck.done = arena_ptr<uint8_t>(ab, L.gdn_ck_done_off);
    ck.cap_t = L.cap_t;
  }
  // `gdn_chunk_prefill_allowed` == false (resumed / multi-launch prefill) is deterministic exact FP32;
  // otherwise the dispatch fails fast (never FP32) when the opt-in chunk path cannot run.
  const float* gq = conv_out;
  const float* gk = conv_out + gdn_key_dim;
  const float* gv = conv_out + 2u * gdn_key_dim;
  chk_cuda(allow_gdn_chunk ? q4pre::launch_gdn_prefill_dispatch(
                                 kernel_env.gdn_chunk_pf, gq, gk, gv, g_buf, beta_buf,
                                 gdn_states[l_idx].ptr(), yc_buf, ck, T, gdn_nk, gdn_nv, gdn_dk,
                                 gdn_dv, gdn_conv_dim, gdn_conv_dim, gdn_conv_dim, compute_stream)
                           : q4pre::launch_gdn_prefill_stateful_fp32(
                                 gq, gk, gv, g_buf, beta_buf, gdn_states[l_idx].ptr(), yc_buf, T,
                                 gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_conv_dim, gdn_conv_dim,
                                 gdn_conv_dim, compute_stream),
           "launch_gdn_prefill_dispatch");
  if (z_on_side) stq_prefill_gemm(xa_f, lw.gdn_in_proj_z, z_buf, T, side.s);
  W6M("gdn_core", compute_stream);
  if (z_on_side) {
    chk_cuda(side.join_into(compute_stream), "w6c::SideStream::join_into(gdn z)");
    z_drain.disarm();
  }
  // For T >= 2 (the x-prep GEMM route) and shapes inside `gdn_norm_prep_plan`, the gated norm is fused
  // into gdn_out's STQ input prep (same x-prep / row-scale bits, no FP32 `out_in` round trip); otherwise the two
  // former launches. Both routes feed `stq_prefill_gemm_prepped` / the T == 1 GEMV identical inputs.
  uint16_t* x_prep = arena_ptr<uint16_t>(ab, L.stq_x_prep_off);
  float* row_scales = arena_ptr<float>(ab, L.stq_row_scales_off);
  const erallm::StqMatrixGpu& wo = lw.gdn_out_proj;
  if (T >= 2u && wo.is_stq() &&
      pfuse::gdn_norm_prep_plan(yc_buf, z_buf, lw.gdn_norm.ptr(), wo.suh_f16.ptr(), x_prep,
                                row_scales, T, gdn_nv, gdn_dv, wo.K) == pfuse::GnpVerdict::launch) {
    chk_cuda(pfuse::launch_gdn_norm_prep(yc_buf, z_buf, lw.gdn_norm.ptr(), wo.suh_f16.ptr(), x_prep,
                                         row_scales, T, gdn_nv, gdn_dv, wo.K, cfg.rms_norm_eps,
                                         compute_stream),
             "pfuse::launch_gdn_norm_prep");
    W6M("gdn_norm", compute_stream);
    stq_prefill_gemm_prepped(wo, ba_f, T, compute_stream);
  } else {
    chk_cuda(q4pre::launch_rms_gated_sigmoid_2d(yc_buf, z_buf, lw.gdn_norm.ptr(), out_in, T, gdn_nv,
                                                gdn_dv, cfg.rms_norm_eps, compute_stream),
             "launch_rms_gated_sigmoid_2d");
    W6M("gdn_norm", compute_stream);
    stq_prefill_gemm(out_in, wo, ba_f, T, compute_stream);
  }
  W6M("gdn_out", compute_stream);
}

void ErallmCudaEngine::run_prefill_qsa_attn(const LayerWeightsGpu& lw, uint16_t* k_cache,
                                            uint16_t* v_cache, float* idx_k_raw, float* idx_k_pool,
                                            uint32_t T, uint32_t pos0) {
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  float* xa_f = arena_ptr<float>(ab, L.xa_f_off);
  float* ba_f = arena_ptr<float>(ab, L.ba_f_off);
  float* qp = arena_ptr<float>(ab, L.qsa_qp_off);
  float* kp = arena_ptr<float>(ab, L.qsa_kp_off);
  float* vp = arena_ptr<float>(ab, L.qsa_vp_off);
  float* idx_qk = arena_ptr<float>(ab, L.qsa_idx_qk_off);
  uint16_t* q_rot_bf16 = arena_ptr<uint16_t>(ab, L.qsa_q_rot_off);
  float* idx_q_rot = arena_ptr<float>(ab, L.qsa_idx_q_rot_off);
  int32_t* sel_pools_buf = arena_ptr<int32_t>(ab, L.qsa_sel_pools_off);
  float* o_flat = arena_ptr<float>(ab, L.qsa_o_flat_off);

  stq_prefill_gemm(xa_f, lw.qsa_q_proj, qp, T, compute_stream);
  stq_prefill_gemm(xa_f, lw.qsa_k_proj, kp, T, compute_stream);
  stq_prefill_gemm(xa_f, lw.qsa_v_proj, vp, T, compute_stream);
  stq_prefill_gemm(xa_f, lw.qsa_index_qk_proj, idx_qk, T, compute_stream);
  W6M("qsa_in", compute_stream);

  chk_cuda(q4pre::launch_qsa_prefill_rope_kv_write(
               qp, kp, vp, idx_qk, lw.qsa_q_norm.ptr(), lw.qsa_k_norm.ptr(),
               lw.qsa_idx_k_norm.ptr(), cos_gpu.ptr(), sin_gpu.ptr(), q_rot_bf16, k_cache, v_cache,
               idx_k_raw, idx_k_pool, T, pos0, qsa_nq, qsa_nkv, qsa_hd, rot_dim, idx_nh, idx_hd,
               idx_kpool, cfg.rms_norm_eps, compute_stream),
           "launch_qsa_prefill_rope_kv_write");
  W6M("qsa_rope", compute_stream);

  const uint32_t seq_tot = pos0 + T;
  const int32_t* sel_pools_ptr = nullptr;
  uint32_t* union_scratch =
      nullptr;  // the score scratch is dead after selection: reused for the pool unions
  size_t union_cap = 0u;
  if (seq_tot > idx_budget) {
    float* v2_scores = ensure_qsa_v2_scores(T, pos0);
    if (v2_scores != nullptr) {
      union_scratch = reinterpret_cast<uint32_t*>(v2_scores);
      union_cap = qsa_v2_scores.count();
    }
    chk_cuda(q4pre::launch_qsa_prefill_idx_q_rope(idx_qk, lw.qsa_idx_q_norm.ptr(), cos_gpu.ptr(),
                                                  sin_gpu.ptr(), idx_q_rot, T, pos0, idx_nh, idx_hd,
                                                  rot_dim, cfg.rms_norm_eps, compute_stream),
             "launch_qsa_prefill_idx_q_rope");
    chk_cuda(q4pre::launch_qsa_prefill_select_pools(
                 idx_q_rot, idx_k_pool, sel_pools_buf, T, pos0, idx_nh, idx_hd, idx_kpool,
                 idx_budget, qsa_v2_on, v2_scores, qsa_v2_scores.count(), compute_stream),
             "launch_qsa_prefill_select_pools");
    sel_pools_ptr = sel_pools_buf;
    W6M("qsa_idx", compute_stream);
  }

  chk_cuda(q4pre::launch_qsa_prefill_sdpa_bf16(q_rot_bf16, k_cache, v_cache, qp, sel_pools_ptr,
                                               o_flat, T, pos0, qsa_nq, qsa_nkv, qsa_hd, idx_kpool,
                                               idx_budget, qsa_v2_on, !kernel_env.qsa_mma,
                                               union_scratch, union_cap, compute_stream),
           "launch_qsa_prefill_sdpa_bf16");
  W6M("qsa_attn", compute_stream);
  stq_prefill_gemm(o_flat, lw.qsa_o_proj, ba_f, T, compute_stream);
  W6M("qsa_out", compute_stream);
}

bool ErallmCudaEngine::run_prefill_mlp(const LayerWeightsGpu& lw, uint32_t T, uint32_t max_tiles,
                                       const float* next_norm) {
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  uint16_t* h_bf16 = arena_ptr<uint16_t>(ab, L.h_bf16_off);
  uint16_t* hc_normed = arena_ptr<uint16_t>(ab, L.hc_normed_off);
  uint16_t* hc_mix = arena_ptr<uint16_t>(ab, L.hc_mix_off);
  uint16_t* hc_up_out = arena_ptr<uint16_t>(ab, L.hc_up_out_off);
  uint16_t* xa_bf = arena_ptr<uint16_t>(ab, L.xa_bf_off);
  uint16_t* inj_bf = arena_ptr<uint16_t>(ab, L.inj_bf_off);
  float* xa_f = arena_ptr<float>(ab, L.xa_f_off);
  float* ba_f = arena_ptr<float>(ab, L.ba_f_off);

  // Attn HC4 write & MLP HC4 forward
  const bool mlp_normed = hc_write_prefill(h_bf16, ba_f, inj_bf, T, lw.hm_norm.ptr(), hc_normed,
                                           "launch_hc_write_bf16_2d(attn)");
  hc_forward_bf16_prefill(h_bf16, lw.hm_norm.ptr(), lw.hm_dn, lw.hm_up, lw.hm_inj.ptr(), hc_normed,
                          hc_mix, hc_up_out, xa_bf, xa_f, inj_bf, T, compute_stream, mlp_normed);
  W6M("hc", compute_stream);

  // Shared expert prefill (zero malloc, own arena slab). Wave 6C: under `prefill_side_ok` it runs on the side
  // stream, overlapping the router + routed MoE, and is joined before `moe_sum`; otherwise inline. Kernels unchanged.
  float* sg = arena_ptr<float>(ab, L.moe_sh_gate_off);
  float* su = arena_ptr<float>(ab, L.moe_sh_up_off);
  float* smid = arena_ptr<float>(ab, L.moe_sh_mid_off);
  float* sd = arena_ptr<float>(ab, L.moe_sh_dn_off);
  const uint32_t swiglu_n = erallm::checked_pos_i32_mul(T, moe_i, "shared_expert T*moe_i");
  auto run_shared_expert = [&](cudaStream_t s) {
    stq_prefill_gemm(xa_f, lw.sh_gate, sg, T, s);
    stq_prefill_gemm(xa_f, lw.sh_up, su, T, s);
    chk_cuda(q4pre::launch_swiglu_bf16_round_f32(sg, su, smid, swiglu_n, s),
             "launch_swiglu_bf16_round_f32");
    stq_prefill_gemm(smid, lw.sh_down, sd, T, s);
  };
  const bool shared_on_side =
      lw.sh_gate.is_stq() && prefill_side_ok(kernel_env.trellis_dense_fused_all_t, T);
  w6c::SideDrainGuard shared_drain{
      w6c::SideSync{&side}};  // drains `side.s` on any throw before the join
  if (shared_on_side) {
    chk_cuda(side.fork_from(compute_stream), "w6c::SideStream::fork_from(shared expert)");
    shared_drain.arm();
    run_shared_expert(side.s);
  }

  // Zero-Sync GPU Prefill MoE: Router -> GPU Counting Sort -> Fused STQ-MMA (ZERO FP16 Unpack!)
  uint16_t* r_logits_bf = arena_ptr<uint16_t>(ab, L.moe_r_logits_off);
  uint16_t* sh_logits_bf = arena_ptr<uint16_t>(ab, L.moe_sh_logits_off);
  int32_t* r_idx_dev = arena_ptr<int32_t>(ab, L.moe_r_idx_off);
  float* r_sc_dev = arena_ptr<float>(ab, L.moe_r_sc_off);
  float* sh_g_dev = arena_ptr<float>(ab, L.moe_sh_g_off);

  cublas_linear_bf16(xa_bf, lw.w_rtr.ptr(), r_logits_bf, T, ne, d, compute_stream);
  cublas_linear_bf16(xa_bf, lw.w_sg.ptr(), sh_logits_bf, T, 1u, d, compute_stream);
  chk_cuda(q4pre::launch_moe_prefill_router_topk(r_logits_bf, sh_logits_bf, r_idx_dev, r_sc_dev,
                                                 sh_g_dev, T, ne, topk, cfg.norm_topk_prob != 0,
                                                 compute_stream),
           "launch_moe_prefill_router_topk");
  W6M("router", compute_stream);

  uint32_t* d_num_tiles = arena_ptr<uint32_t>(ab, L.moe_num_tiles_off);
  int32_t* tile_e = arena_ptr<int32_t>(ab, L.moe_tile_e_off);
  uint32_t* tile_start = arena_ptr<uint32_t>(ab, L.moe_tile_start_off);
  uint32_t* tile_len = arena_ptr<uint32_t>(ab, L.moe_tile_len_off);
  int32_t* perm_tok = arena_ptr<int32_t>(ab, L.moe_perm_tok_off);
  int32_t* perm_slot = arena_ptr<int32_t>(ab, L.moe_perm_slot_off);
  float* perm_wt = arena_ptr<float>(ab, L.moe_perm_wt_off);

  chk_cuda(trellis::launch_moe_prefill_route_tile_plan(
               r_idx_dev, r_sc_dev, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot,
               perm_wt, arena_ptr<uint32_t>(ab, L.moe_plan_cnt_off), T, ne, topk, compute_stream),
           "launch_moe_prefill_route_tile_plan");
  W6M("moe_plan", compute_stream);

  int moe_v2_mode = 0;
  chk_cuda(trellis::trellis_prefill_v2_mode(kernel_env.trellis_prefill_v2, &moe_v2_mode),
           "trellis_prefill_v2_mode");
  chk_cuda(trellis::launch_trellis_moe_mma_prefill_v2(
               moe_v2_mode, xa_f, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot,
               perm_wt, lw.gate_rates.ptr(), lw.gate_trellis_p.ptr(), lw.gate_suh_p.ptr(),
               lw.gate_svh_p.ptr(), lw.up_rates.ptr(), lw.up_trellis_p.ptr(), lw.up_suh_p.ptr(),
               lw.up_svh_p.ptr(), lw.down_rates.ptr(), lw.down_trellis_p.ptr(), lw.down_suh_p.ptr(),
               lw.down_svh_p.ptr(), arena_ptr<uint16_t>(ab, L.moe_a_gate_off),
               arena_ptr<uint16_t>(ab, L.moe_a_up_off), arena_ptr<float>(ab, L.moe_sc_gate_off),
               arena_ptr<float>(ab, L.moe_sc_up_off), arena_ptr<float>(ab, L.moe_y_gate_off),
               arena_ptr<float>(ab, L.moe_y_up_off), arena_ptr<uint16_t>(ab, L.moe_a_dn_off),
               arena_ptr<float>(ab, L.moe_sc_dn_off), arena_ptr<float>(ab, L.moe_y_slots_off),
               max_tiles, d, moe_i, topk, compute_stream),
           "launch_trellis_moe_mma_prefill");
  W6M("moe_dn", compute_stream);

  if (shared_on_side) {
    chk_cuda(side.join_into(compute_stream), "w6c::SideStream::join_into(shared expert)");
    shared_drain.disarm();
  } else {
    run_shared_expert(compute_stream);
  }
  W6M("moe_shared", compute_stream);

  chk_cuda(q4pre::launch_moe_prefill_sum_shared(arena_ptr<float>(ab, L.moe_y_slots_off), sh_g_dev,
                                                sd, ba_f, T, topk, d, compute_stream),
           "launch_moe_prefill_sum_shared");
  W6M("moe_sum", compute_stream);
  const bool normed = hc_write_prefill(h_bf16, ba_f, inj_bf, T, next_norm, hc_normed,
                                       "launch_hc_write_bf16_2d(mlp)");
  W6M("hc", compute_stream);
  return normed;
}

void ErallmCudaEngine::run_prefill_qsa_moe_layer(const LayerWeightsGpu& lw, uint16_t* k_cache,
                                                 uint16_t* v_cache, float* idx_k_raw,
                                                 float* idx_k_pool, uint32_t T, uint32_t pos0,
                                                 bool run_attn_hc) {
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  if (run_attn_hc) {
    hc_forward_bf16_prefill(arena_ptr<uint16_t>(ab, L.h_bf16_off), lw.ha_norm.ptr(), lw.ha_dn,
                            lw.ha_up, lw.ha_inj.ptr(), arena_ptr<uint16_t>(ab, L.hc_normed_off),
                            arena_ptr<uint16_t>(ab, L.hc_mix_off),
                            arena_ptr<uint16_t>(ab, L.hc_up_out_off),
                            arena_ptr<uint16_t>(ab, L.xa_bf_off), arena_ptr<float>(ab, L.xa_f_off),
                            arena_ptr<uint16_t>(ab, L.inj_bf_off), T, compute_stream);
    W6M("hc", compute_stream);
  }
  run_prefill_qsa_attn(lw, k_cache, v_cache, idx_k_raw, idx_k_pool, T, pos0);
  (void)run_prefill_mlp(lw, T, L.max_moe_tiles, nullptr);
}
