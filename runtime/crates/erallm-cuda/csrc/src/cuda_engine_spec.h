// Speculative multi-row verify (M=1..6), Delayed-Commit GDN (Q38_GDN_DC), and native Qwen4 MTP state.
#pragma once

#include "cuda_engine_state.h"
#include "mtp_chain_plan.h"
#include "verify_exact.h"

namespace trellis {
namespace smv2 {
struct Ws;
}  // namespace smv2
}  // namespace trellis

namespace erallm {

static constexpr uint32_t SPEC_M_MAX = 6u;
static constexpr uint32_t SPEC_GRAPH_SLOTS = 5u;  // M in {2, 3, 4, 5, 6}

inline int spec_m_to_graph_slot(uint32_t m) noexcept {
  switch (m) {
    case 2u:
      return 0;
    case 3u:
      return 1;
    case 4u:
      return 2;
    case 5u:
      return 3;
    case 6u:
      return 4;
    default:
      return -1;
  }
}

struct Frt1DraftState {
  bool ready = false;
  DeviceBuf<uint4> p4;                   // [g128 * V] 1-bit Hadamard sign planes
  DeviceBuf<uint16_t> s_f16;             // [g128 * V] FP16 per-group mean-abs scales
  DeviceBuf<float> sgn;                  // [D] Rademacher sign128 repeated across groups
  DeviceBuf<float> xh;                   // [D]
  DeviceBuf<float> scores;               // [V]
  DeviceBuf<float2> tg_minmax;           // [ceil(V / 256)]
  DeviceBuf<float> meta;                 // [4] (gmin, gmax, inv_scale, 0)
  DeviceBuf<uint32_t> hist;              // [2048]
  DeviceBuf<uint32_t> cut;               // [4]
  DeviceBuf<uint32_t> chunk_strict;      // [ceil(V / 1024)] deterministic strict-bin counts
  DeviceBuf<uint32_t> chunk_tie;         // [ceil(V / 1024)] deterministic tie-bin counts
  DeviceBuf<uint32_t> chunk_strict_off;  // [ceil(V / 1024)] exclusive prefix offsets
  DeviceBuf<uint32_t> chunk_tie_off;     // [ceil(V / 1024)] exclusive prefix offsets
  DeviceBuf<uint32_t> cand;              // [128]
  DeviceBuf<uint32_t> uniq_blks;         // [128] canonically sorted ascending
  DeviceBuf<uint32_t> n_blks;            // [1]
  DeviceBuf<float> blk_logits;           // [128 * 128]
  DeviceBuf<float> tg_val;               // [128]
  DeviceBuf<uint32_t> tg_row;            // [128]

  Frt1DraftState() = default;
  Frt1DraftState(Frt1DraftState&&) noexcept = default;
  Frt1DraftState& operator=(Frt1DraftState&&) noexcept = default;
  Frt1DraftState(const Frt1DraftState&) = delete;
  Frt1DraftState& operator=(const Frt1DraftState&) = delete;

  void reset() noexcept {
    ready = false;
    p4.reset();
    s_f16.reset();
    sgn.reset();
    xh.reset();
    scores.reset();
    tg_minmax.reset();
    meta.reset();
    hist.reset();
    cut.reset();
    chunk_strict.reset();
    chunk_tie.reset();
    chunk_strict_off.reset();
    chunk_tie_off.reset();
    cand.reset();
    uniq_blks.reset();
    n_blks.reset();
    blk_logits.reset();
    tg_val.reset();
    tg_row.reset();
  }
};

struct MtpWeightsGpu {
  bool loaded = false;
  DeviceBuf<float> pre_fc_norm_emb;  // [D]
  DeviceBuf<float> pre_fc_norm_hid;  // [hc * D]
  HcLinearGpu fc_emb;                // [D, D] affine-8b g64
  HcLinearGpu fc_hid;                // [D, D] affine-8b g64
  DeviceBuf<float>
      fc_emb_f32;  // [D, D] FP32 dequant of fc_emb (prefill SGEMM, wave6_mtp_prefill.h)
  DeviceBuf<float> fc_hid_f32;  // [D, D] FP32 dequant of fc_hid
  LayerWeightsGpu layer;        // 1 full QSA + HC + MoE layer
  DeviceBuf<float> mx_norm;     // [hc * D]
  HcLinearGpu mx_dn;            // [hc_lr, hc * D]
  HcLinearGpu mx_up;            // [hc * D, hc_lr]

  // Dedicated MTP QSA KV + sparse indexer caches (`max_seq` slots)
  DeviceBuf<uint16_t> k_cache;  // [max_seq, nkv * hd]
  DeviceBuf<uint16_t> v_cache;  // [max_seq, nkv * hd]
  DeviceBuf<float> idx_k_raw;   // [max_seq, idx_hd]
  DeviceBuf<float> idx_k_pool;  // [max_pools, idx_hd]
};

struct SpecVerifyState {
  bool initialized = false;
  bool mtp_enabled = true;
  int32_t mtp_kv_len = 0;  // Monotonic valid KV rows in MTP cache (no holes on serial fallback)
  bool mtp_has_last_h = false;      // Whether `mtp_last_h` holds pre-mixer hidden for `pos - 1`
  uint32_t dc_pending_commit = 0u;  // Pending accepted tokens in `dc_parity ^ 1` slot
  uint32_t dc_parity = 0u;          // Active write slot (0 or 1); replay reads `dc_parity ^ 1`
  bool verify_pending = false;     // Single-use gate: true only between verify_multi_row and commit
  uint32_t verify_pending_m = 0u;  // Verified width M for the outstanding verify step
  int32_t verify_pending_pos = -1;  // Sequence position at which outstanding verify ran

  MtpWeightsGpu mtp;
  Frt1DraftState frt1;

  // 16-byte GPU control block: [0]=pos, [1]=dc_pending_commit, [2]=prev_parity, [3]=cur_parity
  DeviceBuf<int32_t> ctl_dev;
  PinnedBuf<int32_t> ctl_pin;

  // Delayed-Commit GDN ping-pong recurrence factors + conv input history (2 slots x nl)
  // Per token: norm_k [nk*dk] + delta [nv*dv] + g [nv] (~24.7 KiB/tok -> ~4.4 MiB/slot @ 30L, M=6)
  std::vector<DeviceBuf<float>> gdn_dc_k[2];
  std::vector<DeviceBuf<float>> gdn_dc_delta[2];
  std::vector<DeviceBuf<float>> gdn_dc_g[2];
  std::vector<DeviceBuf<float>> gdn_dc_qkv[2];  // [M_MAX, gdn_conv_dim]
  DeviceBuf<float> ple_dc_normed[2];            // [M_MAX, h_dim]

  // Multi-row [SPEC_M_MAX, ...] activations & scratch
  DeviceBuf<uint16_t> emb_bf16_m;
  PinnedBuf<uint16_t> emb_bf16_pin_m;
  DeviceBuf<uint16_t> ple_in_m;
  PinnedBuf<uint16_t> ple_in_pin_m;
  DeviceBuf<uint16_t> ple_eb_scaled_m;
  DeviceBuf<float> ple_keys_raw_m, ple_vals_m, ple_gated_m, ple_normed_m, ple_out_m;

  DeviceBuf<float> h_m;              // [M_MAX, h_dim]
  DeviceBuf<uint16_t> hc_normed_m;   // [M_MAX, h_dim]
  DeviceBuf<uint16_t> hc_mix_m;      // [M_MAX, hc_lr]
  DeviceBuf<uint16_t> hc_inj_m;      // [M_MAX, hc]
  DeviceBuf<uint16_t> hc_up_tmp_m;   // [M_MAX, h_dim]
  DeviceBuf<float> hc_hm_m;          // [M_MAX, h_dim]
  DeviceBuf<float> hc_xa_f32_m;      // [M_MAX, d]
  DeviceBuf<uint16_t> hc_xa_bf16_m;  // [M_MAX, d]
  DeviceBuf<float> branch_out_m;     // [M_MAX, d]

  // Multi-row GDN scratch
  DeviceBuf<float> gdn_qkv_m;       // [M_MAX, gdn_conv_dim]
  DeviceBuf<float> gdn_z_m;         // [M_MAX, gdn_val_dim]
  DeviceBuf<float> gdn_conv_out_m;  // [M_MAX, gdn_conv_dim]
  DeviceBuf<float> gdn_y_raw_m;     // [M_MAX, gdn_val_dim]
  DeviceBuf<float> gdn_out_in_m;    // [M_MAX, gdn_val_dim]
  DeviceBuf<float> gdn_a_m;         // [M_MAX, gdn_nv]
  DeviceBuf<float> gdn_b_m;         // [M_MAX, gdn_nv]

  // Multi-row QSA scratch
  DeviceBuf<float> qsa_q_m;            // [M_MAX, qsa_nq * 2 * qsa_hd]
  DeviceBuf<float> qsa_k_m;            // [M_MAX, qsa_nkv * qsa_hd]
  DeviceBuf<float> qsa_v_m;            // [M_MAX, qsa_nkv * qsa_hd]
  DeviceBuf<float> qsa_idx_m;          // [M_MAX, (idx_nh + idx_nkv) * idx_hd]
  DeviceBuf<float> qsa_q_rot_m;        // [M_MAX, qsa_nq * qsa_hd]
  DeviceBuf<float> qsa_gate_m;         // [M_MAX, qsa_nq * qsa_hd]
  DeviceBuf<float> qsa_idx_q_rot_m;    // [M_MAX, idx_nh * idx_hd]
  DeviceBuf<float> qsa_pool_scores_m;  // [M_MAX, max_pools]
  DeviceBuf<int32_t> qsa_sel_cells_m;  // [M_MAX, idx_budget + idx_kpool]
  DeviceBuf<int32_t> qsa_sel_len_m;    // [M_MAX]
  DeviceBuf<float> qsa_o_flat_m;       // [M_MAX, qsa_nq * qsa_hd]

  // Multi-row router outputs (the verify MoE dedup/scratch buffers are the `vx_*` members below)
  DeviceBuf<float> rtr_logits_m;  // [M_MAX, ne]
  DeviceBuf<float> sh_logit_m;    // [M_MAX]
  DeviceBuf<int32_t> topk_ids_m;  // [M_MAX, topk_total]
  DeviceBuf<float> topk_wts_m;    // [M_MAX, topk_total]
  DeviceBuf<float> moe_out_m;     // [SPEC_M_MAX * d]

  // Multi-row logits + argmax + max-softmax confidence
  DeviceBuf<float> logits_m;            // [SPEC_M_MAX * vocab_size]
  DeviceBuf<float> argmax_vals_m;       // [SPEC_M_MAX * 256]
  DeviceBuf<uint32_t> argmax_idxs_m;    // [SPEC_M_MAX * 256]
  DeviceBuf<float> argmax_lse_m;        // [SPEC_M_MAX * 256]
  DeviceBuf<uint32_t> verify_toks_dev;  // [SPEC_M_MAX]
  DeviceBuf<float> verify_probs_dev;    // [SPEC_M_MAX]
  PinnedBuf<uint32_t> verify_toks_pin;
  PinnedBuf<float> verify_probs_pin;

  // MTP scratch
  DeviceBuf<float> mtp_last_h;     // [h_dim] pre-mixer hidden of last committed token
  DeviceBuf<float> mtp_en;         // [SPEC_M_MAX * d]
  DeviceBuf<float> mtp_hs;         // [SPEC_M_MAX * h_dim]
  DeviceBuf<float> mtp_pe;         // [SPEC_M_MAX * d]
  DeviceBuf<float> mtp_ph;         // [SPEC_M_MAX * h_dim]
  DeviceBuf<float> mtp_h_saved;    // [h_dim] saved MTP hidden for chained d2 draft
  DeviceBuf<int32_t> mtp_pos_dev;  // [SPEC_M_MAX] eager per-row MTP QSA positions (kv == rope)

  // M=1-exact verify scratch (`verify_exact_*.cu`): split-K partials, counters, MoE dedup and per-row positions.
  DeviceBuf<float> vx_ws;          // [max_sk * VX_MAX_M * max_cols]
  DeviceBuf<uint32_t> vx_ctrs;     // [max_blks] self-resetting
  DeviceBuf<uint32_t> vx_u_count;  // [1]
  DeviceBuf<int32_t> vx_u_eids;    // [vx_max_u]
  DeviceBuf<uint32_t> vx_u_mask;   // [vx_max_u]
  DeviceBuf<float> vx_u_wt;        // [vx_max_u * VX_MAX_M]
  DeviceBuf<int32_t> vx_u_slot;    // [vx_max_u * VX_MAX_M]
  DeviceBuf<float> vx_part_gu, vx_down_x, vx_part_dn, vx_slot_out;
  DeviceBuf<uint32_t> vx_ctr_gu, vx_ctr_dn;
  uint32_t vx_max_u = 0u;
  DeviceBuf<int32_t> vx_pos_dev;  // [8] = pos + t (per-row M = 1 position for exact QSA)
  PinnedBuf<int32_t> vx_pos_pin;  // [8]

  // Wave 3 opt-in state (ADR-0003 Gate 5): buffers stay empty unless their env var is non-zero.
  int smallm_path = 0;  // `trellis_smallm_path` at init: 0 v1, 1 | 2 v2 (sm80+ or init fails)
  DeviceBuf<float> smallm_ws;       // [smv2::WS_FLOATS] split-K (v, e) partials
  DeviceBuf<uint32_t> smallm_ctrs;  // [smv2::CTR_SLOTS] self-resetting arrival counters
  uint32_t mtp_max_drafts = 2u;     // ERALLM_CUDA_MTP_MAX_DRAFTS (1..4)
  bool mtp_graph_on =
      false;  // runtime: re-armed from `mtp_graph_requested` at init / reset, cleared on a fault
  const int32_t* mtp_ctl_override = nullptr;  // set only while capturing the MTP chain-step graph
  DeviceBuf<int32_t> mtp_ctl_dev;  // [4] = [kv_base, rope_base, 0, 0]; QSA reads [0] (kv == rope)
  PinnedBuf<int32_t> mtp_ctl_pin;  // [4]
  cudaGraph_t mtp_graph = nullptr;
  cudaGraphExec_t mtp_graph_exec = nullptr;

  void destroy_mtp_graph() noexcept {
    if (mtp_graph_exec != nullptr) {
      (void)cudaGraphExecDestroy(mtp_graph_exec);
      mtp_graph_exec = nullptr;
    }
    if (mtp_graph != nullptr) {
      (void)cudaGraphDestroy(mtp_graph);
      mtp_graph = nullptr;
    }
  }

  // Static CUDA Graphs for verify widths M in {2, 3, 4, 5, 6}
  cudaGraph_t graph_verify[SPEC_GRAPH_SLOTS] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  cudaGraphExec_t graph_verify_exec[SPEC_GRAPH_SLOTS] = {nullptr, nullptr, nullptr, nullptr,
                                                         nullptr};
  bool graph_verify_captured[SPEC_GRAPH_SLOTS] = {false, false, false, false, false};

  void destroy_verify_graphs() noexcept {
    for (uint32_t i = 0u; i < SPEC_GRAPH_SLOTS; ++i) {
      if (graph_verify_exec[i] != nullptr) {
        (void)cudaGraphExecDestroy(graph_verify_exec[i]);
        graph_verify_exec[i] = nullptr;
      }
      if (graph_verify[i] != nullptr) {
        (void)cudaGraphDestroy(graph_verify[i]);
        graph_verify[i] = nullptr;
      }
      graph_verify_captured[i] = false;
    }
    destroy_mtp_graph();
  }
};

// Small-M launcher scratch view (`cuda_engine_verify.cu`) for path `mode` (normally `spec->smallm_path`,
// or a per-call override such as `smv2::head_verify_mode` / MODE_OFF for the MTP draft head). Callers
// include `trellis_smallm_mma_v2.cuh`.
trellis::smv2::Ws smallm_ws_for(ErallmCudaEngine& eng, int mode);

// Synchronizes `stream` on scope exit while armed (pinned staging buffers stay live until consumed).
// A failed sync latches `corrupted`; a successful one never clears an earlier latch (`mtpc::pin_fence_exit`).
// `chk_cuda` for the explicit FRT1 checks: a failed `ErrPolicy::Preserve` check also records its code under the
// calling thread's token on `eng.preserved_cuda` (non-allocating), so that thread's `reset()` consumes that error
// (`w6chk::reset_consuming`). `provision_preserved_cuda` runs in the public MTP draft entries' host-only preflight
// (`w6frt1::preflight_then_enter`), before their device entry: it provisions the calling thread's record slot (host
// `std::bad_alloc` propagates there, before any device call or state mutation); inner sites only `w6chk::require_slot`.
inline void provision_preserved_cuda(ErallmCudaEngine& eng) {
  w6chk::provision_slot(eng.preserved_cuda);
}
inline void chk_cuda_rec(ErallmCudaEngine& eng, cudaError_t err, const char* where,
                         w6chk::ErrPolicy pol) {
  w6chk::check_rec(CudaRtApi{}, err, where, pol, eng.preserved_cuda);
}

struct StreamPinFence {
  cudaStream_t stream;
  bool& corrupted;
  bool armed = false;
  ~StreamPinFence() {
    mtpc::pin_fence_exit(armed, corrupted,
                         [this] { return static_cast<int>(cudaStreamSynchronize(stream)); });
  }
};

}  // namespace erallm
