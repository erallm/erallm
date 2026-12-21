// Textual continuation of cuda_engine_state.h (split to satisfy the 800-line source limit).
// Included exactly once by cuda_engine_state.h; not a standalone header.

template <typename T>
class PinnedBuf {
 public:
  PinnedBuf() = default;
  ~PinnedBuf() { reset(); }

  PinnedBuf(const PinnedBuf&) = delete;
  PinnedBuf& operator=(const PinnedBuf&) = delete;

  PinnedBuf(PinnedBuf&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
    o.ptr_ = nullptr;
    o.count_ = 0;
  }

  PinnedBuf& operator=(PinnedBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = o.ptr_;
      count_ = o.count_;
      o.ptr_ = nullptr;
      o.count_ = 0;
    }
    return *this;
  }

  void alloc(size_t count) {
    reset();
    if (count == 0u) return;
    size_t nbytes = 0u;
    if (!checked_mul_size(count, sizeof(T), nbytes)) {
      throw std::runtime_error("PinnedBuf::alloc byte size overflow");
    }
    void* p = nullptr;
    chk_cuda(cudaHostAlloc(&p, nbytes, cudaHostAllocDefault), "cudaHostAlloc");
    std::memset(p, 0, nbytes);
    ptr_ = static_cast<T*>(p);
    count_ = count;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFreeHost(ptr_);
      ptr_ = nullptr;
      count_ = 0;
    }
  }

  T* ptr() { return ptr_; }
  const T* ptr() const { return ptr_; }
  size_t count() const { return count_; }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

// Storage of one dense linear `y[N] = W[N, K] x[K]`. `Stq` (trellis-w15) is the v1 layout; Recipe B checkpoints
// also carry raw BF16 trunk linears (`Bf16`, `{base}.weight` [N, K]) and an affine-8b/g64 `lm_head` (`Affine8`,
// `{base}.{weight,scales,biases}`). Non-STQ matrices have `rate_n == 0` and empty trellis / suh / svh buffers.
enum class DenseKind : uint8_t { Stq = 0, Bf16 = 1, Affine8 = 2 };

struct StqMatrixGpu {
  uint32_t K = 0;
  uint32_t N = 0;
  int32_t rate_n = 0;
  DenseKind kind = DenseKind::Stq;
  DeviceBuf<uint32_t> trellis_u32;
  DeviceBuf<uint16_t> suh_f16;
  DeviceBuf<uint16_t> svh_f16;
  DeviceBuf<uint16_t> weight_bf16;  // `Bf16`: [N, K]
  DeviceBuf<uint32_t> a8_u32;       // `Affine8`: [N, K / 4]
  DeviceBuf<uint16_t> a8_scales;    // `Affine8`: [N, K / 64] BF16
  DeviceBuf<uint16_t> a8_biases;    // `Affine8`: [N, K / 64] BF16
  bool is_stq() const { return kind == DenseKind::Stq; }
};

struct HcLinearGpu {
  bool is_a8 = false;
  uint32_t R = 0;
  uint32_t K = 0;
  DeviceBuf<uint32_t> weight_u32;
  DeviceBuf<uint16_t> scales_bf16;
  DeviceBuf<uint16_t> biases_bf16;
  DeviceBuf<uint16_t> weight_bf16;
};

// Kernel view of an affine-8 (or BF16 fallback) matrix.
inline ple_a8::Affine8View affine8_view(const HcLinearGpu& w) {
  ple_a8::Affine8View v;
  if (w.is_a8) {
    v.w_u32 = w.weight_u32.ptr();
    v.scales = w.scales_bf16.ptr();
    v.biases = w.biases_bf16.ptr();
  } else {
    v.w_bf16 = w.weight_bf16.ptr();
  }
  return v;
}

struct LayerWeightsGpu {
  bool is_linear = true;
  bool has_ple = false;

  DeviceBuf<float> ha_norm;
  HcLinearGpu ha_dn;
  HcLinearGpu ha_up;
  DeviceBuf<uint16_t> ha_inj;

  DeviceBuf<float> hm_norm;
  HcLinearGpu hm_dn;
  HcLinearGpu hm_up;
  DeviceBuf<uint16_t> hm_inj;

  DeviceBuf<uint16_t> w_rtr;
  DeviceBuf<uint16_t> w_sg;

  StqMatrixGpu gdn_in_proj_qkv;
  StqMatrixGpu gdn_in_proj_z;
  StqMatrixGpu gdn_out_proj;
  DeviceBuf<uint16_t> gdn_in_proj_a;
  DeviceBuf<uint16_t> gdn_in_proj_b;
  DeviceBuf<float> gdn_conv1d;
  DeviceBuf<float> gdn_A_log;
  DeviceBuf<float> gdn_dt_bias;
  DeviceBuf<float> gdn_norm;

  StqMatrixGpu qsa_q_proj;
  StqMatrixGpu qsa_k_proj;
  StqMatrixGpu qsa_v_proj;
  StqMatrixGpu qsa_o_proj;
  StqMatrixGpu qsa_index_qk_proj;
  DeviceBuf<float> qsa_q_norm;
  DeviceBuf<float> qsa_k_norm;
  DeviceBuf<float> qsa_idx_q_norm;
  DeviceBuf<float> qsa_idx_k_norm;

  HcLinearGpu ple_key_proj;  // [h_dim, ple_dim], affine-8 g64 kept native (BF16 fallback otherwise)
  HcLinearGpu ple_value_proj;  // [d, ple_dim], same
  DeviceBuf<float> ple_norm_key;
  DeviceBuf<float> ple_norm_query;
  DeviceBuf<float> ple_norm_conv;
  DeviceBuf<float> ple_conv1d;

  StqMatrixGpu sh_gate;
  StqMatrixGpu sh_up;
  StqMatrixGpu sh_down;

  std::vector<DeviceBuf<uint32_t>> moe_slab_trellis;
  std::vector<DeviceBuf<uint16_t>> moe_slab_suh;
  std::vector<DeviceBuf<uint16_t>> moe_slab_svh;

  DeviceBuf<int32_t> gate_rates, up_rates, down_rates;
  DeviceBuf<int64_t> gate_trellis_p, gate_suh_p, gate_svh_p;
  DeviceBuf<int64_t> up_trellis_p, up_suh_p, up_svh_p;
  DeviceBuf<int64_t> down_trellis_p, down_suh_p, down_svh_p;

  // Opt-in probit routing: this layer's calibrated `sigma_l` (`0` = hard top-K + dead-slot sentinel; always `0` for
  // the MTP layer). Read only when the engine's `probit_on`; a scalar kernel argument (CUDA Graph safe).
  float probit_sigma = 0.0f;
  // `true` for trunk layers `0..nl` (counted in `probit_stats_dev`); `false` for the MTP draft layer.
  bool probit_is_trunk = false;
};

struct HeadWeightsGpu {
  DeviceBuf<float> hc_norm;
  HcLinearGpu hc_dn;
  HcLinearGpu hc_up;
  StqMatrixGpu lm_head;
};

// Double-buffered async PLE 4 KiB pinned Host -> GPU DMA streamer (implemented in `cuda_engine_decode.cu`).
class AsyncPleCudaStreamer {
 public:
  AsyncPleCudaStreamer() = default;
  ~AsyncPleCudaStreamer() { destroy(); }
  AsyncPleCudaStreamer(const AsyncPleCudaStreamer&) = delete;
  AsyncPleCudaStreamer& operator=(const AsyncPleCudaStreamer&) = delete;

  void init(VramTracker* tracker, void* host_ctx, ErallmPleStepBatchBf16Fn ple_cb,
            uint32_t ple_embed_dim);
  void destroy() noexcept;
  void sync_and_reset_slots();
  int enqueue_token(uint32_t token_id);
  const uint16_t* acquire_on_compute_stream(int slot, cudaStream_t compute_stream);
  void mark_consumed(int slot, cudaStream_t compute_stream);
  const uint16_t* dev_buf_ptr(int slot) const noexcept {
    return (slot >= 0 && slot < 2) ? dev_bufs_[slot].ptr() : nullptr;
  }

 private:
  bool initialized_ = false;
  void* host_ctx_ = nullptr;
  ErallmPleStepBatchBf16Fn ple_cb_ = nullptr;
  uint32_t ple_embed_dim_ = 2048u;
  cudaStream_t copy_stream_ = nullptr;
  PinnedBuf<uint16_t> host_bufs_[2];
  DeviceBuf<uint16_t> dev_bufs_[2];
  cudaEvent_t ready_events_[2] = {nullptr, nullptr};
  cudaEvent_t consumed_events_[2] = {nullptr, nullptr};
  bool has_ready_[2] = {false, false};
  bool has_consumed_[2] = {false, false};
  int state_[2] = {0, 0};
  int next_slot_ = 0;
};

// Allocate 3 contiguous 256-byte-aligned GPU slabs (`trellis`, `suh`, `svh`) for a layer's
// validated MoE bit-groups, upload every slice, populate per-expert pointer tables, and transfer
// slab ownership to `lw`.
inline void upload_coalesced_moe_slices(
    VramTracker& vram, LayerWeightsGpu& lw, const std::vector<MoeGroupSliceSpec>& specs,
    std::vector<int32_t>& g_rates, std::vector<int64_t>& g_tr_p, std::vector<int64_t>& g_su_p,
    std::vector<int64_t>& g_sv_p, std::vector<int32_t>& u_rates, std::vector<int64_t>& u_tr_p,
    std::vector<int64_t>& u_su_p, std::vector<int64_t>& u_sv_p, std::vector<int32_t>& d_rates,
    std::vector<int64_t>& d_tr_p, std::vector<int64_t>& d_su_p, std::vector<int64_t>& d_sv_p) {
  if (specs.empty()) return;
  const MoeLayerSlabPlan plan = plan_moe_layer_slabs(specs);

  DeviceBuf<uint32_t> tr_slab;
  DeviceBuf<uint16_t> su_slab;
  DeviceBuf<uint16_t> sv_slab;
  tr_slab.alloc(&vram, plan.total_tr_u32, true);
  su_slab.alloc(&vram, plan.total_su_u16, true);
  sv_slab.alloc(&vram, plan.total_sv_u16, true);

  for (size_t i = 0u; i < specs.size(); ++i) {
    const MoeGroupSliceSpec& sp = specs[i];
    const MoeGroupSliceLayout& sl = plan.slices[i];
    uint32_t* const tr_dst = tr_slab.ptr() + sl.tr_off_u32;
    uint16_t* const su_dst = su_slab.ptr() + sl.su_off_u16;
    uint16_t* const sv_dst = sv_slab.ptr() + sl.sv_off_u16;
    w6chk::device_upload(CudaRtApi{}, tr_dst, sp.tr->data, sp.tr->nbytes, w6chk::ErrPolicy::Clear);
    w6chk::device_upload(CudaRtApi{}, su_dst, sp.su->data, sp.su->nbytes, w6chk::ErrPolicy::Clear);
    w6chk::device_upload(CudaRtApi{}, sv_dst, sp.sv->data, sp.sv->nbytes, w6chk::ErrPolicy::Clear);

    auto* rates_v = (sp.proj == 0u) ? &g_rates : (sp.proj == 1u ? &u_rates : &d_rates);
    auto* tr_pv = (sp.proj == 0u) ? &g_tr_p : (sp.proj == 1u ? &u_tr_p : &d_tr_p);
    auto* su_pv = (sp.proj == 0u) ? &g_su_p : (sp.proj == 1u ? &u_su_p : &d_su_p);
    auto* sv_pv = (sp.proj == 0u) ? &g_sv_p : (sp.proj == 1u ? &u_sv_p : &d_sv_p);
    for (uint32_t e_i = 0u; e_i < sp.eg; ++e_i) {
      rates_v->push_back(sp.rate_n);
      tr_pv->push_back(reinterpret_cast<int64_t>(tr_dst + e_i * sl.tr_per_e_u32));
      su_pv->push_back(reinterpret_cast<int64_t>(su_dst + e_i * sl.su_per_e_u16));
      sv_pv->push_back(reinterpret_cast<int64_t>(sv_dst + e_i * sl.sv_per_e_u16));
    }
  }
  lw.moe_slab_trellis.push_back(std::move(tr_slab));
  lw.moe_slab_suh.push_back(std::move(su_slab));
  lw.moe_slab_svh.push_back(std::move(sv_slab));
}

struct SpecVerifyState;

}  // namespace erallm

struct ErallmCudaEngine {
  bool cuda_initialized = false;
  bool engine_corrupted = false;
  w6chk::PreservedCudaTable<cudaError_t>
      preserved_cuda;  // per-thread Preserve pending errors, consumed by reset()
  ErallmCudaEngine* deferred_next =
      nullptr;  // deferred-teardown queue link (destroy could not select the device)
  uint64_t engine_instance_id = 0u;
  int32_t device_id = 0;
  int32_t max_seq = 4096;
  int32_t pos = 0;
  bool cuda_graph_enabled = true;
  bool qsa_v2_on =
      false;  // resolved from `ERALLM_CUDA_QSA_V2` (`Tri::Auto` default ON on eligible SM80+)
  bool wave5_hc_prefill_on =
      false;  // `ERALLM_CUDA_WAVE5_HC_PREFILL` parsed per engine init (default OFF)
  bool vx_audit_on =
      false;  // `ERALLM_CUDA_VERIFY_AUDIT` (default OFF): verify vs serial M = 1 audit
  bool profile_on = false;  // `ERALLM_CUDA_PROFILE` (default OFF): CUDA-event buckets, forces eager
  std::unique_ptr<w6prof::Profiler> profiler;
  uint32_t mtp_max_drafts_cfg =
      2u;  // `ERALLM_CUDA_MTP_MAX_DRAFTS` (1..4, default 2), strict parse per engine init
  bool mtp_graph_requested =
      false;  // `ERALLM_CUDA_MTP_GRAPH` (default OFF), strict parse per engine init
  bool mtp_enabled_cfg =
      true;  // `ERALLM_CUDA_MTP` (default ON), strict parse per engine init (preflight)
  w6env::Tri frt1_draft_cfg =
      w6env::Tri::Auto;             // `ERALLM_CUDA_FRT1_DRAFT`, parsed once by the preflight
  bool wave5_l2_stream_on = false;  // `ERALLM_CUDA_WAVE5_L2_STREAM` (default OFF, SM80+ when ON)
  bool wave5_hc_splitk_on = false;  // `ERALLM_CUDA_WAVE5_HC_SPLITK` (default OFF, SM80+ when ON)
  w6env::KernelEnv
      kernel_env;  // kernel-routing toggles, strict parse per engine init (wave6_env.h)
  int trellis_prefill_v2_mode_on =
      0;  // resolved from `ERALLM_CUDA_TRELLIS_PREFILL_V2` (`Auto` -> 1 on SM80+, 0 on pre-SM80)
  bool trellis_dense_fused_all_t_on =
      false;  // resolved from `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T` (`Auto` coupled to v2)

  ErallmCudaModelConfig cfg{};
  void* host_ctx = nullptr;
  ErallmEmbedLookupBf16Fn embed_lookup_bf16 = nullptr;
  ErallmPleStepBatchBf16Fn ple_step_batch_bf16 = nullptr;
  float ple_weight_scale = 1.0f;

  erallm::VramTracker vram;
  size_t host_ram_ple_embed_bytes = 0;

  uint32_t nl = 0, d = 0, hc = 0, h_dim = 0, hc_lr = 0;
  uint32_t moe_i = 0, ne = 0, topk = 0, topk_total = 0;
  uint32_t gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_ck = 0;
  uint32_t gdn_key_dim = 0, gdn_val_dim = 0, gdn_conv_dim = 0;
  uint32_t qsa_nq = 0, qsa_nkv = 0, qsa_hd = 0, rot_dim = 0;
  uint32_t idx_nh = 0, idx_nkv = 1, idx_hd = 0, idx_kpool = 4, idx_budget = 2048;
  uint32_t ple_ck = 4, ple_dil = 3, ple_hist_len = 9, ple_dim = 2048;
  uint32_t vocab_size = 0;
  uint32_t max_pools = 1;
  uint32_t qsa_split_s = 32;
  uint32_t sk_gdn_in = 1, sk_gdn_out = 1, sk_qsa_in = 1, sk_qsa_out = 1, sk_lm = 1;
  uint32_t sk_gu = 4, sk_dn = 4;
  uint32_t moe_bmm_bucket = 64;
  // Opt-in probit routing (`_v5` view): `topk = 8 + 1` routed slots, `probit_tau` > 0, optional cheap / C1 taper.
  bool probit_on = false;
  float probit_tau = 0.0f;
  uint32_t probit_flags = 0u;  // kernel flags only: ERALLM_CUDA_PROBIT_FLAG_{CHEAP,TAPER}
  float probit_taper_lo = 0.0f;
  bool probit_stats_print = false;
  erallm::DeviceBuf<unsigned long long>
      probit_stats_dev;  // [extra_dispatches, total_token_layers] when probit_on
  erallm::PinnedBuf<unsigned long long> probit_stats_pin;
  bool hc_a8_ok = false;
  bool has_ple_any = false;
  bool has_ple_l1 = false;

  cudaStream_t compute_stream = nullptr;
  w6c::SideStream side;  // Wave 6C prefill shared-expert overlap stream (wave6c_side_stream.h)
  cublasHandle_t cublas = nullptr;
  cudaGraph_t graph_l0 = nullptr;
  cudaGraphExec_t graph_l0_exec = nullptr;
  cudaGraph_t graph_tail[2] = {nullptr, nullptr};
  cudaGraphExec_t graph_tail_exec[2] = {nullptr, nullptr};
  bool graphs_captured = false;

  std::vector<erallm::LayerWeightsGpu> layers;
  erallm::HeadWeightsGpu head;

  erallm::DeviceBuf<float> cos_gpu, sin_gpu;
  std::vector<erallm::DeviceBuf<float>> gdn_states;
  std::vector<erallm::DeviceBuf<float>> gdn_conv_states;
  std::vector<erallm::DeviceBuf<uint16_t>> qsa_k_caches;
  std::vector<erallm::DeviceBuf<uint16_t>> qsa_v_caches;
  std::vector<erallm::DeviceBuf<float>> idx_k_raw_caches;
  std::vector<erallm::DeviceBuf<float>> idx_k_pool_caches;
  erallm::DeviceBuf<float> ple_conv_state;

  erallm::DeviceBuf<int32_t> pos_buf;
  erallm::DeviceBuf<uint16_t> emb_bf16_dev;
  erallm::DeviceBuf<float> h_buf;
  erallm::DeviceBuf<uint16_t> ple_in_buf;
  erallm::DeviceBuf<uint16_t> ple_eb_scaled_buf;
  erallm::DeviceBuf<float> ple_keys_raw_buf, ple_vals_buf, ple_gated_buf, ple_normed_buf,
      ple_out_buf;

  erallm::DeviceBuf<float> gdn_qkv_buf, gdn_z_buf, gdn_conv_out, gdn_y_raw, gdn_out_in, gdn_a_buf,
      gdn_b_buf;

  erallm::DeviceBuf<float> qsa_q_buf, qsa_k_buf, qsa_v_buf, qsa_idx_buf;
  erallm::DeviceBuf<float> qsa_q_rot, qsa_gate, qsa_idx_q_rot, qsa_pool_scores;
  erallm::DeviceBuf<int32_t> qsa_sel_cells, qsa_sel_len;
  erallm::DeviceBuf<float> qsa_part_out, qsa_part_m, qsa_part_l, qsa_o_flat;

  erallm::DeviceBuf<float> branch_out;
  erallm::DeviceBuf<int32_t> topk_ids_buf;
  erallm::DeviceBuf<float> topk_wts_buf, rtr_logits_buf, sh_logit_buf;

  erallm::DeviceBuf<uint16_t> hc_normed_bf16, hc_mix_bf16, hc_inj_bf16, hc_xa_bf16, hc_up_tmp_bf16;
  erallm::DeviceBuf<float> hc_xa_f32, hc_hm_buf;
  erallm::DeviceBuf<uint16_t> hc_dequant_scratch;
  erallm::DeviceBuf<float>
      hc_dn_partials;  // Wave 5B split-K HC4 [SPEC_M_MAX, hc_lr + hc, 4] (ON only)

  erallm::DeviceBuf<float> dense_ws;
  erallm::DeviceBuf<uint32_t> dense_ctrs;
  erallm::DeviceBuf<float> partials_gu, down_x_prep, partials_dn, moe_out;
  erallm::DeviceBuf<uint32_t> counters_gu, counters_dn;

  erallm::DeviceBuf<float> logits_buf;
  erallm::DeviceBuf<float> argmax_tmp_vals;
  erallm::DeviceBuf<uint32_t> argmax_tmp_idxs;
  erallm::DeviceBuf<int64_t> next_tok_buf;

  erallm::DeviceBuf<uint16_t> prefill_v_f16;
  // Recipe B non-STQ dense linears (allocated only when the checkpoint has one, `cuda_engine_dense.cu`):
  // BF16 hi / lo activation planes of the T >= 2 prefill GEMM pair, and the separate BF16 shared-expert scratch
  // for decode / verify rows (the ragged MoE then runs routed experts only).
  bool has_non_stq_dense = false;
  erallm::DeviceBuf<uint16_t> dense_x_hilo;  // [2, max_prefill_t, max_dense_K]
  erallm::DeviceBuf<float> dense_sh_gate;    // [SPEC_M_MAX, moe_i]
  erallm::DeviceBuf<float> dense_sh_up;      // [SPEC_M_MAX, moe_i]
  erallm::DeviceBuf<float> dense_sh_out;     // [SPEC_M_MAX, d]
  erallm::DeviceBuf<float>
      qsa_v2_scores;  // lazy prefill pool scores, then pool unions (0 B unless v2 / > 4096)
  erallm::DeviceBuf<uint8_t> prefill_arena_buf;
  erallm::PrefillArenaLayout prefill_arena_layout{};
  erallm::PinnedBuf<uint16_t> prefill_emb_pin;
  erallm::PinnedBuf<uint16_t> prefill_ple_pin;
  cudaEvent_t prefill_emb_dma_ev = nullptr;
  cudaEvent_t prefill_ple_dma_ev = nullptr;
  cudaEvent_t tok_ready_ev =
      nullptr;  // decode_one: recorded after its LAST persistent write (MTP append, mtp_last_h)
  bool tok_ready_pending = false;
  bool prefill_emb_dma_pending = false;
  bool prefill_ple_dma_pending = false;

  erallm::PinnedBuf<uint16_t> embed_bf16_pin;
  erallm::PinnedBuf<float> embed_pin;
  erallm::PinnedBuf<int32_t> pos_pin;
  erallm::PinnedBuf<int64_t> next_tok_pin;
  erallm::AsyncPleCudaStreamer ple_streamer;
  std::unique_ptr<erallm::SpecVerifyState> spec;

  ~ErallmCudaEngine();

  // Load (`cuda_engine_load.cu`)
  erallm::DeviceBuf<uint16_t> upload_bf16_2d(const erallm::BundleTensorIndex& idx,
                                             const std::string& key, uint32_t expected_rows,
                                             uint32_t expected_cols);
  erallm::DeviceBuf<float> upload_bf16_1d_as_f32(const erallm::BundleTensorIndex& idx,
                                                 const std::string& key, uint32_t expected_len);
  erallm::DeviceBuf<float> upload_bf16_conv1d_as_f32(const erallm::BundleTensorIndex& idx,
                                                     const std::string& key,
                                                     uint32_t expected_channels,
                                                     uint32_t expected_klen);
  erallm::DeviceBuf<uint16_t> load_affine_as_bf16(const erallm::BundleTensorIndex& idx,
                                                  const std::string& base, uint32_t expected_rows,
                                                  uint32_t expected_cols);
  erallm::HcLinearGpu load_affine_hc(const erallm::BundleTensorIndex& idx, const std::string& base,
                                     uint32_t expected_rows, uint32_t expected_cols);
  erallm::StqMatrixGpu load_stq(const erallm::BundleTensorIndex& idx, const std::string& base,
                                uint32_t expected_K, uint32_t expected_N);
  void init_from_bundle(const ErallmCudaBundleView* view,
                        erallm::DeviceScope& dev_scope);  // enters dev_scope
  // Plus-one RMSNorm weight (one of the 12 plus-one families): FP32 `w`, or `1.0f + w` when
  // `cfg.norm_zero_centred` (Recipe B). Never used for `linear_attn.norm.weight`.
  erallm::DeviceBuf<float> upload_norm_plus_one_f32(const erallm::BundleTensorIndex& idx,
                                                    const std::string& key, uint32_t expected_len);

  // Non-STQ dense linears (`cuda_engine_dense.cu`)
  void init_dense_scratch();
  // y[m, :] = W x[m, :] for M rows (FP32 x / y, rows `ldx` / `ldy` apart); `w` must be non-STQ.
  void dense_gemv_m(const erallm::StqMatrixGpu& w, const float* x, uint32_t ldx, float* y,
                    uint32_t ldy, uint32_t M, cudaStream_t stream);
  // T-token prefill GEMM of a non-STQ matrix (T == 1: the decode GEMV; T >= 2: cuBLAS BF16 hi / lo pair).
  void dense_prefill_gemm(const float* x_f32, const erallm::StqMatrixGpu& w, float* y_out,
                          uint32_t T, cudaStream_t stream);
  // Non-STQ shared expert for M decode / verify rows: out[m] += sigmoid-gate weight (router slot `topk`) *
  // down(silu(gate x) * up x).
  void run_dense_shared_expert_m(const erallm::LayerWeightsGpu& lw, const float* x_m,
                                 const float* topk_wts_m, float* moe_out_m, uint32_t M,
                                 cudaStream_t stream);
  // Routed-expert count passed to the ragged / verify MoE kernels: `ne + 1` (shared expert fused as slot `ne`)
  // for an STQ shared expert, `ne` (slot `ne` contributes 0) for a non-STQ one.
  uint32_t moe_kernel_experts(const erallm::LayerWeightsGpu& lw) const {
    return lw.sh_gate.is_stq() ? ne + 1u : ne;
  }
  // Router dispatch (`cuda_engine_probit.cu`): the unchanged hard kernels when `!probit_on`, else the probit
  // kernels with `lw.probit_sigma`. Decode / verify / MTP: ids / wts `[M, topk + 1]` (shared expert in slot `topk`).
  cudaError_t launch_router_m(const erallm::LayerWeightsGpu& lw, const uint16_t* x_bf16_m,
                              float* logits_m, float* sh_logit_m, int32_t* ids_m, float* wts_m,
                              uint32_t M, cudaStream_t stream);
  // Prefill router (`r_idx` / `r_sc` `[T, topk]`) and combine (dead probit slots skipped, never read).
  cudaError_t launch_prefill_router(const erallm::LayerWeightsGpu& lw, const uint16_t* r_logits_bf,
                                    const uint16_t* sh_logits_bf, int32_t* r_idx, float* r_sc,
                                    float* sh_g, uint32_t T, cudaStream_t stream);
  cudaError_t launch_prefill_moe_sum(const float* y_slots, const int32_t* r_idx, const float* sh_g,
                                     const float* sd, float* out, uint32_t T,
                                     cudaStream_t stream) const;
  ErallmCudaProbitStats read_probit_stats(bool zero_after);
  void print_probit_stats(const char* phase);

  // Decode & CUDA Graphs (`cuda_engine_decode.cu`)
  void destroy_graphs() noexcept;
  const uint16_t* dequant_hc_w_bf16(const erallm::HcLinearGpu& w, cudaStream_t stream);
  // Largest affine-8 PLE projection (elements; 0 without one): `prefill_v_f16` holds its prefill BF16 dequant.
  size_t ple_a8_dequant_elems() const;
  // Prefill PLE weight as BF16: an affine-8 matrix is dequantized into `prefill_v_f16` (the exact former load-time
  // BF16 values), a BF16 fallback is returned as is.
  const uint16_t* dequant_ple_w_bf16(const erallm::HcLinearGpu& w, cudaStream_t stream);
  void run_hc_forward_decode(const float* h_in, const float* w_norm,
                             const erallm::HcLinearGpu& w_dn, const erallm::HcLinearGpu& w_up,
                             const uint16_t* w_inj, uint16_t* inj_out, float* xa_f32_out,
                             uint16_t* xa_bf16_out, bool pre_normed, cudaStream_t stream);
  bool run_layer_decode(uint32_t l_idx, bool pre_normed, const uint16_t* ple_override,
                        cudaStream_t stream);
  void run_head_decode(cudaStream_t stream, bool pre_normed = false);
  void ensure_cuda_graphs();
  void decode_one(uint32_t token_id,
                  w6guard::CorruptOnUnwind& op_latch);  // arms `op_latch` at first mutation

  // Prefill & cuBLAS (`cuda_engine_prefill.cu`)
  void cublas_linear_bf16(const uint16_t* A, const uint16_t* W, uint16_t* C, uint32_t M, uint32_t N,
                          uint32_t K, cudaStream_t stream);
  void cublas_gemm_f16_tn(const uint16_t* A, const uint16_t* V_tn, uint16_t* C, uint32_t M,
                          uint32_t N, uint32_t K, cudaStream_t stream);
  void cublas_linear_f32(const float* A, const float* W, float* C, uint32_t M, uint32_t N,
                         uint32_t K, cudaStream_t stream);
  void stq_prefill_gemm(const float* x_f32, const erallm::StqMatrixGpu& smat, float* y_out,
                        uint32_t T, cudaStream_t stream);
  // T >= 2 GEMM half of `stq_prefill_gemm`, on the arena STQ x-prep / row scales already written for `smat`.
  void stq_prefill_gemm_prepped(const erallm::StqMatrixGpu& smat, float* y_out, uint32_t T,
                                cudaStream_t stream);
  void hc_forward_bf16_prefill(const uint16_t* h_bf16, const float* w_norm,
                               const erallm::HcLinearGpu& w_dn, const erallm::HcLinearGpu& w_up,
                               const uint16_t* w_inj, uint16_t* normed_bf16, uint16_t* mix_bf16,
                               uint16_t* up_out_bf16, uint16_t* mixed_bf16, float* mixed_f32,
                               uint16_t* inj_bf16, uint32_t T, cudaStream_t stream,
                               bool pre_normed = false);
  bool hc_write_prefill(uint16_t* h_bf16, const float* ba_f, const uint16_t* inj_bf, uint32_t T,
                        const float* next_norm, uint16_t* normed_bf16, const char* site);
  void ensure_prefill_arena(uint32_t T, bool need_gdn_chunk = false);
  float* ensure_qsa_v2_scores(uint32_t T, uint32_t pos0);
  // Per-layer prefill bodies (`cuda_engine_prefill_layer.cu`)
  void run_prefill_ple(const erallm::LayerWeightsGpu& lw, uint32_t T, const uint16_t* ple_embs);
  void run_prefill_gdn_attn(const erallm::LayerWeightsGpu& lw, uint32_t l_idx, uint32_t T,
                            bool allow_gdn_chunk);
  void run_prefill_qsa_attn(const erallm::LayerWeightsGpu& lw, uint16_t* k_cache, uint16_t* v_cache,
                            float* idx_k_raw, float* idx_k_pool, uint32_t T, uint32_t pos0);
  bool run_prefill_mlp(const erallm::LayerWeightsGpu& lw, uint32_t T, uint32_t max_tiles,
                       const float* next_norm);
  void run_prefill_qsa_moe_layer(const erallm::LayerWeightsGpu& lw, uint16_t* k_cache,
                                 uint16_t* v_cache, float* idx_k_raw, float* idx_k_pool, uint32_t T,
                                 uint32_t pos0, bool run_attn_hc);
  void prefill_chunk(const uint32_t* token_ids, uint32_t T, bool run_head, bool allow_gdn_chunk,
                     w6guard::CorruptOnUnwind& op_latch);
  void prefill_all(const uint32_t* token_ids, size_t n_tokens, w6guard::CorruptOnUnwind& op_latch);

  // Reset & Host Readback (`cuda_engine_cabi_step.cu`)
  void reset();
  uint32_t read_greedy_next_token();
  void copy_logits_to_host(float* out_logits, size_t logits_len);

  // Speculative Multi-Row Verify, Delayed-Commit GDN & Native Qwen4 MTP (`cuda_engine_{verify,mtp}.cu`, `decode_frt1_draft.cu`)
  void init_spec_verify_state(const erallm::BundleTensorIndex& idx, int verify_path);
  void init_frt1_draft_state(const erallm::BundleTensorIndex& idx, w6env::Tri mode);
  void
  init_wave3_opt_in_state();  // `cuda_engine_mtp_chain.cu`: small-M v2 + MTP graph/cap (default OFF)
  void run_mtp_draft_lm_head(const float* x_f32);
  void destroy_spec_state() noexcept;
  void reset_spec_state();
  void flush_dc_gdn_commit();
  void append_mtp_kv_single(uint32_t token_id, uint32_t rope_pos);
  void append_mtp_kv_dev(const uint16_t* emb_bf16, uint32_t rope_pos);
  void run_mtp_prefill(const uint16_t* h_bf16, const uint32_t* token_ids, uint32_t T,
                       uint32_t pos0);
  void run_hc_forward_verify_m(const float* h_in, const float* w_norm,
                               const erallm::HcLinearGpu& w_dn, const erallm::HcLinearGpu& w_up,
                               const uint16_t* w_inj, uint16_t* inj_out, float* xa_f32_out,
                               uint16_t* xa_bf16_out, uint32_t M, bool pre_normed,
                               cudaStream_t stream);
  bool run_layer_verify_m(const erallm::LayerWeightsGpu& lw, uint32_t l_idx, uint32_t M,
                          bool is_mtp, uint32_t mtp_kv_base, uint32_t mtp_rope_base,
                          bool pre_normed, cudaStream_t stream);
  void run_head_verify_m(uint32_t M, bool pre_normed, cudaStream_t stream);
  vx::VxWs vx_ws_view();  // M=1-exact verify split-K scratch (`cuda_engine_verify.cu`)
  vx::VxMoeBufs vx_moe_bufs();
  void audit_verify_vs_serial(
      uint32_t M);  // cuda_engine_audit.cu (ERALLM_CUDA_VERIFY_AUDIT=1 only)
  void ensure_verify_graph(uint32_t M);
  void verify_multi_row_impl(const uint32_t* cand_tokens, uint32_t M, uint32_t* out_greedy,
                             float* out_logits, size_t logits_len);
  void verify_multi_row(const uint32_t* cand_tokens, uint32_t M, uint32_t* out_greedy);
  void verify_multi_row_logits(const uint32_t* cand_tokens, uint32_t M, float* out_logits,
                               size_t logits_len);
  void commit_spec_and_draft(
      uint32_t accepted_count, const uint32_t* accepted_greedy, uint32_t want_drafts,
      uint32_t* out_drafts, float* out_probs, size_t* out_drafts_len,
      w6guard::CorruptOnUnwind&
          commit_latch);  // arms the entry's latch before the first persistent write
  void mtp_draft_initial(uint32_t anchor_token, uint32_t want_drafts, uint32_t* out_drafts,
                         float* out_probs, size_t* out_drafts_len);
};

// Create drain + unwind disposal: `erallm::drain_deferred_engines_for_create` / `EngineUnwindDeleter` (cuda_engine_entry.h).
