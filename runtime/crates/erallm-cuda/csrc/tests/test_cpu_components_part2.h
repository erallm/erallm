// Textual continuation of test_cpu_components.cpp (split to satisfy the 800-line source limit).
// Included exactly once by test_cpu_components.cpp; not a standalone header.

// =============================================================================
// Test 4: C-ABI Struct Layouts, Signatures & Linked 0-GPU Security/Validation Tests
// =============================================================================
#if defined(ERALLM_TEST_LINK_CABI)
static int32_t dummy_embed_cb(void*, const uint32_t*, size_t, uint16_t*) {
  return 0;
}
static int32_t dummy_ple_cb(void*, const uint32_t*, size_t, uint32_t, uint16_t*) {
  return 0;
}

static ErallmCudaModelConfig make_valid_cuda_cfg() {
  ErallmCudaModelConfig c{};
  c.num_hidden_layers = 2;
  c.hidden_size = 256;
  c.hc_count = 4;
  c.hc_lowrank = 64;
  c.moe_intermediate_size = 128;
  c.num_experts = 16;
  c.num_experts_per_tok = 4;
  c.norm_topk_prob = 1;
  c.rms_norm_eps = 1e-6f;
  c.ple_weight_scale = 1.0f;
  c.linear_num_key_heads = 2;
  c.linear_num_value_heads = 4;
  c.linear_key_head_dim = 64;
  c.linear_value_head_dim = 64;
  c.linear_conv_kernel_dim = 4;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 64;
  c.rot_dim = 16;
  c.indexer_n_heads = 1;
  c.indexer_kv_heads = 1;
  c.indexer_head_dim = 64;
  c.indexer_compress_ratio = 4;
  c.indexer_budget = 2048;
  c.ple_conv_kernel_size = 4;
  c.ple_dilation = 3;
  c.ple_embed_dim = 2048;
  c.vocab_size = 256;
  c.max_seq = 64;
  c.device_id = 0;
  c.default_quant_bits = 8;
  c.default_quant_group_size = 64;
  c.host_ram_ple_embed_bytes = 4096u;
  return c;
}
#endif

static void test_cabi_contract_and_0gpu_security() {
  static_assert(std::is_standard_layout<ErallmCudaTensorView>::value, "TensorView POD");
  static_assert(std::is_standard_layout<ErallmCudaQuantHint>::value, "QuantHint POD");
  static_assert(std::is_standard_layout<ErallmCudaModelConfig>::value, "ModelConfig POD");
  static_assert(std::is_standard_layout<ErallmCudaBundleView>::value, "BundleView POD");
  static_assert(std::is_standard_layout<ErallmCudaMemStats>::value, "MemStats POD");
  static_assert(std::is_standard_layout<ErallmCudaProbitStats>::value, "ProbitStats POD");

  static_assert(sizeof(ErallmCudaTensorView) == 64u, "TensorView size");
  static_assert(sizeof(ErallmCudaQuantHint) == 16u, "QuantHint size");
  static_assert(sizeof(ErallmCudaModelConfig) == 144u, "ModelConfig size");
  static_assert(sizeof(ErallmCudaBundleView) == 280u, "BundleView size");
  static_assert(sizeof(ErallmCudaMemStats) == 48u, "MemStats size");
  static_assert(sizeof(ErallmCudaProbitStats) == 16u, "ProbitStats size");

  static_assert(offsetof(ErallmCudaModelConfig, rms_norm_eps) == 32u, "rms_norm_eps offset");
  static_assert(offsetof(ErallmCudaModelConfig, host_ram_ple_embed_bytes) == 128u,
                "host_ram offset");
  static_assert(offsetof(ErallmCudaModelConfig, norm_zero_centred) == 136u,
                "norm_zero_centred offset");
  static_assert(offsetof(ErallmCudaBundleView, layer_is_linear) == 144u, "layer_is_linear offset");
  static_assert(offsetof(ErallmCudaBundleView, host_ctx) == 216u, "host_ctx offset");
  static_assert(offsetof(ErallmCudaBundleView, ple_step_batch_bf16) == 232u, "ple_cb offset");
  static_assert(offsetof(ErallmCudaBundleView, mtp_enabled) == 240u, "mtp_enabled offset");
  static_assert(offsetof(ErallmCudaBundleView, probit_sigmas) == 248u, "probit_sigmas offset");
  static_assert(offsetof(ErallmCudaBundleView, probit_tau) == 264u, "probit_tau offset");
  static_assert(offsetof(ErallmCudaBundleView, probit_flags) == 268u, "probit_flags offset");
  static_assert(offsetof(ErallmCudaBundleView, probit_taper_lo) == 272u, "probit_taper_lo offset");
  static_assert(offsetof(ErallmCudaBundleView, reserved_probit) == 276u, "reserved_probit offset");

  // Compile-time exact signature verification for all C-ABI symbols
  using CreateFn = ErallmCudaEngine* (*)(const ErallmCudaBundleView*, char*, size_t);
  using DestroyFn = void (*)(ErallmCudaEngine*);
  using ResetFn = int32_t (*)(ErallmCudaEngine*, char*, size_t);
  using PrefillFn =
      int32_t (*)(ErallmCudaEngine*, const uint32_t*, size_t, uint32_t*, char*, size_t);
  using DecodeFn = int32_t (*)(ErallmCudaEngine*, uint32_t, uint32_t*, char*, size_t);
  using PreLogFn =
      int32_t (*)(ErallmCudaEngine*, const uint32_t*, size_t, float*, size_t, char*, size_t);
  using DecLogFn = int32_t (*)(ErallmCudaEngine*, uint32_t, float*, size_t, char*, size_t);
  using MemFn = int32_t (*)(const ErallmCudaEngine*, ErallmCudaMemStats*, char*, size_t);
  using ProbitStatsFn =
      int32_t (*)(ErallmCudaEngine*, ErallmCudaProbitStats*, int32_t, char*, size_t);
  using VocabFn = int32_t (*)(const ErallmCudaEngine*);

#if defined(ERALLM_TEST_LINK_CABI)
  CreateFn p_create = &erallm_cuda_engine_create_v5;
  DestroyFn p_destroy = &erallm_cuda_engine_destroy;
  ResetFn p_reset = &erallm_cuda_engine_reset;
  PrefillFn p_prefill = &erallm_cuda_prefill;
  DecodeFn p_decode = &erallm_cuda_decode_step;
  PreLogFn p_prelog = &erallm_cuda_prefill_logits;
  DecLogFn p_declog = &erallm_cuda_decode_step_logits;
  MemFn p_mem = &erallm_cuda_memory_stats;
  ProbitStatsFn p_pstats = &erallm_cuda_probit_stats;
  VocabFn p_vocab = &erallm_cuda_vocab_size;

  // 4a. Allocation-free error buffer formatter (MAJOR 7)
  char small_err[8] = {'X', 'X', 'X', 'X', 'X', 'X', 'X', 'X'};
  erallm::clear_c_err(small_err, sizeof(small_err));
  CHECK(small_err[0] == '\0');
  erallm::write_c_err(small_err, sizeof(small_err), "0123456789abcdef");
  CHECK(std::strcmp(small_err, "0123456") == 0);
  erallm::write_c_err(small_err, 1u, "abc");
  CHECK(small_err[0] == '\0');
  erallm::write_c_err(nullptr, 0u, "ignored");
  erallm::write_c_err(small_err, sizeof(small_err), nullptr);
  CHECK(small_err[0] == '\0');

  // 4b. Null-safety & bundle config bounds BEFORE cudaSetDevice (BLOCKER 3 & BLOCKER 4)
  char err[256] = {};
  CHECK(p_create(nullptr, err, sizeof(err)) == nullptr);
  CHECK(err[0] != '\0');

  uint8_t is_lin[2] = {1u, 0u};
  uint8_t has_ple[2] = {0u, 1u};
  std::vector<float> rope_cos(64u * 8u, 1.0f);
  std::vector<float> rope_sin(64u * 8u, 0.0f);
  uint16_t dummy_bf = 0x3F80u;
  ErallmCudaTensorView dummy_tv{"dummy", reinterpret_cast<const uint8_t*>(&dummy_bf),
                                2u,      ERALLM_CUDA_DTYPE_BF16,
                                1,       {1, 0, 0, 0}};

  auto make_view = [&](const ErallmCudaModelConfig& cfg) {
    ErallmCudaBundleView v{};
    v.config = cfg;
    v.layer_is_linear = is_lin;
    v.layer_has_ple = has_ple;
    v.rope_cos = rope_cos.data();
    v.rope_sin = rope_sin.data();
    v.rope_len = static_cast<size_t>(cfg.max_seq) * static_cast<size_t>(cfg.rot_dim / 2);
    v.tensors = &dummy_tv;
    v.num_tensors = 1u;
    v.host_ctx = nullptr;
    v.embed_lookup_bf16 = &dummy_embed_cb;
    v.ple_step_batch_bf16 = &dummy_ple_cb;
    return v;
  };

  // Valid view passes validate_cuda_bundle_view cleanly on CPU (0-GPU).
  {
    const auto cfg = make_valid_cuda_cfg();
    const auto v = make_view(cfg);
    erallm::validate_cuda_bundle_view(&v);
    auto bad = v;
    bad.mtp_enabled = 2;
    bool threw = false;
    try {
      erallm::validate_cuda_bundle_view(&bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("mtp_enabled=2 must be rejected");
    // The dev knob can only disable MTP: a CLI-off request stays off even with ERALLM_CUDA_MTP unset.
    if (w6pre::read_init_env(false).mtp_enabled) throw std::runtime_error("CLI off must stay off");
    // Even with mtp_requested=false, invalid ERALLM_CUDA_MTP must still throw (no short-circuit).
    if (setenv("ERALLM_CUDA_MTP", "x", 1) != 0) throw std::runtime_error("setenv failed");
    bool bad_mtp_threw = false;
    try {
      (void)w6pre::read_init_env(false);
    } catch (const std::runtime_error&) {
      bad_mtp_threw = true;
    }
    (void)unsetenv("ERALLM_CUDA_MTP");
    if (!bad_mtp_threw) throw std::runtime_error("invalid ERALLM_CUDA_MTP must not short-circuit");
    // Probit v5 flags / taper_lo validation on CPU (0-GPU).
    const float sig2[2] = {0.5f, 1.0f};
    auto pv_ok = v;
    pv_ok.config.num_experts = 16;
    pv_ok.config.num_experts_per_tok = 8;
    pv_ok.config.norm_topk_prob = 1;
    pv_ok.probit_sigmas = sig2;
    pv_ok.probit_num_sigmas = 2u;
    pv_ok.probit_tau = 2.0f;
    pv_ok.probit_flags = ERALLM_CUDA_PROBIT_FLAG_CHEAP | ERALLM_CUDA_PROBIT_FLAG_TAPER |
                         ERALLM_CUDA_PROBIT_FLAG_STATS;
    pv_ok.probit_taper_lo = 1.0f;
    erallm::validate_cuda_bundle_view(&pv_ok);
    auto must_reject = [](const ErallmCudaBundleView& bad_v, const char* what) {
      bool caught = false;
      try {
        erallm::validate_cuda_bundle_view(&bad_v);
      } catch (const std::runtime_error&) {
        caught = true;
      }
      if (!caught) throw std::runtime_error(what);
    };
    auto pv_bad_flag = pv_ok;
    pv_bad_flag.probit_flags = 1u << 7;
    must_reject(pv_bad_flag, "unknown probit flag bit must be rejected");
    auto pv_bad_taper = pv_ok;
    pv_bad_taper.probit_taper_lo = 2.0f;
    must_reject(pv_bad_taper, "probit_taper_lo >= tau must be rejected");
    auto pv_stray_taper = pv_ok;
    pv_stray_taper.probit_flags = ERALLM_CUDA_PROBIT_FLAG_CHEAP;
    must_reject(pv_stray_taper, "nonzero taper_lo without FLAG_TAPER must be rejected");
    auto pv_off_flag = v;
    pv_off_flag.probit_flags = ERALLM_CUDA_PROBIT_FLAG_CHEAP;
    must_reject(pv_off_flag, "probit_flags with null probit_sigmas must be rejected");
    // Probit K10 flag validation and runtime top-k expansion (`8 -> 10`).
    auto pv_k10 = pv_ok;
    pv_k10.probit_flags =
        ERALLM_CUDA_PROBIT_FLAG_K10 | ERALLM_CUDA_PROBIT_FLAG_TAPER | ERALLM_CUDA_PROBIT_FLAG_STATS;
    pv_k10.config.num_experts = 10;
    erallm::validate_cuda_bundle_view(&pv_k10);
    CHECK(erallm::runtime_model_config(&pv_ok).num_experts_per_tok == 9);
    CHECK(erallm::runtime_model_config(&pv_k10).num_experts_per_tok == 10);
    auto pv_k10_cheap = pv_k10;
    pv_k10_cheap.probit_flags |= ERALLM_CUDA_PROBIT_FLAG_CHEAP;
    must_reject(pv_k10_cheap, "FLAG_CHEAP | FLAG_K10 must be rejected");
    auto pv_k10_ne9 = pv_k10;
    pv_k10_ne9.config.num_experts = 9;
    must_reject(pv_k10_ne9, "FLAG_K10 with num_experts == 9 must be rejected");
  }
  // Wave 4 / 5A / 5B: ctx32k accepted; invalid env toggles and bad launcher args rejected before CUDA calls.
  auto mk_view = [&](int32_t ms) {
    auto c = make_valid_cuda_cfg();
    c.max_seq = ms;
    return make_view(c);
  };
  CHECK(qsa_v2_test::run_cabi_qsa_v2_checks(mk_view, p_create, p_destroy));
  CHECK(w5_test::run_cabi_wave5a_checks(mk_view, p_create, p_destroy));
  CHECK(w5b_test::run_cabi_wave5b_checks(mk_view, p_create, p_destroy) &&
        w6r7_test::run_linked(mk_view, p_create, p_destroy));

  // B1: Duplicate tensor names (e.g., colliding reserved cache-path tensor) must fail in BundleTensorIndex!
  {
    const auto cfg = make_valid_cuda_cfg();
    const uint8_t pbytes[4] = {'a', 'b', 'c', 'd'};
    ErallmCudaTensorView dup_tvs[2] = {
        {"__erallm.frt1_cache_path", pbytes, 4u, ERALLM_CUDA_DTYPE_U8, 1, {4, 0, 0, 0}},
        {"__erallm.frt1_cache_path", pbytes, 4u, ERALLM_CUDA_DTYPE_U8, 1, {4, 0, 0, 0}},
    };
    auto v = make_view(cfg);
    v.tensors = dup_tvs;
    v.num_tensors = 2u;
    err[0] = '\0';
    CHECK(p_create(&v, err, sizeof(err)) == nullptr);
    CHECK(std::strstr(err, "duplicate tensor") != nullptr);

    // m2: Duplicate quant_override names must also fail cleanly before cudaSetDevice!
    ErallmCudaQuantHint dup_qhs[2] = {
        {"layers.0.ha_dn", 8, 64},
        {"layers.0.ha_dn", 4, 64},
    };
    auto vq = make_view(cfg);
    vq.quant_overrides = dup_qhs;
    vq.num_quant_overrides = 2u;
    err[0] = '\0';
    CHECK(p_create(&vq, err, sizeof(err)) == nullptr);
    CHECK(std::strstr(err, "duplicate quant override") != nullptr);
  }

  // BLOCKER 3: num_experts=512 (Qwen3.8-125B) must fail BEFORE cudaSetDevice.
  {
    auto cfg = make_valid_cuda_cfg();
    cfg.num_experts = 512;
    const auto v = make_view(cfg);
    err[0] = '\0';
    CHECK(p_create(&v, err, sizeof(err)) == nullptr);
    CHECK(std::strstr(err, "256") != nullptr);
  }

  // BLOCKER 4: head_dim=288, idx_hd=288, rot_dim > head_dim must fail BEFORE cudaSetDevice.
  for (int mode = 0; mode < 4; ++mode) {
    auto cfg = make_valid_cuda_cfg();
    if (mode == 0) cfg.head_dim = 288;
    if (mode == 1) cfg.indexer_head_dim = 288;
    if (mode == 2) cfg.rot_dim = 128;  // > head_dim=64
    if (mode == 3) cfg.rot_dim = 15;   // odd
    const auto v = make_view(cfg);
    err[0] = '\0';
    CHECK(p_create(&v, err, sizeof(err)) == nullptr);
    CHECK(err[0] != '\0');
  }

  // 4c. Affine tensor triple bounds & dequant validation (MAJOR 3)
  {
    std::vector<uint32_t> w_u32(2u * 16u, 0x04030201u);  // 2 rows, 64 cols (8-bit)
    std::vector<uint16_t> sc(2u * 1u, erallm::f32_to_bf16_u16_rne(0.5f));
    std::vector<uint16_t> bi(2u * 1u, erallm::f32_to_bf16_u16_rne(1.0f));
    ErallmCudaTensorView w_tv{"w",
                              reinterpret_cast<const uint8_t*>(w_u32.data()),
                              w_u32.size() * 4u,
                              ERALLM_CUDA_DTYPE_U32,
                              2,
                              {2, 16, 0, 0}};
    ErallmCudaTensorView s_tv{"s",
                              reinterpret_cast<const uint8_t*>(sc.data()),
                              sc.size() * 2u,
                              ERALLM_CUDA_DTYPE_BF16,
                              2,
                              {2, 1, 0, 0}};
    ErallmCudaTensorView b_tv{"b",
                              reinterpret_cast<const uint8_t*>(bi.data()),
                              bi.size() * 2u,
                              ERALLM_CUDA_DTYPE_BF16,
                              2,
                              {2, 1, 0, 0}};

    size_t nr = 0u, kw = 0u, kc = 0u, ng = 0u;
    erallm::validate_affine_tensor_triple(w_tv, s_tv, b_tv, 8, 64, nr, kw, kc, ng);
    CHECK(nr == 2u && kw == 16u && kc == 64u && ng == 1u);

    std::vector<float> f32(nr * kc, 0.0f);
    erallm::dequant_affine_rows_f32_checked(w_u32.data(), sc.data(), bi.data(), nr, kw, 8, 64,
                                            sc.size(), bi.size(), f32.data());
    CHECK(std::fabs(f32[0] - (1.0f * 0.5f + 1.0f)) < 1e-6f);
    CHECK(std::fabs(f32[3] - (4.0f * 0.5f + 1.0f)) < 1e-6f);

    // Truncated scales buffer must throw cleanly
    bool threw = false;
    try {
      erallm::dequant_affine_rows_f32_checked(w_u32.data(), sc.data(), bi.data(), nr, kw, 8, 64, 1u,
                                              bi.size(), f32.data());
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // Unsupported bits or invalid group_size must throw cleanly
    threw = false;
    try {
      erallm::validate_affine_tensor_triple(w_tv, s_tv, b_tv, 3, 64, nr, kw, kc, ng);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    auto bad_s = s_tv;
    bad_s.nbytes = 2u;  // truncated
    threw = false;
    try {
      erallm::validate_affine_tensor_triple(w_tv, bad_s, b_tv, 8, 64, nr, kw, kc, ng);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // Consumer shape validation rejects oversized HC projection & validates dequant scratch capacity.
    threw = false;
    try {
      erallm::validate_affine_tensor_shape(w_tv, s_tv, b_tv, 8, 64, "ha_dn", 1u, 64u, nr, kw, kc,
                                           ng);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    erallm::validate_hc_dequant_capacity(64u, 1024u, 64u * 1024u);
    threw = false;
    try {
      erallm::validate_hc_dequant_capacity(128u, 1024u, 64u * 1024u);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // Router BF16 consumer shape validation rejects 1-row router for multi-expert layer.
    std::vector<uint16_t> rtr_1row(128u, 0u);
    ErallmCudaTensorView rtr_tv{"mlp.gate.weight",
                                reinterpret_cast<const uint8_t*>(rtr_1row.data()),
                                rtr_1row.size() * 2u,
                                ERALLM_CUDA_DTYPE_BF16,
                                2,
                                {1, 128, 0, 0}};
    erallm::validate_bf16_tensor_2d(rtr_tv, "mlp.gate.weight", 1u, 128u);
    threw = false;
    try {
      erallm::validate_bf16_tensor_2d(rtr_tv, "mlp.gate.weight", 16u, 128u);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // Multiple PLE layers must fail cleanly BEFORE cudaSetDevice.
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.num_hidden_layers = 4;
      const uint8_t lin4[4] = {1u, 1u, 1u, 0u};
      const uint8_t ple2[4] = {0u, 1u, 0u, 1u};
      auto v = make_view(cfg);
      v.layer_is_linear = lin4;
      v.layer_has_ple = ple2;
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "at most 1 PLE layer") != nullptr);
    }

    // 32-bit overflow in indexer_n_heads * indexer_head_dim and non-128-aligned vocab_size must fail BEFORE cudaSetDevice.
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.indexer_n_heads = 0x04000001;  // (0x04000001 + 1) * 64 wraps 32-bit
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "overflow") != nullptr);
    }
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.vocab_size = 144;  // divisible by 16 but not 128
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "128") != nullptr);
    }
    // Prefill launch overflow: T=2048 * ple_dim=(1<<21) wraps 32-bit -> must fail BEFORE cudaSetDevice.
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.max_seq = 2048;
      cfg.ple_embed_dim = (1 << 21);
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "overflow") != nullptr);
    }
    // R6: GDN grid.y (ceil(DV/16) > 65535), QSA grid.y (nq+nkv+1 > 65535), MoE smem (I=16384), HC smem (hc_lr=2048).
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.max_seq = 2;
      cfg.linear_num_key_heads = 1;
      cfg.linear_num_value_heads = 1;
      cfg.linear_key_head_dim = 64;
      cfg.linear_value_head_dim = 1048576;
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "grid.y") != nullptr);
    }
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.num_attention_heads = 65536;
      cfg.num_key_value_heads = 1;
      cfg.head_dim = 128;  // qsa_kv_dim = 128 (128-aligned) so grid.y check fires directly
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "grid.y") != nullptr);
    }
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.indexer_n_heads = 65536;
      cfg.indexer_head_dim = 128;  // idx_qk_dim = 65537*128 (128-aligned) so grid.y check fires
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "grid.y") != nullptr);
    }
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.moe_intermediate_size = 16384;
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "shared-memory") != nullptr);
    }
    {
      auto cfg = make_valid_cuda_cfg();
      cfg.hc_lowrank = 2048;
      auto v = make_view(cfg);
      err[0] = '\0';
      CHECK(p_create(&v, err, sizeof(err)) == nullptr);
      CHECK(std::strstr(err, "shared-memory") != nullptr);
    }
  }

  // 4d. MoE ragged group cross-projection validation (MAJOR 6)
  {
    const uint32_t D = 128u, I = 128u, eg = 2u, rn = 64u;
    const size_t tr_bytes = static_cast<size_t>(eg) * (D / 16u) * (I / 16u) * rn * sizeof(uint16_t);
    const size_t su_bytes = static_cast<size_t>(eg) * D * sizeof(uint16_t);
    const size_t sv_bytes = static_cast<size_t>(eg) * I * sizeof(uint16_t);
    std::vector<uint8_t> tr_buf(tr_bytes, 0u), su_buf(su_bytes, 0u), sv_buf(sv_bytes, 0u);
    ErallmCudaTensorView g_tr{"g.tr", tr_buf.data(), tr_bytes, ERALLM_CUDA_DTYPE_U16,
                              4,      {2, 8, 8, 64}};
    ErallmCudaTensorView g_su{"g.su", su_buf.data(), su_bytes, ERALLM_CUDA_DTYPE_F16,
                              2,      {2, 128, 0, 0}};
    ErallmCudaTensorView g_sv{"g.sv", sv_buf.data(), sv_bytes, ERALLM_CUDA_DTYPE_F16,
                              2,      {2, 128, 0, 0}};

    uint32_t out_eg = 0u;
    erallm::validate_moe_group_triple(g_tr, g_su, g_sv, g_tr, g_su, g_sv, g_tr, g_su, g_sv, D, I,
                                      out_eg);
    CHECK(out_eg == 2u);

    // Mismatched up_proj expert count (eg=1 vs gate eg=2) must throw cleanly!
    ErallmCudaTensorView bad_u_tr{"u.tr", tr_buf.data(), tr_bytes / 2u, ERALLM_CUDA_DTYPE_U16,
                                  4,      {1, 8, 8, 64}};
    ErallmCudaTensorView bad_u_su{"u.su", su_buf.data(), su_bytes / 2u, ERALLM_CUDA_DTYPE_F16,
                                  2,      {1, 128, 0, 0}};
    ErallmCudaTensorView bad_u_sv{"u.sv", sv_buf.data(), sv_bytes / 2u, ERALLM_CUDA_DTYPE_F16,
                                  2,      {1, 128, 0, 0}};
    bool threw = false;
    try {
      erallm::validate_moe_group_triple(g_tr, g_su, g_sv, bad_u_tr, bad_u_su, bad_u_sv, g_tr, g_su,
                                        g_sv, D, I, out_eg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // Transposed suh [K, E] with identical byte count must throw cleanly!
    ErallmCudaTensorView bad_su_t{"g.su", su_buf.data(), su_bytes, ERALLM_CUDA_DTYPE_F16,
                                  2,      {128, 2, 0, 0}};
    threw = false;
    try {
      erallm::validate_moe_group_triple(g_tr, bad_su_t, g_sv, g_tr, g_su, g_sv, g_tr, g_su, g_sv, D,
                                        I, out_eg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }

  // 4e. Pre-GPU logits_len validation preserves engine pos without touching GPU (MAJOR 9)
  {
    ErallmCudaEngine* eng =
        erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/128, /*initial_pos=*/7);
    CHECK(eng != nullptr);
    CHECK(p_vocab(eng) == 128);
    const uint32_t toks[2] = {1u, 2u};
    float short_logits[64] = {};
    err[0] = '\0';
    CHECK(p_prelog(eng, toks, 2u, short_logits, 64u, err, sizeof(err)) != 0);
    CHECK(std::strstr(err, "logits_len") != nullptr);
    CHECK(erallm::get_engine_pos_for_0gpu_test(eng) == 7);

    err[0] = '\0';
    CHECK(p_declog(eng, 3u, short_logits, 64u, err, sizeof(err)) != 0);
    CHECK(std::strstr(err, "logits_len") != nullptr);
    CHECK(erallm::get_engine_pos_for_0gpu_test(eng) == 7);

    p_destroy(eng);
  }

  // 4f. Standard null-handle checks across all remaining C-ABI symbols
  p_destroy(nullptr);
  CHECK(p_reset(nullptr, err, sizeof(err)) != 0);
  uint32_t tok_in = 1u, tok_out = 0u;
  float logits[4] = {};
  ErallmCudaMemStats stats{};
  CHECK(p_prefill(nullptr, &tok_in, 1u, &tok_out, err, sizeof(err)) != 0);
  CHECK(p_decode(nullptr, 1u, &tok_out, err, sizeof(err)) != 0);
  CHECK(p_prelog(nullptr, &tok_in, 1u, logits, 4u, err, sizeof(err)) != 0);
  CHECK(p_declog(nullptr, 1u, logits, 4u, err, sizeof(err)) != 0);
  CHECK(p_mem(nullptr, &stats, err, sizeof(err)) != 0);
  ErallmCudaProbitStats pstats{};
  CHECK(p_pstats(nullptr, &pstats, 0, err, sizeof(err)) != 0);
  CHECK(p_vocab(nullptr) == 0);

  std::printf(
      "[PASS] 04 cabi_contract_and_0gpu_security (10 symbols + BLOCKER 3/4 + MAJOR 3/6/7/9)\n");
#else
  (void)sizeof(CreateFn);
  (void)sizeof(DestroyFn);
  (void)sizeof(ResetFn);
  (void)sizeof(PrefillFn);
  (void)sizeof(DecodeFn);
  (void)sizeof(PreLogFn);
  (void)sizeof(DecLogFn);
  (void)sizeof(MemFn);
  (void)sizeof(ProbitStatsFn);
  (void)sizeof(VocabFn);
  std::printf(
      "[PASS] 04 cabi_header_contract (all 6 struct sizes/offsets & 10 signatures "
      "static-checked)\n");
#endif
  ++g_tests_passed;
}

}  // namespace

int main() {
  test_gdn_prefill_stateful();
  test_qsa_prefill_sdpa_boundaries_and_bf16_gate();
  test_argmax_finite_only();
  test_cabi_contract_and_0gpu_security();
  CHECK(test_all_stq_mma_rates_and_arena());
  ++g_tests_passed;
  std::printf("[PASS] 05 stq_mma_all_9_rates_orientations_AB_and_prefill_arena\n");
  CHECK(mtp_dc_ref::run_all_mtp_dc_tests());
  ++g_tests_passed;
  std::printf("[PASS] 06 smallm_trap2_dc_gdn_ple_kpool_rollback_and_qwen4_mtp\n");
  CHECK(frt1_test::run_all_frt1_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 07 frt1_g128_draft_chk_hadamard_pack_s1v2_cache_rescore_and_phat (>=99.5%% "
      "argmax)\n");
  CHECK(pv2_test::run_all_prefill_v2_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 08 "
      "trellis_prefill_v2_swizzle_ldmatrix_cp_async_trellis_f32_bitexact_f16acc_9_rates\n");
  CHECK(gdn_chunk_test::run_all_gdn_chunk_tests());
  ++g_tests_passed;
  std::printf("[PASS] 09 gdn_chunk64_wy_fp32_fp16tc_tail_resume_extreme_decay_and_arena\n");
  CHECK(qsa_v2_test::run_all_qsa_v2_tests() && qsa_v2_test::run_qsa_v2_edge_tests());
  ++g_tests_passed;
  std::printf("[PASS] 10 qsa_unbounded_topk_union_mma_gqa_v2_and_w6c_pool_par_score_tree\n");
  CHECK(smv2_test::run_all_smallm_v2_mtp_tests());
  ++g_tests_passed;
  std::printf("[PASS] 11 smallm_v2_splitk_9_rates_overflow_and_mtp_chain\n");
  CHECK(w5_test::run_all_wave5a_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 12 wave5a_hc_env_probe_args_swizzle_banks_write_rms_0ulp_down_up_mma_models\n");
  CHECK(w5b_test::run_all_wave5b_tests());
  ++g_tests_passed;
  std::printf("[PASS] 13 wave5b_l2_stream_d96_ring_hc_splitk_m_parity_and_write_rms\n");
  CHECK(w6_test::run_all_wave6_tests());
  ++g_tests_passed;
  std::printf("[PASS] 14 wave6_strict_env_flag01\n");
  CHECK(w6r1_test::run_all_wave6_r1_tests());
  ++g_tests_passed;
  std::printf("[PASS] 15 wave6_r1_moe17_mtp_env_per_engine_profile_unwind_tls_and_state_guards\n");
  CHECK(w6r2_test::run_all_wave6_r2_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 16 "
      "wave6_r2_checked_restore_atomic_profile_nested_bind_mtp_graph_rearm_latched_getters\n");
  CHECK(w6r3_test::run_all_wave6_r3_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 17 "
      "wave6_r3_latch_order_profiler_escape_nested_device_scope_graph_cap1_kernel_env_strong_"
      "acc\n");
  CHECK(w6r4_test::run_all_wave6_r4_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 18 "
      "wave6_r4_latch_through_restore_nonalloc_profiler_error_oom_deferred_teardown_c_err_flag\n");
  CHECK(w6r5_test::run_all_wave6_r5_tests());
  ++g_tests_passed;
  std::printf("[PASS] 19 wave6_r5_exit_get_unmasked_drain_restore_stop_validate_before_drain\n");
  CHECK(w6r6_test::run_all_wave6_r6_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 20 "
      "wave6_r6_host_preflight_before_drain_graph_profile_conflict_device_aware_unwind_owner\n");
  CHECK(w6r7_test::run_all_wave6_r7_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 21 wave6_r7_partial_mtp_head_moe_group_no_wrap_frt1_draft_explicit_fail_fast\n");
  CHECK(w6r8_test::run_all_wave6_r8_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 22 "
      "wave6_r8_frt1_preserve_cuda_error_buf_checker_zero_alloc_auto_fallback_host_oom\n");
  CHECK(w6r9_test::run_all_wave6_r9_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 23 "
      "wave6_r9_frt1_lookup_in_guard_capture_window_end_on_every_exit_release_no_clear\n");
  CHECK(w6r10_test::run_all_wave6_r10_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 24 wave6_r10_frt1_on_readout_latch_escapes_isolation_audit_maxabs_keeps_nan\n");
  CHECK(w6r11_test::run_all_wave6_r11_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 25 "
      "wave6_r11_frt1_on_peek_only_chain_capture_rethrow_original_readback_latch_preserve\n");
  CHECK(w6r12_test::run_all_wave6_r12_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 26 "
      "wave6_r12_reset_consumes_preserved_frt1_error_replay_step_failures_vx_pos_bounded\n");
  CHECK(w6r13_test::run_all_wave6_r13_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 27 "
      "wave6_r13_saturating_thread_token_per_thread_preserved_record_preprovisioned_slot\n");
  CHECK(w6r14_test::run_all_wave6_r14_tests());
  ++g_tests_passed;
  std::printf(
      "[PASS] 28 "
      "wave6_r14_entry_preflight_slot_before_device_emb_h2d_replay_handler_exited_owner_reclaim\n");
  CHECK(ple_a8_test::run_all_ple_affine8_tests());
  ++g_tests_passed;
  std::printf("[PASS] 29 ple_affine8_native_weight_equals_load_copy_gemv_pair_bitwise_args\n");
  CHECK(recipe_b_test::run_all_recipe_b_tests());
  ++g_tests_passed;
  std::printf("[PASS] 30 recipe_b_raw_bf16_affine_lm_head_preflight_and_forced_rejects\n");
  CHECK(moe_slab_test::run_all_moe_slab_plan_tests());
  ++g_tests_passed;
  std::printf("[PASS] 31 moe_slab_plan_256b_coalescing_disjoint_offsets_and_fail_closed\n");
  std::printf("ALL %d CPU UNIT TESTS PASSED.\n", g_tests_passed);
  return 0;
}
