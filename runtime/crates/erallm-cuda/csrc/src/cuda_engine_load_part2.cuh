// Textual continuation of cuda_engine_load.cu (split to satisfy the 800-line source limit).
// Included exactly once by cuda_engine_load.cu; not a standalone header.

void ErallmCudaEngine::init_from_bundle(const ErallmCudaBundleView* view,
                                        erallm::DeviceScope& dev_scope) {
  // Host-only preflight, COMPLETE before the deferred-teardown drain and the first device selection: bundle view,
  // tensor index, every env toggle and option conflict, geometry, and every required tensor / shape (each layer,
  // the trunk head, the optional MTP head). An invalid create therefore makes 0 device calls and leaves the queue.
  erallm::validate_cuda_bundle_view(view);
  BundleTensorIndex idx(view);
  const w6pre::InitEnv env = w6pre::read_init_env(view->mtp_enabled != 0);
  // Probit routing (validated above): every topk-sized buffer and launch uses runtime `K + 1` (or `K + 2`) slots.
  const ErallmCudaModelConfig run_cfg = erallm::runtime_model_config(view);
  const erallm::CheckedCudaDims dims = erallm::compute_checked_cuda_dims(run_cfg);
  const bool mtp_active = w6pre::preflight_bundle<HostTensorValidators>(
      idx, dims, static_cast<uint32_t>(view->config.num_hidden_layers), view->layer_is_linear,
      view->layer_has_ple, env);
  const bool has_qsa = w6pre::bundle_has_qsa(static_cast<uint32_t>(view->config.num_hidden_layers),
                                             view->layer_is_linear, mtp_active);

  cfg = run_cfg;
  probit_on = (view->probit_sigmas != nullptr);
  probit_tau = probit_on ? view->probit_tau : 0.0f;
  constexpr uint32_t kProbitKernMask = static_cast<uint32_t>(
      ERALLM_CUDA_PROBIT_FLAG_CHEAP | ERALLM_CUDA_PROBIT_FLAG_TAPER | ERALLM_CUDA_PROBIT_FLAG_K10);
  probit_flags = probit_on ? (view->probit_flags & kProbitKernMask) : 0u;
  probit_taper_lo = (probit_on && ((view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_TAPER) != 0u))
                        ? view->probit_taper_lo
                        : 0.0f;
  probit_stats_print = probit_on && (((view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_STATS) != 0u) ||
                                     env.probit_stats);
  device_id = cfg.device_id;
  max_seq = cfg.max_seq;
  host_ctx = view->host_ctx;
  embed_lookup_bf16 = view->embed_lookup_bf16;
  ple_step_batch_bf16 = view->ple_step_batch_bf16;
  ple_weight_scale = cfg.ple_weight_scale;
  host_ram_ple_embed_bytes = static_cast<size_t>(cfg.host_ram_ple_embed_bytes);

  cuda_graph_enabled =
      env.cuda_graph;       // profiling selects eager; explicit GRAPH=1 + PROFILE=1 was rejected
  qsa_v2_on = false;        // resolved via `w6pre::resolve_qsa_v2_init` after device selection
  kernel_env = env.kernel;  // stored per engine, passed explicitly to kernels (no env cache)
  trellis_prefill_v2_mode_on = 0;        // resolved via `w6pre::resolve_trellis_prefill_v2_init`
  trellis_dense_fused_all_t_on = false;  // resolved via `w6pre::resolve_trellis_dense_fused_init`
  wave5_l2_stream_on = env.wave5_l2_stream;
  wave5_hc_splitk_on = env.wave5_hc_splitk;
  wave5_hc_prefill_on = env.wave5_hc_prefill;
  vx_audit_on = env.vx_audit;
  profile_on = env.profile;
  mtp_max_drafts_cfg = env.mtp.max_drafts;
  mtp_graph_requested = env.mtp.graph;
  mtp_enabled_cfg = env.mtp_enabled;
  frt1_draft_cfg = env.frt1_draft;  // the FRT1 init uses this resolved mode (no second env read)

  // The whole preflight passed: only now retry deferred teardowns (they select devices); a drain that could not
  // restore the caller's device throws, so `dev_scope` never saves a wrong device as the caller's.
  erallm::drain_deferred_engines_for_create();
  dev_scope.enter(device_id,
                  "cudaSetDevice(engine_create)");  // caller's device restored by the create entry
  cuda_initialized = true;
  // Every engine initializes the verifier. Check its device image before uploading weights.
  int verify_path = trellis::smv2::MODE_OFF;
  chk_cuda(trellis::trellis_smallm_path(kernel_env.smallm_v2, &verify_path),
           "CUDA verification requires an SM80+ device and SM80+ kernel image");
  if (profile_on) {
    profiler = std::make_unique<w6prof::Profiler>();  // bound per invocation (`w6prof::EngineStep`)
  }
  // `ERALLM_CUDA_WAVE5_HC_PREFILL=1` needs SM80+ BF16 MMA kernels and device: fail init, never run cuBLAS.
  if (wave5_hc_prefill_on) {
    chk_cuda(q4w5::require_wave5_hc_mma("engine init"),
             "ERALLM_CUDA_WAVE5_HC_PREFILL=1 (SM80+ BF16 MMA)");
  }
  // `ERALLM_CUDA_QSA_V2`: Auto (default) enables QSA v2 on eligible SM80+ BF16 MMA devices and falls back
  // cleanly on pre-SM80 or `ERALLM_CUDA_QSA_MMA=0`; explicit `=1` fails engine init if SM80+ MMA is unavailable;
  // explicit `=0` disables QSA v2 with 0 capability probes.
  {
    const int qv2_err = w6pre::resolve_qsa_v2_init(
        env.qsa_v2, has_qsa, kernel_env.qsa_mma, dims.qsa_hd, dims.qsa_nq, dims.qsa_nkv,
        static_cast<uint32_t>(cfg.indexer_compress_ratio),
        static_cast<uint32_t>(cfg.indexer_budget),
        [] { return static_cast<int>(q4qsa2::require_qsa_bf16_mma("engine init")); },
        [](bool* supported, const char** reason) {
          return static_cast<int>(q4qsa2::probe_qsa_bf16_mma(supported, reason));
        },
        &qsa_v2_on);
    chk_cuda(static_cast<cudaError_t>(qv2_err),
             env.qsa_v2 == w6env::Tri::On ? "ERALLM_CUDA_QSA_V2=1 (SM80+ BF16 MMA)"
                                          : "ERALLM_CUDA_QSA_V2=auto (SM80+ BF16 MMA probe)");
  }
  // Wave 2A (`ERALLM_CUDA_GDN_CHUNK_PF`, withdrawn) + Wave 2B prefill routing resolved once at init:
  // - `ERALLM_CUDA_TRELLIS_PREFILL_V2`: Auto (default) -> mode 1 (v2 FP32-acc) on SM80+, clean v1
  //   fallback on pre-SM80/sm_75 image; `0` -> v1 with 0 probes; `1|2` -> fail-closed SM80+.
  // - `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T`: Auto (default) -> OFF with 0 probes when prefill v2
  //   resolved to mode 0 (avoids v1 dense-fused regression), else probes SM80+; `0` -> OFF with 0
  //   probes; `1` -> fail-closed SM80+ (authoritative even when `ERALLM_CUDA_TRELLIS_PREFILL_V2=0`).
  {
    bool wave2_on = false;
    chk_cuda(q4pre::gdn_chunk_runtime_ready(kernel_env.gdn_chunk_pf, &wave2_on),
             "ERALLM_CUDA_GDN_CHUNK_PF=1 (SM80+)");
    const int pv2_err = w6pre::resolve_trellis_prefill_v2_init(
        kernel_env.trellis_prefill_v2,
        [](int req_mode, int* out) {
          return static_cast<int>(trellis::trellis_prefill_v2_mode(req_mode, out));
        },
        [](bool* ok) { return static_cast<int>(trellis::probe_trellis_prefill_v2_sm80(ok)); },
        &trellis_prefill_v2_mode_on);
    chk_cuda(static_cast<cudaError_t>(pv2_err),
             kernel_env.trellis_prefill_v2 == w6env::PrefillV2Cfg::Auto
                 ? "ERALLM_CUDA_TRELLIS_PREFILL_V2=auto (SM80+ probe)"
                 : "ERALLM_CUDA_TRELLIS_PREFILL_V2 (SM80+)");
    const int df_err = w6pre::resolve_trellis_dense_fused_init(
        kernel_env.trellis_dense_fused_all_t, trellis_prefill_v2_mode_on,
        [](bool* out) { return static_cast<int>(trellis::trellis_dense_fused_all_t(true, out)); },
        [](bool* ok) { return static_cast<int>(trellis::probe_trellis_dense_fused_sm80(ok)); },
        &trellis_dense_fused_all_t_on);
    chk_cuda(static_cast<cudaError_t>(df_err),
             kernel_env.trellis_dense_fused_all_t == w6env::Tri::On
                 ? "ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T=1 (SM80+)"
                 : "ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T=auto (SM80+ probe)");
  }
  if (wave5_l2_stream_on)
    chk_cuda(w5::require_l2_stream("engine init"), "ERALLM_CUDA_WAVE5_L2_STREAM=1 (SM80+)");
  if (wave5_hc_splitk_on)
    chk_cuda(w5::require_hc_splitk("engine init"), "ERALLM_CUDA_WAVE5_HC_SPLITK=1 (SM80+)");
  chk_cuda(cudaStreamCreate(&compute_stream), "cudaStreamCreate");
  chk_cuda(side.init(), "w6c::SideStream::init");
#if defined(_WIN32) && (defined(ERALLM_CUBLAS_LINK_MAJOR) || defined(CUBLAS_VER_MAJOR))
#if defined(ERALLM_CUBLAS_LINK_MAJOR) && defined(CUBLAS_VER_MAJOR)
  static_assert(ERALLM_CUBLAS_LINK_MAJOR == CUBLAS_VER_MAJOR,
                "CUDA header CUBLAS_VER_MAJOR disagrees with linked cublas64_<major>.dll; align "
                "CUDA_HOME/CUDA_PATH with NVCC");
#endif
#if defined(ERALLM_CUBLAS_LINK_MAJOR)
  constexpr int kCublasDllMajor = ERALLM_CUBLAS_LINK_MAJOR;
#else
  constexpr int kCublasDllMajor = CUBLAS_VER_MAJOR;
#endif
  // Probe before the first delay-loaded cuBLAS call: a failed delay load raises an SEH exception.
  // Restrict search paths via LoadLibraryExW so CWD and arbitrary PATH entries are never searched.
  const std::string major = std::to_string(kCublasDllMajor);
  const std::string cublas_dll = "cublas64_" + major + ".dll";
  const std::wstring cublas_dll_w(cublas_dll.begin(), cublas_dll.end());
  HMODULE cublas_mod = ::GetModuleHandleW(cublas_dll_w.c_str());
  unsigned long win32_err = 0u;
  if (cublas_mod == nullptr) {
    cublas_mod = ::LoadLibraryExW(cublas_dll_w.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (cublas_mod == nullptr) win32_err = ::GetLastError();
  }
  if (cublas_mod == nullptr) {
    const wchar_t* kEnvVars[] = {L"CUDA_PATH", L"CUDA_HOME"};
    const wchar_t* kSubDirs[] = {L"\\bin\\", L"\\bin\\x64\\"};
    for (const wchar_t* var : kEnvVars) {
      if (cublas_mod != nullptr) break;
      const DWORD needed = ::GetEnvironmentVariableW(var, nullptr, 0u);
      if (needed == 0u) continue;
      std::wstring root(static_cast<size_t>(needed), L'\0');
      const DWORD got = ::GetEnvironmentVariableW(var, &root[0], needed);
      if (got == 0u || got >= needed) continue;
      root.resize(static_cast<size_t>(got));
      for (wchar_t& ch : root) {
        if (ch == L'/') ch = L'\\';
      }
      while (!root.empty() && root.back() == L'\\') root.pop_back();
      const bool is_drive_abs =
          root.size() >= 2u &&
          ((root[0] >= L'A' && root[0] <= L'Z') || (root[0] >= L'a' && root[0] <= L'z')) &&
          root[1] == L':' && (root.size() == 2u || root[2] == L'\\');
      bool has_dotdot = false;
      for (size_t pos = 0u; pos < root.size();) {
        const size_t sep = root.find(L'\\', pos);
        const size_t len = (sep == std::wstring::npos) ? (root.size() - pos) : (sep - pos);
        if (len == 2u && root[pos] == L'.' && root[pos + 1u] == L'.') {
          has_dotdot = true;
          break;
        }
        if (sep == std::wstring::npos) break;
        pos = sep + 1u;
      }
      if (!is_drive_abs || has_dotdot) continue;
      for (const wchar_t* sub : kSubDirs) {
        const std::wstring candidate = root + sub + cublas_dll_w;
        const DWORD attrs = ::GetFileAttributesW(candidate.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
          continue;
        }
        cublas_mod =
            ::LoadLibraryExW(candidate.c_str(), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (cublas_mod != nullptr) break;
        win32_err = ::GetLastError();
      }
    }
  }
  if (cublas_mod == nullptr) {
    throw std::runtime_error("failed to load " + cublas_dll + " (Win32 error " +
                             std::to_string(win32_err) + "); it also needs cublasLt64_" + major +
                             ".dll. Install the CUDA " + major +
                             " Toolkit (with CUDA_PATH set), or extract the erallm cuda" + major +
                             "-runtime zip into the directory that holds erallm.exe");
  }
#endif
  chk_cublas(cublasCreate(&cublas), "cublasCreate");
  chk_cublas(cublasSetMathMode(cublas, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode(PEDANTIC)");
  chk_cublas(cublasSetStream(cublas, compute_stream), "cublasSetStream");

  nl = static_cast<uint32_t>(cfg.num_hidden_layers);
  d = dims.d;
  hc = dims.hc;
  h_dim = dims.h_dim;
  hc_lr = dims.hc_lr;
  moe_i = dims.moe_i;
  ne = dims.ne;
  topk = dims.topk;
  topk_total = dims.topk_total;

  gdn_nk = dims.gdn_nk;
  gdn_nv = dims.gdn_nv;
  gdn_dk = dims.gdn_dk;
  gdn_dv = dims.gdn_dv;
  gdn_ck = dims.gdn_ck;
  gdn_key_dim = dims.gdn_key_dim;
  gdn_val_dim = dims.gdn_val_dim;
  gdn_conv_dim = dims.gdn_conv_dim;

  qsa_nq = dims.qsa_nq;
  qsa_nkv = dims.qsa_nkv;
  qsa_hd = dims.qsa_hd;
  rot_dim = dims.rot_dim;
  idx_nh = dims.idx_nh;
  idx_nkv = dims.idx_nkv;
  idx_hd = dims.idx_hd;
  idx_kpool = static_cast<uint32_t>(cfg.indexer_compress_ratio);
  idx_budget = static_cast<uint32_t>(cfg.indexer_budget);

  ple_ck = dims.ple_ck;
  ple_dil = dims.ple_dil;
  ple_hist_len = dims.ple_hist_len;
  ple_dim = dims.ple_dim;
  vocab_size = dims.vocab_size;
  max_pools = std::max(1u, static_cast<uint32_t>(max_seq) / idx_kpool);

  // 1. Upload layer weights + final HC mixer + STQ lm_head from zero-copy bundle views
  has_ple_any = false;
  layers.resize(nl);
  for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
    const std::string lp = "language_model.model.layers." + std::to_string(l_idx) + ".";
    LayerWeightsGpu& lw = layers[l_idx];
    lw.is_linear = (view->layer_is_linear[l_idx] != 0u);
    lw.has_ple = (view->layer_has_ple[l_idx] != 0u);
    if (lw.has_ple) has_ple_any = true;
    lw.probit_sigma = probit_on ? view->probit_sigmas[l_idx] : 0.0f;
    lw.probit_is_trunk = true;

    lw.ha_norm = upload_norm_plus_one_f32(idx, lp + "attn_hyper_connection.hc_norm.weight", h_dim);
    lw.ha_dn =
        load_affine_hc(idx, lp + "attn_hyper_connection.input_mix_weight_down", hc_lr, h_dim);
    lw.ha_up = load_affine_hc(idx, lp + "attn_hyper_connection.input_mix_weight_up", h_dim, hc_lr);
    lw.ha_inj =
        upload_bf16_2d(idx, lp + "attn_hyper_connection.block_inject_weight.weight", hc, h_dim);

    lw.hm_norm = upload_norm_plus_one_f32(idx, lp + "mlp_hyper_connection.hc_norm.weight", h_dim);
    lw.hm_dn = load_affine_hc(idx, lp + "mlp_hyper_connection.input_mix_weight_down", hc_lr, h_dim);
    lw.hm_up = load_affine_hc(idx, lp + "mlp_hyper_connection.input_mix_weight_up", h_dim, hc_lr);
    lw.hm_inj =
        upload_bf16_2d(idx, lp + "mlp_hyper_connection.block_inject_weight.weight", hc, h_dim);

    lw.w_rtr = upload_bf16_2d(idx, lp + "mlp.gate.weight", ne, d);
    lw.w_sg = upload_bf16_2d(idx, lp + "mlp.shared_expert_gate.weight", 1u, d);

    if (lw.is_linear) {
      lw.gdn_in_proj_qkv = load_stq(idx, lp + "linear_attn.in_proj_qkv", d, gdn_conv_dim);
      lw.gdn_in_proj_z = load_stq(idx, lp + "linear_attn.in_proj_z", d, gdn_val_dim);
      if (lw.gdn_in_proj_z.rate_n != lw.gdn_in_proj_qkv.rate_n) {
        throw std::runtime_error(lp +
                                 "linear_attn: batched in_proj_qkv/in_proj_z STQ rate mismatch");
      }
      lw.gdn_out_proj = load_stq(idx, lp + "linear_attn.out_proj", gdn_val_dim, d);
      lw.gdn_in_proj_a = load_affine_as_bf16(idx, lp + "linear_attn.in_proj_a", gdn_nv, d);
      lw.gdn_in_proj_b = load_affine_as_bf16(idx, lp + "linear_attn.in_proj_b", gdn_nv, d);
      lw.gdn_conv1d =
          upload_bf16_conv1d_as_f32(idx, lp + "linear_attn.conv1d.weight", gdn_conv_dim, gdn_ck);
      lw.gdn_A_log = upload_bf16_1d_as_f32(idx, lp + "linear_attn.A_log", gdn_nv);
      lw.gdn_dt_bias = upload_bf16_1d_as_f32(idx, lp + "linear_attn.dt_bias", gdn_nv);
      lw.gdn_norm = upload_bf16_1d_as_f32(idx, lp + "linear_attn.norm.weight", gdn_dv);
    } else {
      lw.qsa_q_proj = load_stq(idx, lp + "self_attn.q_proj", d, qsa_nq * 2u * qsa_hd);
      lw.qsa_k_proj = load_stq(idx, lp + "self_attn.k_proj", d, qsa_nkv * qsa_hd);
      lw.qsa_v_proj = load_stq(idx, lp + "self_attn.v_proj", d, qsa_nkv * qsa_hd);
      lw.qsa_o_proj = load_stq(idx, lp + "self_attn.o_proj", qsa_nq * qsa_hd, d);
      lw.qsa_index_qk_proj =
          load_stq(idx, lp + "self_attn.indexer.index_qk_proj", d, (idx_nh + idx_nkv) * idx_hd);
      if (lw.qsa_k_proj.rate_n != lw.qsa_q_proj.rate_n ||
          lw.qsa_v_proj.rate_n != lw.qsa_q_proj.rate_n ||
          lw.qsa_index_qk_proj.rate_n != lw.qsa_q_proj.rate_n) {
        throw std::runtime_error(lp + "self_attn: batched Q/K/V/indexer STQ rate mismatch");
      }
      lw.qsa_q_norm = upload_norm_plus_one_f32(idx, lp + "self_attn.q_norm.weight", qsa_hd);
      lw.qsa_k_norm = upload_norm_plus_one_f32(idx, lp + "self_attn.k_norm.weight", qsa_hd);
      lw.qsa_idx_q_norm =
          upload_norm_plus_one_f32(idx, lp + "self_attn.indexer.q_layernorm.weight", idx_hd);
      lw.qsa_idx_k_norm =
          upload_norm_plus_one_f32(idx, lp + "self_attn.indexer.k_layernorm.weight", idx_hd);
    }

    if (lw.has_ple) {
      lw.ple_key_proj = load_affine_hc(idx, lp + "ple.key_proj", h_dim, ple_dim);
      lw.ple_value_proj = load_affine_hc(idx, lp + "ple.value_proj", d, ple_dim);
      lw.ple_norm_key = upload_norm_plus_one_f32(idx, lp + "ple.norm_key.weight", h_dim);
      lw.ple_norm_query = upload_norm_plus_one_f32(idx, lp + "ple.norm_query.weight", h_dim);
      lw.ple_norm_conv = upload_norm_plus_one_f32(idx, lp + "ple.norm_conv.weight", h_dim);
      lw.ple_conv1d = upload_bf16_conv1d_as_f32(idx, lp + "ple.conv1d.weight", h_dim, ple_ck);
    }

    // Shared expert + ragged grouped routed experts (appending shared expert as slot NE)
    lw.sh_gate = load_stq(idx, lp + "mlp.shared_expert.gate_proj", d, moe_i);
    lw.sh_up = load_stq(idx, lp + "mlp.shared_expert.up_proj", d, moe_i);
    lw.sh_down = load_stq(idx, lp + "mlp.shared_expert.down_proj", moe_i, d);

    std::vector<int32_t> g_rates, u_rates, d_rates;
    std::vector<int64_t> g_tr_p, g_su_p, g_sv_p;
    std::vector<int64_t> u_tr_p, u_su_p, u_sv_p;
    std::vector<int64_t> d_tr_p, d_su_p, d_sv_p;

    const std::string sw = lp + "mlp.switch_mlp.";
    std::vector<erallm::MoeGroupSliceSpec> moe_specs;
    uint32_t gi = 0u;
    uint32_t loaded_e = 0u;
    while (idx.has(sw + "gate_proj.g" + std::to_string(gi) + ".trellis")) {
      const std::string gsuf = ".g" + std::to_string(gi);
      const ErallmCudaTensorView& g_tr = idx.get(sw + "gate_proj" + gsuf + ".trellis");
      const ErallmCudaTensorView& g_su = idx.get(sw + "gate_proj" + gsuf + ".suh");
      const ErallmCudaTensorView& g_sv = idx.get(sw + "gate_proj" + gsuf + ".svh");
      const ErallmCudaTensorView& u_tr = idx.get(sw + "up_proj" + gsuf + ".trellis");
      const ErallmCudaTensorView& u_su = idx.get(sw + "up_proj" + gsuf + ".suh");
      const ErallmCudaTensorView& u_sv = idx.get(sw + "up_proj" + gsuf + ".svh");
      const ErallmCudaTensorView& d_tr = idx.get(sw + "down_proj" + gsuf + ".trellis");
      const ErallmCudaTensorView& d_su = idx.get(sw + "down_proj" + gsuf + ".suh");
      const ErallmCudaTensorView& d_sv = idx.get(sw + "down_proj" + gsuf + ".svh");

      uint32_t eg_cur = 0u;
      erallm::validate_moe_group_triple(g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv, d,
                                        moe_i, eg_cur);
      const uint32_t loaded_next = w6pre::add_moe_group_experts(
          loaded_e, eg_cur, ne,  // bound BEFORE any upload
          "MoE expert count exceeds num_experts at layer " + std::to_string(l_idx));

      moe_specs.push_back(erallm::MoeGroupSliceSpec{&g_tr, &g_su, &g_sv, eg_cur,
                                                    static_cast<int32_t>(g_tr.shape[3]), 0u});
      moe_specs.push_back(erallm::MoeGroupSliceSpec{&u_tr, &u_su, &u_sv, eg_cur,
                                                    static_cast<int32_t>(u_tr.shape[3]), 1u});
      moe_specs.push_back(erallm::MoeGroupSliceSpec{&d_tr, &d_su, &d_sv, eg_cur,
                                                    static_cast<int32_t>(d_tr.shape[3]), 2u});
      loaded_e = loaded_next;
      ++gi;
    }
    if (idx.has(sw + "up_proj.g" + std::to_string(gi) + ".trellis") ||
        idx.has(sw + "down_proj.g" + std::to_string(gi) + ".trellis")) {
      throw std::runtime_error("MoE group count mismatch between gate/up/down at layer " +
                               std::to_string(l_idx));
    }
    if (loaded_e != ne) {
      throw std::runtime_error("MoE expert count mismatch at layer " + std::to_string(l_idx));
    }
    erallm::upload_coalesced_moe_slices(vram, lw, moe_specs, g_rates, g_tr_p, g_su_p, g_sv_p,
                                        u_rates, u_tr_p, u_su_p, u_sv_p, d_rates, d_tr_p, d_su_p,
                                        d_sv_p);
    if (g_rates.size() != ne || u_rates.size() != ne || d_rates.size() != ne) {
      throw std::runtime_error("MoE expert count mismatch at layer " + std::to_string(l_idx));
    }

    // Append shared_expert as slot `ne` (an STQ shared expert runs fused in the MoE kernels; a non-STQ one runs
    // separately and its slot `ne` is never dereferenced: the kernels then get `num_experts = ne`).
    if (lw.sh_gate.is_stq() != lw.sh_up.is_stq() || lw.sh_gate.is_stq() != lw.sh_down.is_stq()) {
      throw std::runtime_error(lp + "mlp.shared_expert: gate/up/down mix STQ and non-STQ storage");
    }
    g_rates.push_back(lw.sh_gate.rate_n);
    g_tr_p.push_back(reinterpret_cast<int64_t>(lw.sh_gate.trellis_u32.ptr()));
    g_su_p.push_back(reinterpret_cast<int64_t>(lw.sh_gate.suh_f16.ptr()));
    g_sv_p.push_back(reinterpret_cast<int64_t>(lw.sh_gate.svh_f16.ptr()));

    u_rates.push_back(lw.sh_up.rate_n);
    u_tr_p.push_back(reinterpret_cast<int64_t>(lw.sh_up.trellis_u32.ptr()));
    u_su_p.push_back(reinterpret_cast<int64_t>(lw.sh_up.suh_f16.ptr()));
    u_sv_p.push_back(reinterpret_cast<int64_t>(lw.sh_up.svh_f16.ptr()));

    d_rates.push_back(lw.sh_down.rate_n);
    d_tr_p.push_back(reinterpret_cast<int64_t>(lw.sh_down.trellis_u32.ptr()));
    d_su_p.push_back(reinterpret_cast<int64_t>(lw.sh_down.suh_f16.ptr()));
    d_sv_p.push_back(reinterpret_cast<int64_t>(lw.sh_down.svh_f16.ptr()));

    lw.gate_rates.upload(&vram, g_rates.data(), g_rates.size(), true);
    lw.gate_trellis_p.upload(&vram, g_tr_p.data(), g_tr_p.size(), true);
    lw.gate_suh_p.upload(&vram, g_su_p.data(), g_su_p.size(), true);
    lw.gate_svh_p.upload(&vram, g_sv_p.data(), g_sv_p.size(), true);

    lw.up_rates.upload(&vram, u_rates.data(), u_rates.size(), true);
    lw.up_trellis_p.upload(&vram, u_tr_p.data(), u_tr_p.size(), true);
    lw.up_suh_p.upload(&vram, u_su_p.data(), u_su_p.size(), true);
    lw.up_svh_p.upload(&vram, u_sv_p.data(), u_sv_p.size(), true);

    lw.down_rates.upload(&vram, d_rates.data(), d_rates.size(), true);
    lw.down_trellis_p.upload(&vram, d_tr_p.data(), d_tr_p.size(), true);
    lw.down_suh_p.upload(&vram, d_su_p.data(), d_su_p.size(), true);
    lw.down_svh_p.upload(&vram, d_sv_p.data(), d_sv_p.size(), true);
  }

  // Final HC mixer + STQ-K6 lm_head
  head.hc_norm = upload_norm_plus_one_f32(
      idx, "language_model.model.hyper_connection_mixer.hc_norm.weight", h_dim);
  head.hc_dn = load_affine_hc(
      idx, "language_model.model.hyper_connection_mixer.input_mix_weight_down", hc_lr, h_dim);
  head.hc_up = load_affine_hc(
      idx, "language_model.model.hyper_connection_mixer.input_mix_weight_up", h_dim, hc_lr);
  head.lm_head = load_stq(idx, "language_model.lm_head", d, vocab_size);

  // 2. Upload Rust-precomputed RoPE tables (Default or YaRN mscale+ramp) to GPU
  cos_gpu.upload(&vram, view->rope_cos, view->rope_len, false);
  sin_gpu.upload(&vram, view->rope_sin, view->rope_len, false);

  // 3. Allocate static persistent sequence caches & static decode scratch
  gdn_states.resize(nl);
  gdn_conv_states.resize(nl);
  qsa_k_caches.resize(nl);
  qsa_v_caches.resize(nl);
  idx_k_raw_caches.resize(nl);
  idx_k_pool_caches.resize(nl);
  ple_conv_state.alloc_zero(&vram, static_cast<size_t>(h_dim) * ple_hist_len, false);

  for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
    if (layers[l_idx].is_linear) {
      gdn_states[l_idx].alloc_zero(&vram, static_cast<size_t>(gdn_nv) * gdn_dk * gdn_dv, false);
      gdn_conv_states[l_idx].alloc_zero(&vram, static_cast<size_t>(gdn_conv_dim) * (gdn_ck - 1u),
                                        false);
    } else {
      qsa_k_caches[l_idx].alloc_zero(&vram, static_cast<size_t>(max_seq) * qsa_nkv * qsa_hd, false);
      qsa_v_caches[l_idx].alloc_zero(&vram, static_cast<size_t>(max_seq) * qsa_nkv * qsa_hd, false);
      idx_k_raw_caches[l_idx].alloc_zero(&vram, static_cast<size_t>(max_seq) * idx_hd, false);
      idx_k_pool_caches[l_idx].alloc_zero(&vram, static_cast<size_t>(max_pools) * idx_hd, false);
    }
  }

  pos_buf.alloc_zero(&vram, 1u);
  emb_bf16_dev.alloc_zero(&vram, d);
  h_buf.alloc_zero(&vram, h_dim);
  ple_in_buf.alloc_zero(&vram, ple_dim);
  ple_eb_scaled_buf.alloc(&vram, ple_dim);
  ple_keys_raw_buf.alloc(&vram, h_dim);
  ple_vals_buf.alloc(&vram, d);
  ple_gated_buf.alloc(&vram, h_dim);
  ple_normed_buf.alloc(&vram, h_dim);
  ple_out_buf.alloc(&vram, h_dim);

  gdn_qkv_buf.alloc(&vram, gdn_conv_dim);
  gdn_z_buf.alloc(&vram, gdn_val_dim);
  gdn_conv_out.alloc(&vram, gdn_conv_dim);
  gdn_y_raw.alloc(&vram, gdn_val_dim);
  gdn_out_in.alloc(&vram, gdn_val_dim);
  gdn_a_buf.alloc(&vram, gdn_nv);
  gdn_b_buf.alloc(&vram, gdn_nv);

  qsa_q_buf.alloc(&vram, qsa_nq * 2u * qsa_hd);
  qsa_k_buf.alloc(&vram, qsa_nkv * qsa_hd);
  qsa_v_buf.alloc(&vram, qsa_nkv * qsa_hd);
  qsa_idx_buf.alloc(&vram, (idx_nh + idx_nkv) * idx_hd);
  qsa_q_rot.alloc(&vram, qsa_nq * qsa_hd);
  qsa_gate.alloc(&vram, qsa_nq * qsa_hd);
  qsa_idx_q_rot.alloc(&vram, idx_nh * idx_hd);
  qsa_pool_scores.alloc(&vram, max_pools);
  qsa_sel_cells.alloc(&vram, idx_budget + idx_kpool);
  qsa_sel_len.alloc_zero(&vram, 1u);
  qsa_part_out.alloc(&vram, static_cast<size_t>(qsa_nq) * qsa_split_s * qsa_hd);
  qsa_part_m.alloc(&vram, static_cast<size_t>(qsa_nq) * qsa_split_s);
  qsa_part_l.alloc(&vram, static_cast<size_t>(qsa_nq) * qsa_split_s);
  qsa_o_flat.alloc(&vram, qsa_nq * qsa_hd);

  branch_out.alloc(&vram, d);
  topk_ids_buf.alloc(&vram, topk_total);
  topk_wts_buf.alloc(&vram, topk_total);
  rtr_logits_buf.alloc(&vram, ne);
  sh_logit_buf.alloc(&vram, 1u);

  hc_a8_ok = ((h_dim % 128u) == 0u) && ((hc_lr % 64u) == 0u) && (hc_lr > 0u) && (hc_lr <= 1024u);
  hc_normed_bf16.alloc(&vram, h_dim);
  hc_mix_bf16.alloc(&vram, hc_lr);
  hc_inj_bf16.alloc(&vram, hc);
  hc_xa_f32.alloc(&vram, d);
  hc_xa_bf16.alloc(&vram, d);
  hc_up_tmp_bf16.alloc(&vram, h_dim);
  hc_hm_buf.alloc(&vram, h_dim);
  hc_dequant_scratch.alloc(&vram, std::max<size_t>(static_cast<size_t>(h_dim) * hc_lr, 1u));
  if (wave5_hc_splitk_on) {  // the affine-8b/g64 HC layout and dims passed the host-only preflight
    static_assert(w5::kHcMaxM == erallm::SPEC_M_MAX, "split-K HC4 M bound");
    hc_dn_partials.alloc(&vram, w5::hc_partials_floats(erallm::SPEC_M_MAX, hc_lr, hc));
  }

  const uint32_t qsa_in_n =
      qsa_nq * 2u * qsa_hd + 2u * qsa_nkv * qsa_hd + (idx_nh + idx_nkv) * idx_hd;
  const uint32_t gdn_in_n = gdn_conv_dim + gdn_val_dim;
  const uint32_t max_in_n = std::max(gdn_in_n, qsa_in_n);

  sk_gdn_in = erallm::recommended_split_k(d, gdn_in_n);
  sk_gdn_out = erallm::recommended_split_k(gdn_val_dim, d);
  sk_qsa_in = erallm::recommended_split_k(d, qsa_in_n);
  sk_qsa_out = erallm::recommended_split_k(qsa_nq * qsa_hd, d);
  sk_lm = ((vocab_size / 128u) >= 512u) ? 1u : erallm::recommended_split_k(d, vocab_size);

  const size_t max_ws = std::max<size_t>(
      {static_cast<size_t>(sk_gdn_in) * gdn_in_n, static_cast<size_t>(sk_gdn_out) * d,
       static_cast<size_t>(sk_qsa_in) * max_in_n, static_cast<size_t>(sk_qsa_out) * d,
       static_cast<size_t>(sk_lm) * vocab_size, 1u});
  dense_ws.alloc(&vram, max_ws);
  const uint32_t max_ctrs = std::max({max_in_n, d, vocab_size}) / 128u;
  dense_ctrs.alloc_zero(&vram, std::max(1u, max_ctrs));

  sk_gu = std::min(4u, std::max(1u, d / 128u));
  sk_dn = std::min(4u, std::max(1u, moe_i / 128u));
  partials_gu.alloc(&vram, static_cast<size_t>(topk_total) * 2u * sk_gu * moe_i);
  counters_gu.alloc_zero(&vram, static_cast<size_t>(topk_total) * (moe_i / 128u));
  down_x_prep.alloc(&vram, static_cast<size_t>(topk_total) * moe_i);
  partials_dn.alloc(&vram, static_cast<size_t>(topk_total) * (sk_dn + 1u) * d);
  counters_dn.alloc_zero(&vram, static_cast<size_t>(topk_total + 1u) * (d / 128u));
  moe_out.alloc(&vram, d);

  logits_buf.alloc(&vram, vocab_size);
  argmax_tmp_vals.alloc(&vram, 256u);
  argmax_tmp_idxs.alloc(&vram, 256u);
  next_tok_buf.alloc_zero(&vram, 1u);

  moe_bmm_bucket = dims.moe_bmm_bucket;
  // MoE prefill now uses fused STQ-MMA directly (zero FP16 weight unpack); `prefill_v_f16`
  // only needs the largest dense projection (~32 MiB instead of 128 MiB -> 96 MiB VRAM saved).
  // Prefill PLE dequantizes an affine-8 key / value projection into it before its cuBLAS GEMM.
  const size_t dense_v_elems = std::max<size_t>(
      {static_cast<size_t>(d) * gdn_conv_dim, static_cast<size_t>(gdn_val_dim) * d,
       static_cast<size_t>(d) * qsa_nq * 2u * qsa_hd, static_cast<size_t>(qsa_nq * qsa_hd) * d,
       static_cast<size_t>(d) * (idx_nh + idx_nkv) * idx_hd, static_cast<size_t>(d) * moe_i,
       ple_a8_dequant_elems(), 1u});
  prefill_v_f16.alloc(&vram, dense_v_elems);

  embed_bf16_pin.alloc(d);
  embed_pin.alloc(h_dim);
  pos_pin.alloc(1u);
  next_tok_pin.alloc(1u);
  if (probit_on) {
    probit_stats_dev.alloc_zero(&vram, 2u, false);
    probit_stats_pin.alloc(2u);
  }

  static std::atomic<uint64_t> g_next_engine_id{1u};
  engine_instance_id = g_next_engine_id.fetch_add(1u, std::memory_order_relaxed);
  chk_cuda(cudaEventCreateWithFlags(&prefill_emb_dma_ev, cudaEventDisableTiming),
           "cudaEventCreate(prefill_emb_dma_ev)");
  chk_cuda(cudaEventCreateWithFlags(&prefill_ple_dma_ev, cudaEventDisableTiming),
           "cudaEventCreate(prefill_ple_dma_ev)");
  chk_cuda(cudaEventCreateWithFlags(&tok_ready_ev, cudaEventDisableTiming),
           "cudaEventCreate(tok_ready_ev)");
  prefill_emb_dma_pending = false;
  prefill_ple_dma_pending = false;

  has_ple_l1 = (nl > 1u && layers[1].has_ple);
  if (has_ple_l1) {
    ple_streamer.init(&vram, host_ctx, ple_step_batch_bf16, ple_dim);
  }
  init_spec_verify_state(idx, verify_path);
  init_dense_scratch();  // after the MTP head: it scans trunk, head and MTP dense linears
  pos = 0;
}

extern "C" {

ErallmCudaEngine* erallm_cuda_engine_create_v5(const ErallmCudaBundleView* view, char* err_buf,
                                               size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {  // deferred teardowns are drained inside `init_from_bundle`, after its whole host-only preflight
    if (view == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_engine_create_v5: view is null");
      return nullptr;
    }
    w6prof::EngineBind prof_bind(
        nullptr);  // init / graph warmup never reach a caller engine's profiler
    erallm::DeviceScope dev_scope;
    // Device-aware owner: a failed init OR a throwing `finish()` (the caller's device may already be selected
    // again) frees the engine only with ITS device selected, or queues it; the create error is kept unchanged.
    std::unique_ptr<ErallmCudaEngine, erallm::EngineUnwindDeleter> eng(new ErallmCudaEngine());
    eng->init_from_bundle(view, dev_scope);
    dev_scope.finish();  // checked restore of the caller's device
    return eng.release();
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return nullptr;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_engine_create_v5: unknown C++ exception");
    return nullptr;
  }
}

}  // extern "C"
