use std::ffi::{c_char, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::sync::{Arc, Mutex};

use erallm_assets::{EmbedHostTable, PleSequenceHasher};
use erallm_runtime::{MemoryStats, ModelConfig, RopeConfig};

use super::*;

/// The 280-byte `ErallmCudaBundleView` is ABI `_v5` (probit mode/taper/stats fields appended): the header (and so the
/// exported C++ definition and the `extern "C"` binding in `ffi.rs`) must name only `erallm_cuda_engine_create_v5`,
/// never the 272-byte `_v4`, the 248-byte `_v3`, or the 240-byte `_v2`.
#[test]
fn bundle_view_create_symbol_is_v5() {
    let header = include_str!("../csrc/include/erallm_cuda.h");
    assert!(header.contains("ErallmCudaEngine* erallm_cuda_engine_create_v5("));
    assert!(!header.contains("erallm_cuda_engine_create_v4("));
    assert!(!header.contains("erallm_cuda_engine_create_v3("));
    assert!(!header.contains("erallm_cuda_engine_create_v2("));
    assert!(header.contains("int32_t erallm_cuda_probit_stats("));
    assert_eq!(size_of::<ErallmCudaBundleView>(), 280);
    #[cfg(feature = "cuda")]
    {
        type CreateV5 = unsafe extern "C" fn(
            *const ErallmCudaBundleView,
            *mut c_char,
            usize,
        ) -> *mut ErallmCudaEngine;
        let create: CreateV5 = ffi::erallm_cuda_engine_create_v5;
        assert_ne!(create as usize, 0);
        type ProbitStatsFn = unsafe extern "C" fn(
            *mut ErallmCudaEngine,
            *mut ffi::ErallmCudaProbitStats,
            i32,
            *mut c_char,
            usize,
        ) -> i32;
        let pstats: ProbitStatsFn = ffi::erallm_cuda_probit_stats;
        assert_ne!(pstats as usize, 0);
    }
}

#[test]
fn c_abi_struct_layouts_match_erallm_cuda_header() {
    assert_eq!(size_of::<ErallmCudaTensorView>(), 64);
    assert_eq!(align_of::<ErallmCudaTensorView>(), 8);
    assert_eq!(offset_of!(ErallmCudaTensorView, name), 0);
    assert_eq!(offset_of!(ErallmCudaTensorView, data), 8);
    assert_eq!(offset_of!(ErallmCudaTensorView, nbytes), 16);
    assert_eq!(offset_of!(ErallmCudaTensorView, dtype), 24);
    assert_eq!(offset_of!(ErallmCudaTensorView, ndim), 28);
    assert_eq!(offset_of!(ErallmCudaTensorView, shape), 32);

    assert_eq!(size_of::<ErallmCudaQuantHint>(), 16);
    assert_eq!(align_of::<ErallmCudaQuantHint>(), 8);
    assert_eq!(offset_of!(ErallmCudaQuantHint, name), 0);
    assert_eq!(offset_of!(ErallmCudaQuantHint, bits), 8);
    assert_eq!(offset_of!(ErallmCudaQuantHint, group_size), 12);

    assert_eq!(size_of::<ErallmCudaModelConfig>(), 144);
    assert_eq!(align_of::<ErallmCudaModelConfig>(), 8);
    assert_eq!(offset_of!(ErallmCudaModelConfig, num_hidden_layers), 0);
    assert_eq!(offset_of!(ErallmCudaModelConfig, rms_norm_eps), 32);
    assert_eq!(offset_of!(ErallmCudaModelConfig, ple_weight_scale), 36);
    assert_eq!(offset_of!(ErallmCudaModelConfig, head_dim), 68);
    assert_eq!(offset_of!(ErallmCudaModelConfig, rot_dim), 72);
    assert_eq!(offset_of!(ErallmCudaModelConfig, indexer_head_dim), 84);
    assert_eq!(offset_of!(ErallmCudaModelConfig, max_seq), 112);
    assert_eq!(offset_of!(ErallmCudaModelConfig, device_id), 116);
    assert_eq!(
        offset_of!(ErallmCudaModelConfig, host_ram_ple_embed_bytes),
        128
    );
    assert_eq!(offset_of!(ErallmCudaModelConfig, norm_zero_centred), 136);
    assert_eq!(offset_of!(ErallmCudaModelConfig, reserved_cfg), 140);

    assert_eq!(size_of::<ErallmCudaBundleView>(), 280);
    assert_eq!(align_of::<ErallmCudaBundleView>(), 8);
    assert_eq!(offset_of!(ErallmCudaBundleView, config), 0);
    assert_eq!(offset_of!(ErallmCudaBundleView, layer_is_linear), 144);
    assert_eq!(offset_of!(ErallmCudaBundleView, layer_has_ple), 152);
    assert_eq!(offset_of!(ErallmCudaBundleView, rope_cos), 160);
    assert_eq!(offset_of!(ErallmCudaBundleView, rope_sin), 168);
    assert_eq!(offset_of!(ErallmCudaBundleView, rope_len), 176);
    assert_eq!(offset_of!(ErallmCudaBundleView, tensors), 184);
    assert_eq!(offset_of!(ErallmCudaBundleView, num_tensors), 192);
    assert_eq!(offset_of!(ErallmCudaBundleView, quant_overrides), 200);
    assert_eq!(offset_of!(ErallmCudaBundleView, num_quant_overrides), 208);
    assert_eq!(offset_of!(ErallmCudaBundleView, host_ctx), 216);
    assert_eq!(offset_of!(ErallmCudaBundleView, embed_lookup_bf16), 224);
    assert_eq!(offset_of!(ErallmCudaBundleView, ple_step_batch_bf16), 232);
    assert_eq!(offset_of!(ErallmCudaBundleView, mtp_enabled), 240);
    assert_eq!(offset_of!(ErallmCudaBundleView, reserved_flags), 244);
    assert_eq!(offset_of!(ErallmCudaBundleView, probit_sigmas), 248);
    assert_eq!(offset_of!(ErallmCudaBundleView, probit_num_sigmas), 256);
    assert_eq!(offset_of!(ErallmCudaBundleView, probit_tau), 264);
    assert_eq!(offset_of!(ErallmCudaBundleView, probit_flags), 268);
    assert_eq!(offset_of!(ErallmCudaBundleView, probit_taper_lo), 272);
    assert_eq!(offset_of!(ErallmCudaBundleView, reserved_probit), 276);

    assert_eq!(size_of::<ffi::ErallmCudaProbitStats>(), 16);
    assert_eq!(align_of::<ffi::ErallmCudaProbitStats>(), 8);
    assert_eq!(offset_of!(ffi::ErallmCudaProbitStats, extra_dispatches), 0);
    assert_eq!(
        offset_of!(ffi::ErallmCudaProbitStats, total_token_layers),
        8
    );

    assert_eq!(size_of::<ErallmCudaMemStats>(), 48);
    assert_eq!(align_of::<ErallmCudaMemStats>(), 8);
    assert_eq!(offset_of!(ErallmCudaMemStats, vram_weights_gib), 0);
    assert_eq!(offset_of!(ErallmCudaMemStats, vram_allocated_gib), 8);
    assert_eq!(offset_of!(ErallmCudaMemStats, vram_peak_gib), 16);
    assert_eq!(offset_of!(ErallmCudaMemStats, host_ram_ple_embed_gib), 24);
    assert_eq!(offset_of!(ErallmCudaMemStats, host_ram_peak_gib), 32);
    assert_eq!(offset_of!(ErallmCudaMemStats, cuda_graph_enabled), 40);
    assert_eq!(offset_of!(ErallmCudaMemStats, reserved), 44);
}

#[test]
fn ffi_conversions_and_error_buffer_decoding() {
    assert_eq!(dtype_name_to_cuda("BF16"), Some(ERALLM_CUDA_DTYPE_BF16));
    assert_eq!(dtype_name_to_cuda("U16"), Some(ERALLM_CUDA_DTYPE_U16));
    assert_eq!(dtype_name_to_cuda("U32"), Some(ERALLM_CUDA_DTYPE_U32));
    assert_eq!(dtype_name_to_cuda("UNKNOWN"), None);

    let cms = ErallmCudaMemStats {
        vram_weights_gib: 18.2,
        vram_allocated_gib: 19.5,
        vram_peak_gib: 20.1,
        host_ram_ple_embed_gib: 8.4,
        host_ram_peak_gib: 9.1,
        cuda_graph_enabled: 1,
        reserved: 0,
    };
    let ms = MemoryStats::from(cms);
    assert_eq!(
        ms.metadata.get("cuda_graph").map(String::as_str),
        Some("true")
    );
    assert!((ms.vram_peak_gib - 20.1).abs() < 1e-9);
    assert!((ms.rss_gib - 9.1).abs() < 1e-9);

    let mut buf = [0 as c_char; 32];
    for (i, &b) in b"cuda oom".iter().enumerate() {
        buf[i] = b as c_char;
    }
    assert_eq!(decode_c_err_buf(&buf), "cuda oom");

    let full = [b'X' as c_char; 4];
    assert_eq!(decode_c_err_buf(&full), "XXXX");

    let empty = [0 as c_char; 8];
    assert_eq!(decode_c_err_buf(&empty), "");

    // B1: Reserved internal namespace keys must be rejected when imported from checkpoints.
    assert!(validate_checkpoint_tensor_name("__erallm.frt1_cache_path").is_err());
    assert!(validate_checkpoint_tensor_name("__erallm.custom_meta").is_err());
    assert!(validate_checkpoint_tensor_name("language_model.lm_head.trellis").is_ok());
}

#[test]
fn eager_cuda_limits_reject_512_experts_and_oversized_head_dims() {
    let q4 = ModelConfig::qwen4_35b();
    validate_cuda_model_limits(&q4, 4096, 0).expect("Qwen4-35B fits single-GPU CUDA limits");

    // BLOCKER 3: 512 experts (e.g. Qwen3.8-125B) must fail cleanly before CUDA init.
    let q38 = ModelConfig::qwen38_125b();
    let err = validate_cuda_model_limits(&q38, 4096, 0).unwrap_err();
    assert!(err.to_string().contains("256"), "unexpected error: {err}");

    // BLOCKER 4: head_dim > 256, idx_head_dim > 256, or rot_dim > head_dim must fail cleanly.
    let mut bad_hd = q4.clone();
    bad_hd.qsa_head_dim = 288;
    assert!(validate_cuda_model_limits(&bad_hd, 4096, 0).is_err());

    let mut bad_idx = q4.clone();
    bad_idx.idx_head_dim = 288;
    assert!(validate_cuda_model_limits(&bad_idx, 4096, 0).is_err());

    let mut bad_rot = q4.clone();
    bad_rot.qsa_head_dim = 32;
    bad_rot.rope = RopeConfig::Default {
        theta: 1e7,
        rot_dim: 64,
    };
    assert!(validate_cuda_model_limits(&bad_rot, 4096, 0).is_err());

    // Multiple PLE layers share one convolution state -> must fail upfront before opening weights.
    let mut multi_ple = q4.clone();
    multi_ple.ple_layer_ids = vec![2, 4];
    let ple_err = validate_cuda_model_limits(&multi_ple, 4096, 0).unwrap_err();
    assert!(
        ple_err.to_string().contains("at most 1 PLE layer"),
        "unexpected error: {ple_err}"
    );

    // Unsupported GDN key head dim (96), unrepresentable num_layers (no O(num_layers) OOM!),
    // 32-bit overflow in indexer_n_heads * indexer_head_dim, and non-128 vocab must fail in preflight.
    let mut bad_gdn_dk = q4.clone();
    bad_gdn_dk.gdn_key_head_dim = 96;
    assert!(validate_cuda_model_limits(&bad_gdn_dk, 4096, 0).is_err());

    let mut huge_layers = q4.clone();
    huge_layers.num_layers = usize::MAX;
    huge_layers.ple_layer_ids = vec![];
    assert!(validate_cuda_model_limits(&huge_layers, 4096, 0).is_err());

    let mut wrap_idx = q4.clone();
    wrap_idx.idx_num_heads = 0x0400_0001;
    wrap_idx.idx_head_dim = 64;
    assert!(validate_cuda_model_limits(&wrap_idx, 4096, 0).is_err());

    let mut bad_vocab = q4.clone();
    bad_vocab.vocab = 144;
    assert!(validate_cuda_model_limits(&bad_vocab, 4096, 0).is_err());

    // Prefill T*ple_dim 32-bit wrap (2048 * 2^21 == 2^32), PLE history overflow, and oversized
    // quantization group_size must all fail in preflight BEFORE shard opening.
    let mut wrap_ple = q4;
    wrap_ple.ple_dim = 1 << 21;
    let err = validate_cuda_model_limits(&wrap_ple, 2048, 0).unwrap_err();
    assert!(err.to_string().contains("overflow"), "unexpected: {err}");
}

#[test]
fn eager_cuda_limits_reject_grid_y_smem_ple_and_quant_overflows() {
    let q4 = ModelConfig::qwen4_35b();
    // R6/R7: CUDA hardware grid.y (<= 65535) and 48 KiB block shared-memory bounds (128-aligned
    // fixtures so every assertion hits the exact grid.y / shared-memory diagnostic).
    let mut gdn_grid = q4.clone();
    gdn_grid.gdn_key_heads = 1;
    gdn_grid.gdn_value_heads = 1;
    gdn_grid.gdn_key_head_dim = 64;
    gdn_grid.gdn_value_head_dim = 1_048_576; // ceil(DV/16) == 65536 > 65535
    let err = validate_cuda_model_limits(&gdn_grid, 2, 0).unwrap_err();
    assert!(err.to_string().contains("grid.y"), "unexpected: {err}");

    let mut qsa_grid = q4.clone();
    qsa_grid.qsa_q_heads = 65_536;
    qsa_grid.qsa_kv_heads = 1;
    qsa_grid.qsa_head_dim = 128; // qsa_kv_dim = 128 (128-aligned)
    let err = validate_cuda_model_limits(&qsa_grid, 2, 0).unwrap_err();
    assert!(err.to_string().contains("grid.y"), "unexpected: {err}");

    let mut idx_grid = q4.clone();
    idx_grid.idx_num_heads = 65_536;
    idx_grid.idx_head_dim = 128; // idx_qk_dim = 65537*128 (128-aligned)
    let err = validate_cuda_model_limits(&idx_grid, 2, 0).unwrap_err();
    assert!(err.to_string().contains("grid.y"), "unexpected: {err}");

    let mut moe_smem = q4.clone();
    moe_smem.moe_intermediate_size = 16_384; // 64 KiB dynamic smem > 48 KiB default
    moe_smem.shared_intermediate_size = 16_384;
    let err = validate_cuda_model_limits(&moe_smem, 2048, 0).unwrap_err();
    assert!(
        err.to_string().contains("shared-memory"),
        "unexpected: {err}"
    );

    let mut hidden_smem = q4.clone();
    hidden_smem.hidden_size = 16_384;
    let err = validate_cuda_model_limits(&hidden_smem, 2048, 0).unwrap_err();
    assert!(
        err.to_string().contains("shared-memory"),
        "unexpected: {err}"
    );

    let mut hc_smem = q4.clone();
    hc_smem.hc_lowrank = 2048; // exceeds s_mix[1024]
    let err = validate_cuda_model_limits(&hc_smem, 2048, 0).unwrap_err();
    assert!(
        err.to_string().contains("shared-memory"),
        "unexpected: {err}"
    );

    let mut huge_ple_ck = q4.clone();
    huge_ple_ck.ple_conv_kernel = 715_827_884; // (715827883 * 3) > i32::MAX
    assert!(validate_cuda_model_limits(&huge_ple_ck, 4096, 0).is_err());

    let bad_quant_meta = CheckpointMeta {
        config: q4,
        ngram_size: 3,
        default_quant: QuantHint {
            bits: 8,
            group_size: usize::MAX,
        },
        quant_overrides: std::collections::HashMap::new(),
    };
    assert!(validate_cuda_bundle_meta_limits(&bad_quant_meta, 4096, 0).is_err());
}

#[test]
fn host_callbacks_decode_embed_reset_ple_and_guard_null_or_oob() {
    use std::mem::MaybeUninit;

    let weights = vec![
        0x3F80u16, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100,
    ];
    let embed = EmbedHostTable::from_bf16_rows(weights.clone(), 2, 4).unwrap();
    let hasher = PleSequenceHasher::default_qwen4().unwrap();
    // Mismatched hidden_size or vocab_size must be rejected at HostCallbackState::new.
    assert!(HostCallbackState::new(embed.clone(), None, hasher.clone(), 2, 8, 2048).is_err());
    assert!(HostCallbackState::new(embed.clone(), None, hasher.clone(), 4, 4, 2048).is_err());

    let state = Box::new(HostCallbackState::new(embed, None, hasher, 2, 4, 2048).unwrap());
    let ctx = (&*state as *const HostCallbackState) as *mut c_void;

    // Fresh uninitialized buffer pointer (mirrors raw `cudaHostAlloc` before zero-init).
    let ids = [1u32, 0u32];
    let mut uninit_out = [MaybeUninit::<u16>::uninit(); 8];
    // SAFETY: `ctx`, `ids`, and `uninit_out` are valid writable buffers; callback zero-inits first.
    let rc = unsafe {
        rust_embed_lookup_bf16(
            ctx,
            ids.as_ptr(),
            ids.len(),
            uninit_out.as_mut_ptr().cast::<u16>(),
        )
    };
    assert_eq!(rc, 0);
    let out: [u16; 8] = std::array::from_fn(|i| unsafe { uninit_out[i].assume_init() });
    assert_eq!(&out[0..4], &weights[4..8]);
    assert_eq!(&out[4..8], &weights[0..4]);

    let mut out = [0u16; 8];
    // OOB token and null pointers must return non-zero without panicking across FFI.
    let bad_id = [99u32];
    let rc_oob = unsafe { rust_embed_lookup_bf16(ctx, bad_id.as_ptr(), 1, out.as_mut_ptr()) };
    assert_ne!(rc_oob, 0);
    let rc_null =
        unsafe { rust_embed_lookup_bf16(std::ptr::null_mut(), ids.as_ptr(), 1, out.as_mut_ptr()) };
    assert_ne!(rc_null, 0);

    // Prefill-sized lookups take the row-parallel path: byte-identical rows; any OOB row fails the call.
    let mut many: Vec<u32> = (0..1000u32).map(|i| u32::from(i % 3 == 0)).collect();
    let mut big = vec![0u16; many.len() * 4];
    let rc_many =
        unsafe { rust_embed_lookup_bf16(ctx, many.as_ptr(), many.len(), big.as_mut_ptr()) };
    assert_eq!(rc_many, 0);
    for (t, &id) in many.iter().enumerate() {
        let row = id as usize * 4;
        assert_eq!(&big[t * 4..t * 4 + 4], &weights[row..row + 4]);
    }
    many[777] = 99;
    let rc_many_oob =
        unsafe { rust_embed_lookup_bf16(ctx, many.as_ptr(), many.len(), big.as_mut_ptr()) };
    assert_ne!(rc_many_oob, 0);

    // PLE reset-only (`n == 0, reset_hasher == 1`) succeeds even without a PLE file.
    let rc_reset =
        unsafe { rust_ple_step_batch_bf16(ctx, std::ptr::null(), 0, 1, std::ptr::null_mut()) };
    assert_eq!(rc_reset, 0);
    // PLE decode with `n == 1` fails cleanly when `ple_engine` is `None`.
    let mut ple_out = [MaybeUninit::<u16>::uninit(); 2048];
    let rc_no_ple = unsafe {
        rust_ple_step_batch_bf16(ctx, ids.as_ptr(), 1, 0, ple_out.as_mut_ptr().cast::<u16>())
    };
    assert_ne!(rc_no_ple, 0);
}

#[test]
fn engine_drops_strictly_before_host_state_field_order() {
    struct RecordDrop(&'static str, Arc<Mutex<Vec<&'static str>>>);
    impl Drop for RecordDrop {
        fn drop(&mut self) {
            self.1.lock().unwrap().push(self.0);
        }
    }
    struct MirrorDevice {
        _engine: RecordDrop,
        _host_state: RecordDrop,
    }
    let log = Arc::new(Mutex::new(Vec::new()));
    {
        let _dev = MirrorDevice {
            _engine: RecordDrop("engine_destroy", Arc::clone(&log)),
            _host_state: RecordDrop("host_state_drop", Arc::clone(&log)),
        };
    }
    assert_eq!(
        *log.lock().unwrap(),
        vec!["engine_destroy", "host_state_drop"]
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_factory_reports_unavailable_without_feature() {
    assert!(!cuda_feature_enabled());
    let f = factory();
    assert_eq!(f.id(), "cuda");
    assert!(!f.is_available());
    let spec = BackendLoadSpec::new("/models/qwen4-35b");
    assert_eq!(spec.effective_model_name("erallm-cuda"), "qwen4-35b");
    let err = f
        .open(&spec)
        .err()
        .expect("unavailable without cuda feature");
    assert_eq!(err.code(), "backend_unavailable");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_open_rejects_512_experts_before_opening_shards_or_embed() {
    use erallm_runtime::fixtures::{qwen4_checkpoint, read_manifest, write_manifest};
    // Native v1 manifest whose topology declares 512 experts: CUDA must reject it before
    // trying to open shards, the embed table, or PLE assets.
    let dir = qwen4_checkpoint("erallm_cuda_512e_early");
    let mut m = read_manifest(&dir);
    m["architecture"]["topology"]["num_experts"] = 512.into();
    write_manifest(&dir, &m);
    let spec = BackendLoadSpec::new(&dir);
    let err = CudaStepDevice::open(&spec)
        .err()
        .expect("512-expert config must fail before opening weights");
    erallm_runtime::fixtures::cleanup(&dir);
    assert!(
        err.to_string().contains("256"),
        "expected expert-limit error before shard open, got: {err}"
    );
}

#[test]
fn cuda_per_device_contention_registry_isolates_devices_and_reclaims_weak() {
    let dev_a = 10_001;
    let dev_b = 10_002;
    let ta = spec_runtime::contention_for_device(dev_a);
    let tb = spec_runtime::contention_for_device(dev_b);
    let ga = ta.begin_op();
    let _gb = tb.begin_op();
    assert_eq!(notify_cuda_contention_epoch(dev_b), 1);
    assert!(!ga.epoch_moved());
    assert_eq!(notify_cuda_contention_epoch(dev_a), 1);
    assert!(ga.epoch_moved());
    drop(ga);

    let unused_dev = 99_991;
    assert_eq!(notify_cuda_contention_epoch(unused_dev), 0);
    assert!(!spec_runtime::contention_registry_contains_key(unused_dev));

    let temp_dev = 99_992;
    {
        let _tmp = spec_runtime::contention_for_device(temp_dev);
        assert!(spec_runtime::contention_registry_contains_key(temp_dev));
        assert!(notify_cuda_contention_epoch(temp_dev) >= 1);
    }
    assert_eq!(notify_cuda_contention_epoch(temp_dev), 0);
    assert!(!spec_runtime::contention_registry_contains_key(temp_dev));
}

#[test]
fn cuda_capacity_guards_and_prealloc_prefix_snapshot_size_estimator() {
    assert!(factory().auto_selectable());
    assert!(spec_runtime::check_cuda_prefill_capacity(64, 64).is_ok());
    let pre_err = spec_runtime::check_cuda_prefill_capacity(65, 64).unwrap_err();
    assert_eq!(pre_err.code(), "context_length_exceeded");
    assert!(matches!(
        pre_err,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 65,
            max_context: 64
        }
    ));
    assert!(spec_runtime::check_cuda_decode_ready(63, 64).is_ok());
    let dec_err = spec_runtime::check_cuda_decode_ready(64, 64).unwrap_err();
    assert_eq!(dec_err.code(), "context_length_exceeded");
    assert!(matches!(
        dec_err,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 65,
            max_context: 64
        }
    ));

    let cfg = ModelConfig::qwen4_35b();
    let linear: Vec<bool> = (0..cfg.num_layers)
        .map(|i| (i + 1) % cfg.full_attn_interval != 0)
        .collect();
    // Exact byte formula check for Qwen4-35B (30 GDN + 10 QSA, ple_dilation=3) at L=128:
    // GDN layer = 32*128*128*4 (2,097,152) + (2*16*128 + 32*128)*3*4 (98,304) = 2,195,456 B
    // QSA layer @128 = 128*2*256*4 (262,144) + (128+32)*128*4 (81,920) = 344,064 B
    // Shared = h_dim(8192) * (ple_hist_len=(4-1)*3=9) * 4 (294,912) + 8192*4 (32,768) = 327,680 B
    let expected_no_mtp = 30 * 2_195_456 + 10 * 344_064 + 327_680;
    assert_eq!(
        spec_runtime::estimate_cuda_prefix_snapshot_bytes(&cfg, &linear, 3, false, 128),
        Some(expected_no_mtp)
    );
    // With MTP at L=128: adds mtp_last_h (32,768) + mtp_kv @127 (127*2*256*4 + (127+31)*128*4 = 340,992).
    let expected_mtp = expected_no_mtp + 32_768 + (127 * 2 * 256 * 4) + ((127 + 31) * 128 * 4);
    assert_eq!(
        spec_runtime::estimate_cuda_prefix_snapshot_bytes(&cfg, &linear, 3, true, 128),
        Some(expected_mtp)
    );
    // Exceeds a 1 MiB budget -> pre-alloc estimator skips capture BEFORE allocating or DMA.
    assert!(expected_mtp > 1024 * 1024);
    // Invalid / overflowing inputs return None (Skip).
    assert_eq!(
        spec_runtime::estimate_cuda_prefix_snapshot_bytes(&cfg, &linear, 3, true, 0),
        None
    );
    assert_eq!(
        spec_runtime::estimate_cuda_prefix_snapshot_bytes(&cfg, &linear, 0, true, 128),
        None
    );
    assert_eq!(
        spec_runtime::estimate_cuda_prefix_snapshot_bytes(&cfg, &linear, 3, true, usize::MAX),
        None
    );

    // R4-M1 + R5-M1: Only explicit Phase-1 `HOST_ALLOC_FAILED:` skips caching without invalidating
    // the live session; bare `std::bad_alloc`, outer fatal OOM during CUDA error formatting, and
    // device/sync/corruption/empty null returns all propagate as fatal FFI errors.
    assert!(spec_runtime::classify_cuda_snapshot_null_err(
        "HOST_ALLOC_FAILED: erallm_cuda_prefix_snapshot_create: host allocation failed"
    )
    .is_ok());
    assert!(spec_runtime::classify_cuda_snapshot_null_err("std::bad_alloc").is_err());
    assert!(spec_runtime::classify_cuda_snapshot_null_err(
        "erallm_cuda_prefix_snapshot_create: fatal host allocation failure during CUDA error path"
    )
    .is_err());
    assert!(
        spec_runtime::classify_cuda_snapshot_null_err("sync(prefix_snap_done): device error")
            .is_err()
    );
    assert!(spec_runtime::classify_cuda_snapshot_null_err(
        "erallm_cuda_prefix_snapshot_create: engine state corrupted"
    )
    .is_err());
    assert!(spec_runtime::classify_cuda_snapshot_null_err("").is_err());
}

#[test]
fn cuda_mtp_max_drafts_comes_only_from_the_native_engine_handle() {
    use spec_runtime::{
        clamp_draft_count, has_mtp_from_native, mtp_max_drafts_from_native, vocab_size_from_native,
        CUDA_MTP_MAX_DRAFTS_CAP,
    };
    assert_eq!(CUDA_MTP_MAX_DRAFTS_CAP, 4);
    // The adapter never reads `ERALLM_CUDA_MTP_MAX_DRAFTS`: its cap is the value the native engine validated
    // at init and reports through `erallm_cuda_mtp_max_drafts` (no second parser, no default substitution).
    // Every native cap 1..=4 is accepted and requested end-to-end; draft counts never exceed it.
    for cap in 1..=CUDA_MTP_MAX_DRAFTS_CAP {
        let raw = i32::try_from(cap).unwrap();
        assert_eq!(mtp_max_drafts_from_native(raw).unwrap(), cap);
        for dlen in 0..=CUDA_MTP_MAX_DRAFTS_CAP + 2 {
            let n = clamp_draft_count(dlen, cap);
            assert_eq!(n, dlen.min(cap));
            assert!(n <= CUDA_MTP_MAX_DRAFTS_CAP);
        }
    }
    // 0 = null / latched engine; out-of-range values are rejected, never defaulted to 2.
    for raw in [0, -1, 5, 9, i32::MIN, i32::MAX] {
        let err = mtp_max_drafts_from_native(raw).unwrap_err();
        assert!(
            err.to_string().contains("erallm_cuda_mtp_max_drafts"),
            "{err}"
        );
    }
    // Latched-engine returns of the other getters are rejected too (no silent fallback).
    assert_eq!(vocab_size_from_native(248_320).unwrap(), 248_320);
    assert!(vocab_size_from_native(0).is_err() && vocab_size_from_native(-3).is_err());
    assert!(has_mtp_from_native(1).unwrap() && !has_mtp_from_native(0).unwrap());
    assert!(has_mtp_from_native(-1).is_err() && has_mtp_from_native(2).is_err());
    // want_drafts = 0 (no drafts requested) always yields 0 valid drafts.
    assert_eq!(clamp_draft_count(3, 0), 0);
}
