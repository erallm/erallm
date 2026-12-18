use super::*;

#[cfg(target_os = "macos")]
#[path = "tests_m4.rs"]
mod m4_silicon;

/// NaN/Inf-safe max absolute logit diff reporting the exact first non-finite token index (m4).
pub(crate) fn checked_max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!(
            "logits length mismatch: {} != {}",
            a.len(),
            b.len()
        ));
    }
    let mut best = 0.0f32;
    for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "non-finite logit at token index {idx} (a={x}, b={y})"
            ));
        }
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    Ok(best)
}

#[test]
fn metal_defaults_preserve_hc2mma_m1_off_and_prefill_m_256() {
    // ADR-0003 Wave 2: the ceiling lifts to 4096 on macOS (opt-in, Wave 6G-2), the default chunk stays 256.
    let want_max = if cfg!(target_os = "macos") { 4096 } else { 256 };
    assert_eq!(prefill_m_max(), want_max);
    assert_eq!(DEFAULT_PREFILL_M, 256);
    if std::env::var_os("Q38_HC2MMA_M1").is_none() {
        assert!(!hc2mma_m1_enabled());
    }
    let f = factory();
    assert_eq!(f.id(), "metal");
    assert_eq!(f.is_available(), cfg!(target_os = "macos"));
    let spec = erallm_runtime::BackendLoadSpec::new("/models/qwen4-35b");
    assert_eq!(spec.effective_model_name("erallm-metal"), "qwen4-35b");
    assert_eq!(spec.prefill_m, 256);
    assert_eq!(spec.speculative, erallm_runtime::SpeculativeMode::Auto);

    let diag = f.diagnose();
    assert_eq!(
        diag.details.get("prefill_m_max").map(String::as_str),
        Some(want_max.to_string().as_str())
    );
    assert!(diag.details.contains_key("hc2mma_m1"));

    // MTP/MxDc budget check covers 2..=6 with worst-case draft lookahead + overflow safety.
    assert!(!backend::mtp_step_fits(100, 100, 100, 1, 4096, 4160));
    for mm in 2..=6 {
        assert!(backend::mtp_step_fits(100, 100, 100, mm, 4096, 4160));
    }
    assert!(!backend::mtp_step_fits(100, 100, 100, 7, 4096, 4160));
    assert!(backend::mtp_step_fits(4091, 4091, 4091, 3, 4096, 4160));
    assert!(!backend::mtp_step_fits(4092, 4092, 4092, 3, 4096, 4160));
    assert!(backend::mtp_step_fits(4092, 4092, 4092, 2, 4096, 4160));
    assert!(backend::mtp_step_fits(4088, 4088, 4088, 6, 4096, 4160));
    assert!(!backend::mtp_step_fits(4089, 4089, 4089, 6, 4096, 4160));
    assert!(!backend::mtp_step_fits(100, 100, 4092, 3, 4096, 4160));
    assert!(!backend::mtp_step_fits(4159, 100, 100, 3, 4096, 4160));
    assert!(!backend::mtp_step_fits(usize::MAX, 0, 0, 2, 4096, 4160));
    assert!(!backend::mtp_step_fits(0, usize::MAX, 0, 2, 4096, 4160));

    assert_eq!(backend::max_spec_width(100, 100, 4096, 4160), 6);
    assert_eq!(backend::max_spec_width(4090, 4090, 4096, 4160), 4);
    assert_eq!(backend::max_spec_width(4092, 4092, 4096, 4160), 2);
    assert_eq!(backend::max_spec_width(4093, 4093, 4096, 4160), 1);
}

#[test]
fn m4_nan_safe_logits_diff_reports_first_offending_index_0gpu() {
    assert!(
        (checked_max_abs_diff(&[1.0, 2.5, -3.0], &[1.0, 2.0, -3.25]).unwrap() - 0.5).abs() < 1e-6
    );
    let err_nan =
        checked_max_abs_diff(&[1.0, f32::NAN, 3.0], &[1.0, 2.0, 3.0]).expect_err("NaN must fail");
    assert!(err_nan.contains("index 1"), "got: {err_nan}");
    let err_inf = checked_max_abs_diff(&[1.0, 2.0, 3.0], &[1.0, 2.0, f32::INFINITY])
        .expect_err("Inf must fail");
    assert!(err_inf.contains("index 2"), "got: {err_inf}");
    assert!(checked_max_abs_diff(&[1.0], &[1.0, 2.0]).is_err());
}

#[test]
fn m1_logits_to_greedy_observes_anchor_before_pld_candidates_0gpu() {
    use backend::spec_runtime::{
        build_metal_session_parts, MetalSpecEnvConfig, METAL_SPEC_ENV_NAMES,
    };

    let cfg = MetalSpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
    let (mut rt, _) = build_metal_session_parts(
        cfg,
        false,
        true,
        128,
        "10.10,12.10,14.20,17.20,19.10,20.40",
        2,
        true,
        false,
    );
    rt.cur_pos = 10;
    rt.pld.observe(&[10, 20, 30, 40, 50, 60, 99, 10, 20]);
    rt.pld_needs_anchor = true;
    // Before observing the anchor `30`, PLD tail ends at `[10, 20]` and cannot extend.
    assert_eq!(rt.build_candidates(30, 1000, 6), vec![30]);
    // Simulates `decode_unified_greedy` observing the sampled anchor after a `Logits` step.
    rt.observe_anchor_if_needed(30);
    assert!(!rt.pld_needs_anchor);
    assert_eq!(
        rt.build_candidates(30, 1000, 6),
        vec![30, 40, 50, 60, 99, 10]
    );
}

#[cfg(target_os = "macos")]
#[test]
fn b2_allocated_prefill_m_bounds_chunk_plan_independently_of_global_0gpu() {
    let allocated_prefill_m = 32usize;
    let chunks = prefill::plan_chunks(0, 100, allocated_prefill_m);
    assert!(chunks.iter().all(|&(_, mc)| mc <= allocated_prefill_m));
    assert_eq!(chunks, vec![(0, 32), (32, 32), (64, 32), (96, 4)]);
}

#[cfg(target_os = "macos")]
#[test]
fn offline_stq_msl_codegen_covers_both_architectures_0gpu() {
    let msl35 = dump_stq_msl_for_audit("qwen4-35b").expect("35b stq msl");
    let msl125 = dump_stq_msl_for_audit("qwen3.8").expect("125b stq msl");
    assert!(msl35.contains("k_ple_spec1_unif"));
    assert!(msl35.contains("k_stq_k6_mma_pf"));
    assert!(msl125.contains("k_ple_spec1_unif"));
    assert_ne!(msl35, msl125);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_open_returns_structured_errors_without_panicking_0gpu() {
    use erallm_runtime::BackendLoadSpec;
    use std::path::Path;

    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!("metal_open_err_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // 0. Unknown --backend-opt rejected before touching filesystem or Metal.
    let mut opt_spec = BackendLoadSpec::new(&base);
    opt_spec.extra.insert("unknown_key".into(), "1".into());
    let err = MetalStepDevice::open(&opt_spec)
        .err()
        .expect("unknown backend opt must error");
    assert_eq!(err.code(), "invalid_input");

    // 1. Missing directory -> config_error (no panic).
    let missing = base.join("does_not_exist");
    let err = MetalStepDevice::open(&BackendLoadSpec::new(&missing))
        .err()
        .expect("missing dir must error");
    assert_eq!(err.code(), "config_error");

    // 2. Legacy `config.json`-only layout -> format_error (no panic, never reinterpreted).
    let legacy = base.join("legacy_ckpt");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::write(legacy.join("config.json"), br#"{"model_type":"qwen4_moe"}"#).unwrap();
    let err = MetalStepDevice::open(&BackendLoadSpec::new(&legacy))
        .err()
        .expect("legacy checkpoint must error");
    assert_eq!(err.code(), "format_error");
    assert!(err.to_string().contains("config.json"), "{err}");

    // 3. Valid native v1 Qwen4 manifest whose shard lacks embed_tokens/lm_head -> format_error
    //    before any Metal initialization (0-GPU).
    let native = erallm_runtime::fixtures::qwen4_checkpoint("metal_open_native");
    let err = MetalStepDevice::open(&BackendLoadSpec::new(&native))
        .err()
        .expect("incomplete checkpoint must error before Metal init");
    assert_eq!(err.code(), "format_error");
    erallm_runtime::fixtures::cleanup(&native);

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_open_validates_probit_opt_in_before_touching_filesystem_0gpu() {
    use erallm_runtime::BackendLoadSpec;
    use std::path::Path;

    // Every case fails with `invalid_input` before the (non-existent) checkpoint or any Metal state is touched.
    let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("does_not_exist_probit");
    for kv in [
        vec![("probit_tau", "1.5")],
        vec![("probit_mode", "cheap")],
        vec![("probit_taper_lo", "1.0")],
        vec![("probit_sigma", "0")],
        vec![("probit_sigma", "nan")],
        vec![("probit_sigma", "1.0"), ("probit_tau", "-1")],
        vec![("probit_sigma", "1.0"), ("probit_mode", "bogus")],
        vec![("probit_sigma", "1.0"), ("probit_taper_lo", "-0.1")],
        vec![
            ("probit_sigma", "1.0"),
            ("probit_tau", "1.5"),
            ("probit_taper_lo", "1.5"),
        ],
        vec![("probit_sigma", "1.0"), ("probit_taper_lo", "nan")],
        vec![("probit_sigma", "1.0"), ("probit_sigmas", "1,2")],
        vec![("probit_sigmas", "1,-2")],
        vec![("probit_sigmas", "0,0")],
    ] {
        let mut spec = BackendLoadSpec::new(&missing);
        for (k, v) in &kv {
            spec.extra.insert((*k).into(), (*v).into());
        }
        let err = MetalStepDevice::open(&spec)
            .err()
            .unwrap_or_else(|| panic!("{kv:?} must be rejected"));
        assert_eq!(err.code(), "invalid_input", "{kv:?}: {err}");
    }
    // A well-formed opt-in (including cheap + taper_lo) passes option parsing and reaches the missing checkpoint.
    let mut spec = BackendLoadSpec::new(&missing);
    spec.extra.insert("probit_sigma".into(), "1.0".into());
    spec.extra.insert("probit_tau".into(), "2.0".into());
    spec.extra.insert("probit_mode".into(), "cheap".into());
    spec.extra.insert("probit_taper_lo".into(), "1.0".into());
    let err = MetalStepDevice::open(&spec).err().expect("missing dir");
    assert_eq!(err.code(), "config_error", "{err}");
}

#[test]
fn metal_configure_tmax_and_max_seq_explicit_validation_0gpu() {
    use std::env::VarError;
    use std::sync::OnceLock;

    use backend::guards::{check_decode_context_fits, check_prefill_context_fits};
    use backend::{configure_tmax_in, preflight_metal_max_seq, round_up_tmax, DEFAULT_METAL_TMAX};
    use erallm_runtime::{BackendLoadSpec, RuntimeError};

    assert!(factory().auto_selectable());

    // Rounding enforces >= 4096 and multiple of 64, and rejects 0 / overflow.
    assert_eq!(round_up_tmax(0).unwrap_err().code(), "invalid_input");
    assert_eq!(round_up_tmax(1).unwrap(), 4096);
    assert_eq!(round_up_tmax(4096).unwrap(), 4096);
    assert_eq!(round_up_tmax(4097).unwrap(), 4160);
    assert_eq!(round_up_tmax(32_768).unwrap(), 32_768);
    assert_eq!(round_up_tmax(32_769).unwrap(), 32_832);
    assert_eq!(round_up_tmax(65_536).unwrap(), 65_536);
    assert_eq!(round_up_tmax(65_537).unwrap(), 65_600);
    assert_eq!(
        round_up_tmax(usize::MAX).unwrap_err().code(),
        "invalid_input"
    );

    // Uninitialized + Q38_TMAX unset + requested <= 32768 preserves default 32768.
    let cell_default = OnceLock::new();
    assert_eq!(
        configure_tmax_in(&cell_default, Err(VarError::NotPresent), 8192).unwrap(),
        DEFAULT_METAL_TMAX
    );
    assert_eq!(cell_default.get().copied(), Some(DEFAULT_METAL_TMAX));
    assert_eq!(
        configure_tmax_in(&cell_default, Err(VarError::NotPresent), 32_769)
            .unwrap_err()
            .code(),
        "invalid_input"
    );

    // Uninitialized + Q38_TMAX unset + requested > 32768 rounds up to multiple of 64.
    let cell_large = OnceLock::new();
    assert_eq!(
        configure_tmax_in(&cell_large, Err(VarError::NotPresent), 40_001).unwrap(),
        40_064
    );
    assert_eq!(cell_large.get().copied(), Some(40_064));
    assert_eq!(
        configure_tmax_in(&cell_large, Err(VarError::NotPresent), 40_064).unwrap(),
        40_064
    );
    assert_eq!(
        configure_tmax_in(&cell_large, Err(VarError::NotPresent), 40_065)
            .unwrap_err()
            .code(),
        "invalid_input"
    );

    // Q38_TMAX set: requested > Q38_TMAX fails fast without latching; requested <= Q38_TMAX succeeds.
    let cell_env = OnceLock::new();
    assert_eq!(
        configure_tmax_in(&cell_env, Ok("16384".into()), 20_000)
            .unwrap_err()
            .code(),
        "invalid_input"
    );
    assert!(cell_env.get().is_none());
    assert_eq!(
        configure_tmax_in(&cell_env, Ok("16384".into()), 8192).unwrap(),
        16_384
    );
    assert_eq!(cell_env.get().copied(), Some(16_384));

    // Malformed Q38_TMAX returns config_error.
    let cell_bad_env = OnceLock::new();
    for bad in ["", "2048", "4100", "abc"] {
        assert_eq!(
            configure_tmax_in(&cell_bad_env, Ok(bad.into()), 4096)
                .unwrap_err()
                .code(),
            "config_error"
        );
    }

    // Preflight validation covers max_seq_explicit flag, <= 0, cached tmax, and Q38_TMAX.
    let mut implicit = BackendLoadSpec::new(".");
    implicit.max_seq = -1;
    assert!(preflight_metal_max_seq(&implicit, Some(32_768), Err(VarError::NotPresent)).is_ok());

    let mut explicit_zero = BackendLoadSpec::new(".");
    explicit_zero.max_seq_explicit = true;
    explicit_zero.max_seq = 0;
    assert_eq!(
        preflight_metal_max_seq(&explicit_zero, None, Err(VarError::NotPresent))
            .unwrap_err()
            .code(),
        "invalid_input"
    );

    let mut explicit_big = BackendLoadSpec::new(".");
    explicit_big.max_seq_explicit = true;
    explicit_big.max_seq = 40_000;
    assert!(preflight_metal_max_seq(&explicit_big, None, Err(VarError::NotPresent)).is_ok());
    assert_eq!(
        preflight_metal_max_seq(&explicit_big, Some(32_768), Err(VarError::NotPresent))
            .unwrap_err()
            .code(),
        "invalid_input"
    );
    assert_eq!(
        preflight_metal_max_seq(&explicit_big, None, Ok("32768".into()))
            .unwrap_err()
            .code(),
        "invalid_input"
    );
    assert!(preflight_metal_max_seq(&explicit_big, None, Ok("65536".into())).is_ok());

    // Prefill & decode overflow guards return ContextLengthExceeded with effective_max_context.
    assert!(check_prefill_context_fits(4096, 4096, 32_832).is_ok());
    let pre_err = check_prefill_context_fits(4097, 4096, 32_832).unwrap_err();
    assert_eq!(pre_err.code(), "context_length_exceeded");
    assert!(matches!(
        pre_err,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 4097,
            max_context: 4096
        }
    ));
    assert!(check_decode_context_fits(4095, 4095, 4096, 32_832).is_ok());
    let dec_err = check_decode_context_fits(4096, 4096, 4096, 32_832).unwrap_err();
    assert_eq!(dec_err.code(), "context_length_exceeded");
    assert!(matches!(
        dec_err,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 4097,
            max_context: 4096
        }
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_open_and_eng_configure_tmax_isolated_child_0gpu() {
    use erallm_runtime::BackendLoadSpec;

    // 1. Explicit non-positive --max-seq fails fast in MetalStepDevice::open before reading disk.
    for bad in [0, -16] {
        let mut spec = BackendLoadSpec::new("does_not_exist");
        spec.max_seq_explicit = true;
        spec.max_seq = bad;
        let err = MetalStepDevice::open(&spec)
            .err()
            .expect("non-positive explicit max_seq must error");
        assert_eq!(err.code(), "invalid_input");
    }

    // 2. Verify live `eng::configure_tmax` on a clean process without polluting sibling tests.
    if std::env::var_os("ERALLM_METAL_TMAX_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "tests::metal_open_and_eng_configure_tmax_isolated_child_0gpu",
                "--nocapture",
            ])
            .env("ERALLM_METAL_TMAX_CHILD", "1")
            .env_remove("Q38_TMAX")
            .output()
            .expect("spawn isolated tmax child");
        assert!(
            out.status.success(),
            "isolated tmax child failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    assert_eq!(eng::cached_tmax(), None);
    assert_eq!(eng::configure_tmax(40_001).unwrap(), 40_064);
    assert_eq!(eng::cached_tmax(), Some(40_064));
    assert_eq!(eng::tmax(), 40_064);
    assert_eq!(eng::configure_tmax(40_064).unwrap(), 40_064);
    assert_eq!(
        eng::configure_tmax(40_065).unwrap_err().code(),
        "invalid_input"
    );
    let mut over_spec = BackendLoadSpec::new("does_not_exist");
    over_spec.max_seq_explicit = true;
    over_spec.max_seq = 40_065;
    assert_eq!(
        MetalStepDevice::open(&over_spec).err().unwrap().code(),
        "invalid_input"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_open_rejects_unnormalized_topk_routing_before_shards() {
    use erallm_runtime::fixtures::{cleanup, qwen4_checkpoint, read_manifest, write_manifest};
    let dir = qwen4_checkpoint("metal_open_norm_topk");
    let mut m = read_manifest(&dir);
    m["architecture"]["topology"]["norm_topk_prob"] = false.into();
    write_manifest(&dir, &m);
    let err = MetalStepDevice::open(&erallm_runtime::BackendLoadSpec::new(&dir))
        .err()
        .expect("norm_topk_prob=false must fail closed");
    cleanup(&dir);
    assert!(err.to_string().contains("norm_topk_prob"), "{err}");
}

#[cfg(target_os = "macos")]
#[test]
fn metal_store_reconciles_manifest_and_keys_shards_by_relative_path() {
    use erallm_runtime::fixtures::{
        cleanup, qwen4_embed_checkpoint, write_safetensors, EMBED_SHARD,
    };
    let dir = qwen4_embed_checkpoint("metal_store_reconcile", 4, 8);
    let store = st::Store::try_open(&dir).expect("declared layout opens");
    assert_eq!(store.shard_name(0), EMBED_SHARD);
    drop(store);

    // An undeclared tensor in a manifest shard fails closed.
    let base = "language_model.model.embed_tokens";
    let (w, sb) = (vec![0u8; 4 * 1024], vec![0u8; 4 * 32 * 2]);
    write_safetensors(
        &dir.join(EMBED_SHARD),
        &[
            (&format!("{base}.weight"), "U32", &[4, 256], &w),
            (&format!("{base}.scales"), "BF16", &[4, 32], &sb),
            (&format!("{base}.biases"), "BF16", &[4, 32], &sb),
            ("stray.weight", "BF16", &[1], &[0, 0]),
        ],
    );
    let err = st::Store::try_open(&dir).err().expect("undeclared tensor");
    assert!(err.contains("not declared"), "{err}");
    cleanup(&dir);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_store_rejects_cross_shard_duplicate_keys() {
    use erallm_runtime::fixtures::{cleanup, scratch_dir, write_safetensors};
    let dir = scratch_dir("metal_store_dup");
    let emb = "language_model.model.embed_tokens";
    let (w, sb) = (vec![0u8; 4 * 1024], vec![0u8; 4 * 32 * 2]);
    let files: Vec<_> = ["a.safetensors", "b.safetensors"]
        .iter()
        .map(|n| dir.join(n))
        .collect();
    for f in &files {
        write_safetensors(
            f,
            &[
                (&format!("{emb}.weight"), "U32", &[4, 256], &w),
                (&format!("{emb}.scales"), "BF16", &[4, 32], &sb),
                (&format!("{emb}.biases"), "BF16", &[4, 32], &sb),
            ],
        );
    }
    // Embedding duplicates are no longer silently resolved to one shard.
    let err = st::Store::try_open_filtered(&dir, files.clone(), &|_, _| true)
        .err()
        .expect("duplicate embed_tokens");
    assert!(err.contains("in several files"), "{err}");
    // Any other duplicated tensor fails the same way.
    let gate = "language_model.model.layers.0.mlp.gate.weight";
    for (f, dt) in files.iter().zip(["U32", "BF16"]) {
        write_safetensors(
            f,
            &[(
                gate,
                dt,
                &[1],
                &[0, 0, 0, 0][..if dt == "U32" { 4 } else { 2 }],
            )],
        );
    }
    let err = st::Store::try_open_filtered(&dir, files, &|_, _| true)
        .err()
        .expect("duplicate router gate");
    assert!(err.contains(gate), "{err}");
    cleanup(&dir);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_store_uses_the_passed_checkpoint_without_reopening() {
    use erallm_runtime::fixtures::{cleanup, qwen4_embed_checkpoint};
    use std::sync::Arc;
    let dir = qwen4_embed_checkpoint("metal_store_explicit", 4, 8);
    let ckpt = Arc::new(erallm_runtime::CheckpointConfig::open(&dir).unwrap());
    std::fs::write(dir.join("ple_table.bin"), b"tampered").unwrap();
    // The load chain passes the validated configuration; nothing is re-validated by path...
    let store = st::Store::try_open_checkpoint(Arc::clone(&ckpt)).expect("explicit config");
    assert!(Arc::ptr_eq(store.ckpt.as_ref().unwrap(), &ckpt));
    // ...and no cache survives: a fresh by-path open sees the tampered table and fails closed.
    assert!(erallm_runtime::CheckpointConfig::open(&dir).is_err());
    assert!(st::Store::try_open(&dir).is_err());
    cleanup(&dir);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn non_macos_metal_factory_returns_unavailable() {
    let f = factory();
    assert!(!f.is_available());
    let spec = erallm_runtime::BackendLoadSpec::new("/models/qwen4-35b");
    let err = f.open(&spec).err().expect("unavailable on non-macOS");
    assert_eq!(err.code(), "backend_unavailable");
    assert!(dump_stq_msl_for_audit("qwen4-35b").is_err());
}
