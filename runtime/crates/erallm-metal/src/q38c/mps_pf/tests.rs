//! 0-GPU unit tests for ADR-0003 Metal Wave 6I-1 (`ERALLM_METAL_WAVE6_MPS_PF=1`):
//! strict raw env parsing, pre-lock conflict checks, open-time chunk/shape gates,
//! checked scratch math, MPS FFI arg validation, offline MSL structure + `xcrun metal -Werror`,
//! and wiring / `pfprof` category invariants.

use std::collections::HashMap;
use std::env::VarError;

use erallm_runtime::RuntimeError;

use super::ffi::{
    check_a8_h16_pf_args, mps_classes_available, validate_gemm_nt_f16_f16_args,
    validate_gemm_nt_f16_f32_args, MPS_ROW_BYTES_ALIGN,
};
use super::{
    k6_use_smat, open_check_at, parse_toggle, preflight_env, validate_shape, w6i_batch_gate,
    wave6i_mps_pf_library_src, MpsPfPlan, ENV_WAVE6_MPS_PF, K_HC_DOWN_SMAT, K_HC_MIX_INJ,
    K_HC_SILU, K_HC_UNPACK, K_HC_UP_MIX, K_K6_POST, K_K6_PRE, K_K6_SMAT, K_K6_UNPACK,
    MPS_PF_KERNELS, MPS_PF_MAX_ALLOC_M, MPS_PF_MIN_M,
};
use crate::backend::spec_runtime::{preflight_wave6b_env, Tri, ENV_WAVE6_HC_PF};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::wave6d_cfg::{Wave6dCfg, ENV_W6D_K6_SMAT};
use crate::wave2::{Wave2Cfg, Wave6aCfg, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM, WAVE2_OFF, WAVE6A_OFF};

fn lookup(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, VarError> {
    let m: HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| m.get(k).cloned().ok_or(VarError::NotPresent)
}

#[test]
fn wave6i_strict_raw_env_parse_rejects_whitespace_and_non_utf8() {
    assert!(!parse_toggle(Err(VarError::NotPresent)).unwrap());
    assert!(!parse_toggle(Ok(String::new())).unwrap());
    assert!(!parse_toggle(Ok("0".into())).unwrap());
    assert!(parse_toggle(Ok("1".into())).unwrap());

    for bad in [
        " 1", "1 ", " 1 ", "0 ", " 0", "true", "false", "01", "2", "yes", "on",
    ] {
        let err = parse_toggle(Ok(bad.into())).unwrap_err();
        assert!(err.contains(ENV_WAVE6_MPS_PF), "{bad:?}: {err}");
        let res = preflight_wave6b_env(&lookup(&[(ENV_WAVE6_HC_PF, "1"), (ENV_WAVE6_MPS_PF, bad)]));
        assert!(
            matches!(res, Err(RuntimeError::Config(_))),
            "{bad:?}: {res:?}"
        );
    }

    use std::os::unix::ffi::OsStringExt;
    let nu = preflight_wave6b_env(&|k: &str| {
        if k == ENV_WAVE6_MPS_PF {
            Err(VarError::NotUnicode(std::ffi::OsString::from_vec(vec![
                0xfe,
            ])))
        } else {
            Err(VarError::NotPresent)
        }
    });
    assert!(matches!(nu, Err(RuntimeError::Config(_))));
}

#[test]
fn wave6i_preflight_enforces_hc_pf_and_rejects_conflicts() {
    // Off -> always succeeds even with conflicting K6 flags or Q38_PREFILL_PF=0.
    assert!(!preflight_env(
        lookup(&[(ENV_W6D_K6_SMAT, "1"), ("Q38_PREFILL_PF", "0")]),
        false,
        Some(false)
    )
    .unwrap());

    // Valid on: HC_PF=1 + MPS_PF=1 (and HC_PF unset=Auto + MPS_PF=1) + default M2 PF.
    let cfg =
        preflight_wave6b_env(&lookup(&[(ENV_WAVE6_HC_PF, "1"), (ENV_WAVE6_MPS_PF, "1")])).unwrap();
    assert_eq!((cfg.hc_pf, cfg.mps_pf), (Tri::On, Tri::On));
    let auto_hc = preflight_wave6b_env(&lookup(&[(ENV_WAVE6_MPS_PF, "1")])).unwrap();
    assert_eq!((auto_hc.hc_pf, auto_hc.mps_pf), (Tri::Auto, Tri::On));

    // Explicit HC_PF=0 + MPS_PF=1 must fail closed with Config.
    let err = preflight_wave6b_env(&lookup(&[(ENV_WAVE6_HC_PF, "0"), (ENV_WAVE6_MPS_PF, "1")]))
        .unwrap_err();
    match err {
        RuntimeError::Config(msg) => {
            assert!(
                msg.contains(ENV_WAVE6_MPS_PF) && msg.contains(ENV_WAVE6_HC_PF),
                "{msg}"
            );
        }
        other => panic!("expected Config, got {other:?}"),
    }

    // Mutually exclusive K6 toggles and incompatible M2/HC2 env settings must fail.
    for (kv, expect) in [
        (vec![(ENV_W6D_K6_SMAT, "1")], ENV_W6D_K6_SMAT),
        (vec![(ENV_UNPACK_K6, "1")], ENV_UNPACK_K6),
        (vec![(ENV_W6_DENSE_SMEM, "1")], ENV_W6_DENSE_SMEM),
        (vec![("Q38_PREFILL_PF", "0")], "Q38_PREFILL_PF=0"),
        (vec![("Q38_FUSE", "0")], "Q38_FUSE=0"),
        (vec![("Q38_MEGA", "1")], "Q38_MEGA"),
        (vec![("Q38_GDN", "f16w")], "Q38_GDN"),
        (vec![("Q38_HC2", "0")], "Q38_HC2"),
        (vec![("Q38_HC2MMA", "0")], "Q38_HC2MMA"),
        (vec![("Q38_HC2MMA", "2")], "Q38_HC2MMA"),
        (vec![("Q38_BMAX", "abc")], "Q38_BMAX"),
    ] {
        let mut all = vec![(ENV_WAVE6_MPS_PF, "1")];
        all.extend(kv);
        let e = preflight_env(lookup(&all), true, None).unwrap_err();
        assert!(e.contains(ENV_WAVE6_MPS_PF) && e.contains(expect), "{e}");
    }

    // Already-latched Q38_PREFILL_PF=0 is rejected cleanly.
    let latched_err =
        preflight_env(lookup(&[(ENV_WAVE6_MPS_PF, "1")]), true, Some(false)).unwrap_err();
    assert!(latched_err.contains("latched") && latched_err.contains("Q38_PREFILL_PF=0"));
}

#[test]
fn wave6i_open_gate_rejects_short_chunks_conflicts_and_bad_shapes() {
    let c35 = ModelCfg::qwen4_35b();
    let c125 = ModelCfg::qwen38_125b();

    // Valid 35B & 125B opens at M >= 64 (including tail-merged chunk reaching 64).
    assert!(open_check_at(
        true,
        true,
        &c35,
        (64, 0),
        &WAVE2_OFF,
        &WAVE6A_OFF,
        lookup(&[]),
        None,
        None
    )
    .is_ok());
    assert!(open_check_at(
        true,
        true,
        &c35,
        (40, 24),
        &WAVE2_OFF,
        &WAVE6A_OFF,
        lookup(&[]),
        None,
        None
    )
    .is_ok());
    assert!(open_check_at(
        true,
        true,
        &c125,
        (2048, 0),
        &WAVE2_OFF,
        &WAVE6A_OFF,
        lookup(&[]),
        None,
        Some(0)
    )
    .is_ok());

    // Short chunks that can never reach MPS_PF_MIN_M (64) fail fast instead of silently bypassing MPS.
    for (chunk, tail) in [(1, 0), (32, 0), (32, 31), (32, 32), (63, 0)] {
        let e = open_check_at(
            true,
            true,
            &c35,
            (chunk, tail),
            &WAVE2_OFF,
            &WAVE6A_OFF,
            lookup(&[]),
            None,
            None,
        )
        .unwrap_err();
        assert!(
            e.contains(&format!(">= {MPS_PF_MIN_M}")),
            "({chunk},{tail}): {e}"
        );
    }

    // Exclusive K6 configs rejected at open_check_at too.
    let w6_smat = Wave6aCfg {
        w6d: Wave6dCfg {
            k6_smat: true,
            moe_smat: false,
        },
        ..WAVE6A_OFF
    };
    let w2_unpack = Wave2Cfg {
        unpack_k6: true,
        ..WAVE2_OFF
    };
    let w6_smem = Wave6aCfg {
        dense_smem: true,
        ..WAVE6A_OFF
    };
    assert!(open_check_at(
        true,
        true,
        &c35,
        (256, 0),
        &WAVE2_OFF,
        &w6_smat,
        lookup(&[]),
        None,
        None
    )
    .is_err());
    assert!(open_check_at(
        true,
        true,
        &c35,
        (256, 0),
        &w2_unpack,
        &WAVE6A_OFF,
        lookup(&[]),
        None,
        None
    )
    .is_err());
    assert!(open_check_at(
        true,
        true,
        &c35,
        (256, 0),
        &WAVE2_OFF,
        &w6_smem,
        lookup(&[]),
        None,
        None
    )
    .is_err());
    assert!(open_check_at(
        true,
        false,
        &c35,
        (256, 0),
        &WAVE2_OFF,
        &WAVE6A_OFF,
        lookup(&[]),
        None,
        None
    )
    .is_err());

    // Bad model shapes fail validate_shape and open_check_at.
    let mut bad = c35.clone();
    bad.hc = 3;
    assert!(validate_shape(&bad).is_err());
    bad = c35.clone();
    bad.d = 2176; // not multiple of 256
    assert!(validate_shape(&bad).is_err());
    bad = c35.clone();
    bad.hc_lr = 96; // not multiple of 64
    assert!(validate_shape(&bad).is_err());
    bad = c35.clone();
    bad.sh_inter = 192; // not multiple of 128
    assert!(validate_shape(&bad).is_err());

    // Batch gate.
    assert!(w6i_batch_gate(false, Some("Q38_FUSE=0")).is_ok());
    assert!(w6i_batch_gate(true, None).is_ok());
    assert!(w6i_batch_gate(true, Some("Q38_FUSE=0"))
        .unwrap_err()
        .contains(ENV_WAVE6_MPS_PF));
}

#[test]
fn wave6i_checked_scratch_plan_and_ffi_arg_validation() {
    let c35 = ModelCfg::qwen4_35b();
    let p35 = MpsPfPlan::new(&c35, 4096).unwrap();
    // 35B widest dense K6: attn.q = 2048 x 8192 (ref MPS = 32 MiB w_f16 + 128 MiB inner_f32),
    // but production all-SMAT allocates only xsc_f32 = HC2 per-(token, group) m_sc[M, 256 / 64] (64 KiB at M=4096).
    assert_eq!(p35.stq_dense_k_max, 4096);
    assert_eq!(p35.stq_dense_n_max, 8192);
    assert_eq!(p35.w_f16_bytes, 0);
    assert_eq!(p35.inner_f32_bytes, 0);
    assert_eq!(p35.ref_w_f16_bytes, 2048 * 8192 * 2);
    assert_eq!(p35.ref_inner_f32_bytes, 4096 * 8192 * 4);
    assert_eq!(p35.xp_f16_bytes, 4096 * 4096 * 2);
    assert_eq!(p35.xsc_f32_bytes, 4096 * (256 / 64) * 4);
    assert_eq!(p35.total_new_bytes(), 64 * 1024);

    let c125 = ModelCfg::qwen38_125b();
    let p125 = MpsPfPlan::new(&c125, 4096).unwrap();
    // 125B widest dense K6: attn.q = 2560 x 12288 = 31,457,280 elems; production scratch = xsc_f32 (m_sc[M, 5]).
    assert_eq!(p125.stq_dense_k_max, 6144);
    assert_eq!(p125.stq_dense_n_max, 12288);
    assert_eq!(p125.w_f16_bytes, 0);
    assert_eq!(p125.inner_f32_bytes, 0);
    assert_eq!(p125.ref_w_f16_bytes, 2560 * 12288 * 2);
    assert_eq!(p125.ref_inner_f32_bytes, 4096 * 12288 * 4);
    assert_eq!(
        (p125.xsc_f32_bytes, p125.total_new_bytes()),
        (4096 * 5 * 4, 80 * 1024)
    );

    // Out-of-range alloc_m and overflowing synthetic model dims rejected without panic.
    assert!(MpsPfPlan::new(&c35, 0).is_err());
    assert!(MpsPfPlan::new(&c35, MPS_PF_MAX_ALLOC_M + 1).is_err());
    let mut ov = c35;
    ov.qsa_qh = usize::MAX;
    assert!(MpsPfPlan::new(&ov, 256).is_err());

    // FFI validation: aligned ok, misaligned/zero/short rejected.
    let (a_rb, b_rb, c_rb) = validate_gemm_nt_f16_f32_args(
        (64, 128, 256),
        (0, 64 * 256 * 2),
        (0, 128 * 256 * 2),
        (0, 64 * 128 * 4),
    )
    .unwrap();
    assert_eq!((a_rb, b_rb, c_rb), (512, 512, 512));
    assert_eq!(a_rb % MPS_ROW_BYTES_ALIGN, 0);
    assert!(
        validate_gemm_nt_f16_f32_args((0, 128, 256), (0, 1 << 20), (0, 1 << 20), (0, 1 << 20))
            .is_err()
    );
    assert!(validate_gemm_nt_f16_f32_args(
        (64, 128, 252),
        (0, 1 << 20),
        (0, 1 << 20),
        (0, 1 << 20)
    )
    .is_err());
    assert!(validate_gemm_nt_f16_f32_args(
        (64, 128, 256),
        (8, 1 << 20),
        (0, 1 << 20),
        (0, 1 << 20)
    )
    .is_err());
    assert!(validate_gemm_nt_f16_f32_args(
        (64, 128, 256),
        (0, 64 * 256 * 2 - 2),
        (0, 1 << 20),
        (0, 1 << 20)
    )
    .is_err());
    assert!(validate_gemm_nt_f16_f32_args(
        (64, 128, 256),
        (0, 1 << 20),
        (0, 1 << 20),
        (0, 64 * 128 * 4 - 4)
    )
    .is_err());

    // FP16 result validation (HC2 down/up output).
    assert_eq!(
        validate_gemm_nt_f16_f16_args(
            (64, 256, 8192),
            (0, 64 * 8192 * 2),
            (0, 256 * 8192 * 2),
            (0, 64 * 256 * 2),
        )
        .unwrap(),
        (16384, 16384, 512)
    );
    assert!(validate_gemm_nt_f16_f16_args(
        (64, 256, 8192),
        (0, 64 * 8192 * 2),
        (0, 256 * 8192 * 2),
        (0, 64 * 256 * 2 - 2),
    )
    .is_err());

    // Wave 6K-1 all-SMAT K6 routing predicate: all 128-aligned shapes route to fused TGSM SMAT.
    for (k, n) in [
        (2048, 512),
        (2048, 640),
        (512, 2048),
        (2560, 512),
        (2560, 640),
        (2048, 8192),
        (2048, 4096),
        (4096, 2048),
        (2048, 2048),
        (2560, 6144),
        (2560, 12288),
    ] {
        assert!(k6_use_smat(k, n), "expected SMAT for ({k}, {n})");
    }

    // 0-GPU Objective-C runtime class probe on macOS.
    assert!(
        mps_classes_available(),
        "MetalPerformanceShaders classes must be linked on macOS"
    );
}

#[test]
fn wave6i_msl_structure_offline_compile_and_wiring_invariants() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6i_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    let probe = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output()
        .ok()
        .is_some_and(|o| o.status.success());

    for (tag, cfg) in [
        ("35b", ModelCfg::qwen4_35b()),
        ("125b", ModelCfg::qwen38_125b()),
    ] {
        let src = wave6i_mps_pf_library_src(&cfg);
        assert!(src.contains("0x7FFFu"), "{tag}: missing trellis-w15 mask");
        assert!(
            src.contains("ulong(t) * ulong(y_stride)"),
            "{tag}: missing ulong y offset"
        );
        assert!(
            src.contains("ulong(t) * ulong(N)"),
            "{tag}: missing ulong inner offset"
        );
        for (k, _) in MPS_PF_KERNELS {
            assert_eq!(
                src.matches(&format!("kernel void {k}(")).count(),
                1,
                "{tag}: {k}"
            );
        }
        if probe {
            let path = dir.join(format!("wave6i_mps_pf_{tag}.metal"));
            std::fs::write(&path, &src).unwrap();
            let out = std::process::Command::new("xcrun")
                .args([
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal3.2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fno-fast-math",
                ])
                .arg("-c")
                .arg(&path)
                .arg("-o")
                .arg(path.with_extension("air"))
                .output()
                .unwrap();
            assert!(
                out.status.success() && out.stderr.is_empty(),
                "wave6i_mps_pf_{tag}.metal compile failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // pfprof category mapping for all kernels + `[gap_est]` MPS interval markers.
    for k in [
        K_K6_PRE,
        K_K6_UNPACK,
        K_K6_POST,
        K_K6_SMAT,
        "k_stq_k6_mps_w6i",
        "k_stq_k6_mps_w6i[gap_est]",
    ] {
        assert_eq!(
            crate::run::pfprof_category(&format!("G:{k}")),
            "1_STQ_K6_Dense"
        );
    }
    for k in [
        K_HC_UNPACK,
        K_HC_SILU,
        K_HC_MIX_INJ,
        K_HC_DOWN_SMAT,
        K_HC_UP_MIX,
        "k_hc_mps_down_w6i",
        "k_hc_mps_down_w6i[gap_est]",
        "k_hc_mps_up_w6i",
        "k_hc_mps_up_w6i[gap_est]",
    ] {
        assert_eq!(
            crate::run::pfprof_category(&format!("G:{k}")),
            "6_HC2_MTP_Embed_Other"
        );
    }

    // Wiring anchors across backend & q38c.
    let pa = include_str!("../../backend/prefill_auto.rs");
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(
        pa.contains("crate::mps_pf::preflight_env(")
            && pao.contains("crate::mps_pf::open_check_at(")
    );
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    let at = |s: &str| lu.find(s).unwrap_or_else(|| panic!("missing {s}"));
    assert!(
        at("METAL_OPEN_LOCK") < at("resolve_prefill_open(")
            && at("resolve_prefill_open(") < at("locked.profile.mark_entering_load(")
            && at("let pf_pin = crate::prefill::PrefillMGuard::pin(chunk_m);")
                < at("verify_loaded_model_and_ple(")
            && at("verify_loaded_model_and_ple(")
                < at("crate::mps_pf::bind(w6b.mps_pf, &mut model, mtp.as_ref(), has_gdn_pf)")
            && at("crate::mps_pf::bind(w6b.mps_pf, &mut model, mtp.as_ref(), has_gdn_pf)")
                < at("locked.profile.promote_ready(verified_profile);")
            && at("locked.profile.promote_ready(verified_profile);") < at("pf_pin.disarm()")
    );
    let ex = include_str!("../../backend/spec_exec.rs");
    assert!(ex.contains("crate::mps_pf::w6i_batch_gate(model.s.mps_pf_on, unmet)"));
    assert!(ex.contains("crate::eng::Enc::new_cb(cb, &model.k)"));
    let audit = include_str!("../../backend/audit.rs");
    assert!(audit.contains("\"wave6i_mps_pf.metal\","));
    let scr = include_str!("../eng/scratch.rs");
    assert!(
        scr.contains("pub mps_pf_on: bool,")
            && scr.contains("pub mps_pf: Option<crate::mps_pf::MpsPfScr>,")
            && scr.contains("v.extend(m.bufs());")
    );
    let ops = include_str!("../eng/enc_ops.rs");
    assert!(
        ops.contains("crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), \"K6 prefill\")")
            && ops.contains("self.w6i_k6_mps_pf(s, mps, a, m, x, xs, y, ys, mt)")
            && ops.contains("crate::mps_pf::k6_use_smat(m.k, m.n)")
    );
    let hc_enc = include_str!("../eng/enc_hc.rs");
    assert!(
        hc_enc.contains("mps.pipe(K_HC_DOWN_SMAT)") && hc_enc.contains("mps.pipe(K_HC_UP_MIX)")
    );
    let hc = include_str!("../eng/enc_wave6c.rs");
    assert!(
        hc.contains("crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), \"HC2 prefill\")")
            && hc.contains("self.hc_w6i_mps_pf(s, mps, a, w, mt);")
    );
}

#[test]
fn w6i_require_scr_fail_fast_and_prefill_m_guard_rollback() {
    assert!(super::require_scr(false, None, "test").is_none());
    let panicked = std::panic::catch_unwind(|| {
        let _ = super::require_scr(true, None, "K6 prefill");
    });
    assert!(
        panicked.is_err(),
        "mps_pf_on=true with missing MpsPfScr must panic (zero silent fallback)"
    );

    // PrefillMGuard rolls back the override slot on drop, and persists when disarmed.
    let slot = std::sync::atomic::AtomicUsize::new(256);
    {
        let _g = crate::prefill::PrefillMGuard::pin_in(&slot, 4096);
        assert_eq!(slot.load(std::sync::atomic::Ordering::Relaxed), 4096);
    }
    assert_eq!(
        slot.load(std::sync::atomic::Ordering::Relaxed),
        256,
        "PrefillMGuard must restore prior override on drop"
    );
    let g2 = crate::prefill::PrefillMGuard::pin_in(&slot, 2048);
    assert_eq!(slot.load(std::sync::atomic::Ordering::Relaxed), 2048);
    g2.disarm();
    assert_eq!(
        slot.load(std::sync::atomic::Ordering::Relaxed),
        2048,
        "disarmed PrefillMGuard must retain pinned override"
    );
}

#[test]
fn w6i_a8_h16_pf_validator_rejects_bad_k_strides_and_extents() {
    let mk = |n: usize, k: usize, gs: usize| crate::eng::M {
        q: 0,
        sb: (n * k) as u64,
        n,
        k,
        bits: 8,
        gs,
        sg: 0,
        fr: false,
    };
    let ok = mk(64, 256, 128);
    let a_len = (64 * 256 + 64 * 2 * 4) as u64;
    let x_len = (64 * 256 * 4) as u64;
    let y_len = (64 * 128 * 4) as u64;
    assert!(check_a8_h16_pf_args(&ok, (a_len, x_len, y_len), (0, 0), (256, 128, 64), 64).is_ok());

    // K=192 with gs=128 MUST be rejected (not divisible by 128), while gs=64 is valid.
    let bad_k = mk(64, 192, 128);
    assert!(check_a8_h16_pf_args(
        &bad_k,
        (1 << 20, 1 << 20, 1 << 20),
        (0, 0),
        (192, 64, 0),
        64
    )
    .is_err());
    let ok_g64 = mk(64, 192, 64);
    assert!(check_a8_h16_pf_args(
        &ok_g64,
        (1 << 20, 1 << 20, 1 << 20),
        (0, 0),
        (192, 64, 0),
        64
    )
    .is_ok());

    // Short x_stride, misaligned x_off, short y_stride, and short buffer extents MUST be rejected.
    assert!(check_a8_h16_pf_args(&ok, (a_len, x_len, y_len), (0, 0), (128, 128, 64), 64).is_err());
    assert!(check_a8_h16_pf_args(&ok, (a_len, x_len, y_len), (4, 0), (256, 128, 64), 64).is_err());
    assert!(check_a8_h16_pf_args(&ok, (a_len, x_len, y_len), (0, 0), (256, 100, 64), 64).is_err());
    assert!(
        check_a8_h16_pf_args(&ok, (a_len - 4, x_len, y_len), (0, 0), (256, 128, 64), 64).is_err()
    );
    assert!(
        check_a8_h16_pf_args(&ok, (a_len, x_len - 4, y_len), (0, 0), (256, 128, 64), 64).is_err()
    );
    assert!(
        check_a8_h16_pf_args(&ok, (a_len, x_len, y_len - 4), (0, 0), (256, 128, 64), 64).is_err()
    );
}

#[test]
fn w6k1_checked_k6_smat_abi_rejects_u32_overflow_and_bad_dims() {
    let ok = super::MpsPfScr::checked_k6_smat_abi(2048, 2048, 64, 2048, 2048, 0).unwrap();
    assert_eq!(ok, ([2048, 64, 2048], [128, 128, 2048, 0]));
    // Odd IT (K % 32 != 0), unaligned N, and any dimension / stride / offset > u32::MAX fail fast.
    assert!(super::MpsPfScr::checked_k6_smat_abi(2032, 2048, 64, 2032, 2048, 0).is_err());
    assert!(super::MpsPfScr::checked_k6_smat_abi(2048, 192, 64, 2048, 192, 0).is_err());
    let big = (u32::MAX as usize) + 1;
    assert!(super::MpsPfScr::checked_k6_smat_abi(2048, 2048, 64, 2048, big, 0).is_err());
    assert!(super::MpsPfScr::checked_k6_smat_abi(2048, 2048, 64, big, 2048, 0).is_err());
    assert!(super::MpsPfScr::checked_k6_smat_abi(2048, 2048, 64, 2048, 2048, big).is_err());
    assert!(super::MpsPfScr::checked_k6_smat_abi(2048, 2048, big, 2048, 2048, 0).is_err());
}
