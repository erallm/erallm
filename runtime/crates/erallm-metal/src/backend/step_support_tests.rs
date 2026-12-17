//! R1-M1: a malformed `Q38_QSA_TOPK` is a config error raised before `METAL_OPEN_LOCK` / `LOCKED_PROCESS_PROFILE`,
//! never a panic under either lock (injected lookups; the process env is not mutated).

use super::*;
use crate::backend::spec_exec::MxDcState;
use crate::qsa::wave3::{Wave3QsaCfg, ENV_QSA_DECODE_SPLIT, WAVE3_OFF};
use std::env::VarError;

fn env_of(
    pairs: &'static [(&'static str, &'static str)],
) -> impl Fn(&str) -> std::result::Result<String, VarError> {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
            .ok_or(VarError::NotPresent)
    }
}

#[test]
fn malformed_qsa_topk_errs_before_either_lock_and_a_valid_open_follows() {
    let bad_off: &[(&str, &str)] = &[(crate::qsa::ENV_QSA_TOPK, "bad")];
    let bad_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "bad"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    for (case, pairs) in [("wave3 off", bad_off), ("wave3 on", bad_on)] {
        let r = std::panic::catch_unwind(|| preflight_qsa_env(env_of(pairs)));
        match r {
            Ok(Err(RuntimeError::Config(m))) => assert!(m.contains("Q38_QSA_TOPK"), "{case}: {m}"),
            other => panic!("{case}: expected Config error without a panic, got {other:?}"),
        }
        assert!(!METAL_OPEN_LOCK.is_poisoned(), "{case}: open lock poisoned");
        assert!(
            !LOCKED_PROCESS_PROFILE.is_poisoned(),
            "{case}: profile lock poisoned"
        );
    }
    for v in [
        "",
        "-1",
        "1.5",
        " 16",
        "4611686018427387904",
        "1073741824",
        "18446744073709551615",
    ] {
        let e = crate::qsa::parse_topk(Ok(v.to_string())).unwrap_err();
        assert!(e.contains("Q38_QSA_TOPK"), "{v:?}: {e}");
    }
    // R2-M1: oversized Q38_QSA_TOPK (4 * topk overflow) fails preflight before either lock is taken.
    let ovf_off: &[(&str, &str)] = &[(crate::qsa::ENV_QSA_TOPK, "4611686018427387904")];
    let r_ovf = std::panic::catch_unwind(|| preflight_qsa_env(env_of(ovf_off)));
    assert!(matches!(r_ovf, Ok(Err(RuntimeError::Config(_)))));
    assert!(!METAL_OPEN_LOCK.is_poisoned());
    assert!(!LOCKED_PROCESS_PROFILE.is_poisoned());
    // R3-M1 + R4-m1: `cached_or_parse_topk_in` validates without initializing an isolated `OnceLock` (order-independent).
    let fresh = std::sync::OnceLock::new();
    assert_eq!(
        crate::qsa::cached_or_parse_topk_in(&fresh, Ok("16".into())).unwrap(),
        16
    );
    assert!(fresh.get().is_none());
    assert_eq!(
        crate::qsa::cached_or_parse_topk_in(&fresh, Err(VarError::NotPresent)).unwrap(),
        512
    );
    assert!(fresh.get().is_none());
    // A corrected env then opens (both toggle states), and both locks are still acquirable.
    assert_eq!(preflight_qsa_env(env_of(&[])).unwrap(), WAVE3_OFF);
    let ok_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "16"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    assert_eq!(
        preflight_qsa_env(env_of(ok_on)).unwrap(),
        Wave3QsaCfg {
            decode_split: true,
            pf_union: false,
            w6h: false
        }
    );
    drop(METAL_OPEN_LOCK.lock().expect("open lock"));
    drop(LOCKED_PROCESS_PROFILE.lock().expect("profile lock"));
}

#[test]
fn qsa_g_and_kprof_qsag_preflight_and_dedup() {
    // R5-M1: `DECODE_SPLIT=1` with `Q38_QSA_G=0` (or `Q38_KPROF_QSAG=0`) fails preflight before locks or `TOPK` init.
    let g0_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "16"),
        ("Q38_QSA_G", "0"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    let kprof0_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "16"),
        ("Q38_KPROF_QSAG", "0,0"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    for (case, pairs) in [("Q38_QSA_G=0", g0_on), ("Q38_KPROF_QSAG=0", kprof0_on)] {
        match preflight_qsa_env(env_of(pairs)) {
            Err(RuntimeError::Config(m)) => assert!(m.contains("k_qsa_kvput"), "{case}: {m}"),
            other => panic!("{case}: expected Config error, got {other:?}"),
        }
    }
    assert!(crate::qsa::try_qsa_kvput_available(
        &env_of(&[("Q38_QSA_G", "0")]),
        usize::MAX,
        Some((16, 2))
    )
    .is_ok_and(|v| !v));
    assert!(crate::qsa::try_qsa_kvput_available(
        &env_of(&[("Q38_QSA_G", "2")]),
        usize::MAX,
        Some((16, 2))
    )
    .is_ok_and(|v| v));
    assert!(crate::qsa::try_qsa_kvput_available(
        &env_of(&[("Q38_KPROF_QSAG", "0,2")]),
        0,
        Some((16, 2))
    )
    .is_ok_and(|v| v));
    // R6-M1: `Q38_QSA_G=3` and `Q38_KPROF_QSAG=2,3` are in `GS` yet do not divide 35B GQA=8 (16/2);
    // `open_cfg` rejects them before `mark_entering_load` without mutating `QG` or `TOPK`, while 125B (24/2=12) accepts `3`.
    let g3_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "16"),
        ("Q38_QSA_G", "3"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    let kprof3_on: &[(&str, &str)] = &[
        (crate::qsa::ENV_QSA_TOPK, "16"),
        ("Q38_KPROF_QSAG", "2,3"),
        (ENV_QSA_DECODE_SPLIT, "1"),
    ];
    let qg_before = crate::qsa::cached_qsa_g();
    for (case, pairs) in [
        ("35b Q38_QSA_G=3", g3_on),
        ("35b Q38_KPROF_QSAG=2,3", kprof3_on),
    ] {
        let err = crate::qsa::wave3::open_cfg(env_of(pairs), 16, Some((16, 2)))
            .expect_err("must reject GQA-indivisible group tile on 35B");
        assert!(err.contains("GQA"), "{case}: {err}");
    }
    assert_eq!(crate::qsa::cached_qsa_g(), qg_before);
    assert!(crate::qsa::wave3::open_cfg(env_of(g3_on), 16, Some((24, 2))).is_ok());
    assert!(crate::qsa::wave3::open_cfg(env_of(kprof3_on), 16, Some((24, 2))).is_ok());
    // R7-M1: duplicate `Q38_KPROF_QSAG` entries deduplicate for MSL codegen & pipeline binding while staying valid.
    let dup = crate::qsa::dedup_qsa_g_list_for("2,2,0,4,2", 16, 2);
    assert_eq!(dup, vec![2, 4]);
    let msl_dup = crate::qsa::attn_kernel_qsa_g_for_list(&dup);
    assert_eq!(
        msl_dup.matches("kernel void k_attn_step_qsa_g2(").count(),
        1
    );
    assert_eq!(
        msl_dup.matches("kernel void k_attn_step_qsa_g4(").count(),
        1
    );
}

#[test]
fn wave4_toggles_err_in_preflight_before_either_lock_and_parse_fresh_per_open() {
    use crate::wave4::{ENV_K6_M6, ENV_MTP_ADAPT, ENV_MTP_MAX_DRAFTS, WAVE4_OFF};
    let bad: &[&'static [(&'static str, &'static str)]] = &[
        &[(ENV_MTP_MAX_DRAFTS, "0")],
        &[(ENV_MTP_MAX_DRAFTS, "6")],
        &[(ENV_MTP_MAX_DRAFTS, "two")],
        &[(ENV_MTP_MAX_DRAFTS, "-2")],
        &[(ENV_MTP_MAX_DRAFTS, "2.5")],
        &[(ENV_K6_M6, "2")],
        &[(ENV_MTP_ADAPT, "2")],
        &[(ENV_MTP_ADAPT, "true")],
        &[(ENV_K6_M6, "1"), (ENV_MTP_MAX_DRAFTS, "9")],
    ];
    for pairs in bad {
        let r = std::panic::catch_unwind(|| preflight_wave4_env(env_of(pairs)));
        match r {
            Ok(Err(RuntimeError::Config(m))) => assert!(m.contains("ERALLM_METAL_"), "{m}"),
            other => panic!("{pairs:?}: expected Config error without a panic, got {other:?}"),
        }
        assert!(!METAL_OPEN_LOCK.is_poisoned() && !LOCKED_PROCESS_PROFILE.is_poisoned());
    }
    // Non-UTF-8 values are config errors, never "unset".
    use std::os::unix::ffi::OsStringExt;
    let nu = preflight_wave4_env(|k| {
        if k == ENV_MTP_MAX_DRAFTS {
            Err(VarError::NotUnicode(std::ffi::OsString::from_vec(vec![
                0xfe,
            ])))
        } else {
            Err(VarError::NotPresent)
        }
    });
    assert!(matches!(nu, Err(RuntimeError::Config(_))));
    // Fresh per open: consecutive opens see their own values (no process-wide cache).
    assert_eq!(preflight_wave4_env(env_of(&[])).unwrap(), WAVE4_OFF);
    let on = preflight_wave4_env(env_of(&[
        (ENV_MTP_MAX_DRAFTS, "5"),
        (ENV_K6_M6, "1"),
        (ENV_MTP_ADAPT, "1"),
    ]))
    .unwrap();
    assert!(on.k6_m6 && on.mtp_max_drafts == 5 && on.mtp_adapt);
    assert_eq!(preflight_wave4_env(env_of(&[])).unwrap(), WAVE4_OFF);
    // The open path runs the preflight before `load_model_under_lock` takes `METAL_OPEN_LOCK`
    // and passes the validated `Wave4Cfg` in without re-reading the environment after `tmax()` (R1-m1).
    let src = include_str!("step_support.rs");
    let body = &src[src.find("fn load_metal_bundle_locked(").unwrap()..];
    let pre = body
        .find("let w4 = preflight_wave4_env(|k| std::env::var(k))?;")
        .unwrap();
    assert!(pre < body.find("load_model_under_lock(").unwrap());
    let locked_fn = &src[src.find("fn load_model_under_lock(").unwrap()
        ..src.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    assert!(!locked_fn.contains("wave4::open_cfg"));
}

#[test]
fn wave4_mxdc_observe_verify_round_isolates_mtp_from_pld_and_truncation() {
    let w4 = crate::wave4::Wave4Cfg {
        k6_m6: false,
        mtp_max_drafts: 5,
        mtp_adapt: true,
    };
    let mut st = MxDcState::after_prefill(&[1, 2, 3], true, w4);
    assert_eq!(st.adapt.active_max(), 2);
    st.last_mtp_drafts = 2;
    // MTP 2 + PLD 3 -> w = 6, both MTP drafts accepted (accepted = 3) while PLD rejected:
    // MTP acceptance is 2/2 = 100%, so after 6 rounds depth promotes 2 -> 3 (never blamed for PLD reject).
    for _ in 0..6 {
        st.observe_verify_round(6, 3, 2);
    }
    assert_eq!(st.adapt.active_max(), 3);
    // V2AllWidths truncates 5 cached drafts down to w = 2 (verifies only d1); first obs after 2->3 switch is
    // skipped (stale cache), then 6 rounds at d1 accepted -> 1/1 = 100% promotes 3 -> 4.
    st.last_mtp_drafts = 5;
    for _ in 0..7 {
        st.observe_verify_round(2, 2, 5);
    }
    assert_eq!(st.adapt.active_max(), 4);
    // Pure PLD round (last_mtp_drafts = 0) with full reject must NOT demote MTP depth.
    st.clear_cached_drafts();
    for _ in 0..6 {
        st.observe_verify_round(4, 1, 0);
    }
    assert_eq!(st.adapt.active_max(), 4);
}

#[test]
fn wave6k2_pld_copy_round_detection_gates_n1_draft_cap() {
    use super::super::spec_verify::take_pld_copy_round;
    let w4 = crate::wave4::Wave4Cfg {
        k6_m6: false,
        mtp_max_drafts: 3,
        mtp_adapt: false,
    };
    let mut st = MxDcState::after_prefill(&[1, 2, 3], true, w4);
    let note = |s: &mut MxDcState, mtp_d: usize, pld_d: usize| {
        s.next_verify_pure_pld = s.pld_sota && mtp_d == 0 && pld_d > 0;
    };
    // Default OFF (pld_sota=false): never triggers draft cap even on pure-PLD steps.
    note(&mut st, 0, 5);
    assert!(!take_pld_copy_round(&mut st));

    st.pld_sota = true;
    // Pure PLD at ANY width (including w=3 -> mtp=0, pld=2): triggers n=1 cap and consumes flag once.
    note(&mut st, 0, 2);
    assert!(take_pld_copy_round(&mut st));
    assert!(!take_pld_copy_round(&mut st));
    note(&mut st, 0, 5);
    assert!(take_pld_copy_round(&mut st));

    // Mixed MTP+PLD step (e.g. w=4 with 2 MTP + 1 PLD tail) or pure MTP: NEVER mis-capped.
    note(&mut st, 2, 1);
    assert!(!take_pld_copy_round(&mut st));
    note(&mut st, 3, 0);
    assert!(!take_pld_copy_round(&mut st));
}

#[test]
fn metal_load_and_gpu_guards_preserve_termination_signal_handlers() {
    extern "C" fn custom_handler(_sig: libc::c_int) {}

    // `MetalStepDevice` load path must never install process-wide signal handlers or panic hooks.
    let src = include_str!("step_support.rs");
    assert!(!src.contains("install_gpu_guards"));

    // Even if legacy `install_gpu_guards()` is invoked directly, SIGTERM/SIGINT/SIGHUP handlers
    // installed by callers (e.g. `erallm serve`'s `signal_hook` graceful shutdown) must survive.
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: installs a no-op handler, calls `install_gpu_guards()`, verifies the handler
        // address is unchanged, and restores the prior disposition before returning.
        unsafe {
            let mut prev: libc::sigaction = std::mem::zeroed();
            let mut custom: libc::sigaction = std::mem::zeroed();
            custom.sa_sigaction = custom_handler as *const () as usize;
            libc::sigemptyset(&mut custom.sa_mask);
            assert_eq!(libc::sigaction(sig, &custom, &mut prev), 0);

            crate::eng::install_gpu_guards();

            let mut after: libc::sigaction = std::mem::zeroed();
            assert_eq!(libc::sigaction(sig, std::ptr::null(), &mut after), 0);
            assert_eq!(libc::sigaction(sig, &prev, std::ptr::null_mut()), 0);
            assert_eq!(
                after.sa_sigaction, custom.sa_sigaction,
                "install_gpu_guards clobbered signal {sig}"
            );
        }
    }
}

#[test]
fn unsupported_nested_rotary_geometry_rejected_before_process_state_mutation() {
    use erallm_runtime::fixtures::{
        cleanup, qwen4_embed_checkpoint, read_manifest, write_manifest,
    };
    use std::sync::atomic::Ordering;

    let _emb_guard = crate::st::EmbBitsTestGuard::set(8);

    // 1. Rejected rot=128 checkpoint with 4-bit embed_tokens.{weight,scales}: rejected before
    //    store open or any process-global mutation via the full `load_metal_bundle_locked` entry.
    let dir = qwen4_embed_checkpoint("metal_rotary_reject_128", 4, 248_320);
    let mut m = read_manifest(&dir);
    m["architecture"]["topology"]["head_dim"] = serde_json::json!(256);
    m["architecture"]["topology"]["partial_rotary_factor"] = serde_json::json!(0.25);
    m["architecture"]["topology"]["rope_parameters"] = serde_json::json!({
        "rope_type": "default",
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.5
    });
    write_manifest(&dir, &m);

    let spec = BackendLoadSpec::new(&dir);
    let rope_before = crate::eng::rope_cfg();
    let profile_before = LOCKED_PROCESS_PROFILE.lock().unwrap().profile.clone();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load_metal_bundle_locked(&spec)
    }));
    cleanup(&dir);

    match res {
        Ok(Err(RuntimeError::Format(msg))) => {
            assert!(
                msg.contains("qsa_rot=128") && msg.contains("rot_dim=64"),
                "unexpected error: {msg}"
            );
        }
        Ok(Err(other)) => panic!("expected Format error for rot=128, got {other:?}"),
        Ok(Ok(_)) => panic!("expected Format error for rot=128, got Ok"),
        Err(payload) => panic!(
            "load_metal_bundle_locked panicked: {}",
            panic_payload_to_string(payload)
        ),
    }
    assert_eq!(crate::st::EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(crate::st::emb_bits(), 8);
    assert!(!METAL_OPEN_LOCK.is_poisoned());
    assert!(!LOCKED_PROCESS_PROFILE.is_poisoned());
    assert_eq!(crate::eng::rope_cfg(), rope_before);
    assert_eq!(
        LOCKED_PROCESS_PROFILE.lock().unwrap().profile,
        profile_before
    );

    // 2. Valid-rotary checkpoint that DOES open `Store::try_open_checkpoint` (4-bit embed_tokens)
    //    and fails later in preflight still must not mutate global `EMB_BITS`.
    let dir_valid_rot = qwen4_embed_checkpoint("metal_preflight_emb_bits_isolated", 4, 248_320);
    let spec_valid_rot = BackendLoadSpec::new(&dir_valid_rot);
    let res2 = load_metal_bundle_locked(&spec_valid_rot);
    cleanup(&dir_valid_rot);
    assert!(
        res2.is_err(),
        "minimal embed-only checkpoint must fail preflight"
    );
    assert_eq!(crate::st::EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(crate::st::emb_bits(), 8);
}

#[test]
fn p0_1_p1_1_p1_7_preflight_order_nonpublishing_openers_and_macos_gate() {
    let step_src = include_str!("step_support.rs");
    let body = &step_src[step_src.find("fn load_metal_bundle_locked(").unwrap()..];
    let q8_pos = body
        .find("let emb_q8_override = parse_emb_q8_env(std::env::var(\"Q38_EMB_Q8\"))?;")
        .unwrap();
    let val_pos = body.find("validate_store_tensors(").unwrap();
    let lock_pos = body.find("load_model_under_lock(").unwrap();
    assert!(q8_pos < val_pos && val_pos < lock_pos);
    assert!(!step_src.contains("store.emb_bits.unwrap_or"));
    assert!(step_src.contains("emb_bits: preflight.effective_emb_bits,"));

    let pre_src = include_str!("store_preflight.rs");
    assert!(pre_src.contains("Store::try_open_staged("));
    assert!(pre_src.contains("Store::try_open_filtered_staged("));
    assert!(!pre_src.contains("Store::try_open("));
    assert!(!pre_src.contains("Store::try_open_filtered("));

    let loader_src = include_str!("../q38c/eng/loader.rs");
    assert!(loader_src.contains("Store::open_staged("));
    assert!(!loader_src.contains("Store::open("));

    let f3_src = include_str!("../q38c/moe_frt/f3_cfg.rs");
    assert!(f3_src.contains("Store::open_filtered_staged("));
    assert!(!f3_src.contains("Store::open_filtered("));

    let mod_src = include_str!("mod.rs");
    assert!(mod_src.contains("#[cfg(target_os = \"macos\")]\nmod store_preflight;"));
}
