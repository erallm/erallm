#[cfg(target_os = "macos")]
use std::cell::RefCell;
use std::collections::HashMap;
use std::env::VarError;

use erallm_runtime::RuntimeError;

use super::*;

fn env_map(pairs: &[(&str, &str)]) -> impl Fn(&str) -> std::result::Result<String, VarError> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    move |k: &str| map.get(k).cloned().ok_or(VarError::NotPresent)
}

#[test]
fn p1_6_contradictory_live_and_latched_pf_and_hc2mma_v2_are_consistent() {
    let all_seven = [
        ENV_MOE_HALF,
        ENV_W6_PF_MOE2048,
        ENV_W6D_MOE_SMAT,
        ENV_WAVE6_HC_PF,
        ENV_WAVE6_MPS_PF,
        ENV_W6G_GDN_WY,
        ENV_W6E_QSA_MASKED,
    ];
    let all_off = PrefillTri {
        moe_half: Tri::Off,
        pf_moe2048: Tri::Off,
        moe_smat: Tri::Off,
        hc_pf: Tri::Off,
        mps_pf: Tri::Off,
        gdn_wy: Tri::Off,
        qsa_masked: Tri::Off,
    };
    // Both contradictory PF pairs: (latched=Some(true), live="0") and (latched=Some(false), live="1").
    for (latched, live) in [(Some(true), "0"), (Some(false), "1")] {
        let t =
            preflight_tri_from_env(&env_map(&[("Q38_PREFILL_PF", live)]), latched, true).unwrap();
        assert_eq!(t, all_off, "latched={latched:?} live={live}");
        for flag in all_seven {
            let err = preflight_tri_from_env(
                &env_map(&[("Q38_PREFILL_PF", live), (flag, "1")]),
                latched,
                true,
            )
            .unwrap_err();
            assert!(
                matches!(&err, RuntimeError::Config(m) if m.contains("Q38_PREFILL_PF")),
                "latched={latched:?} live={live} {flag}=1: {err:?}"
            );
        }
    }
    // Q38_HC2MMA=0 and Q38_HC2MMA=2 demote BOTH hc_pf and mps_pf under Auto and reject explicit =1.
    for val in ["0", "2"] {
        let t = preflight_tri_from_env(&env_map(&[("Q38_HC2MMA", val)]), None, true).unwrap();
        assert_eq!((t.hc_pf, t.mps_pf), (Tri::Off, Tri::Off), "HC2MMA={val}");
        for flag in [ENV_WAVE6_HC_PF, ENV_WAVE6_MPS_PF] {
            let err =
                preflight_tri_from_env(&env_map(&[("Q38_HC2MMA", val), (flag, "1")]), None, true)
                    .unwrap_err();
            assert!(
                matches!(&err, RuntimeError::Config(m) if m.contains("Q38_HC2MMA")),
                "HC2MMA={val} {flag}=1: {err:?}"
            );
        }
    }
}

#[test]
fn p1_5_standalone_moe_half_eligibility_under_auto_and_explicit_on() {
    for (k, v) in [
        ("Q38_PREFILL_PF", "0"),
        ("Q38_MEGA", "1"),
        ("Q38_FUSE", "0"),
        ("Q38_GDN", "f16w"),
        ("Q38_BMAX", "abc"),
    ] {
        let t = preflight_tri_from_env(&env_map(&[(k, v)]), None, true).unwrap();
        assert_eq!(t.moe_half, Tri::Off, "Auto MOE_HALF under {k}={v}");
        // Standalone MOE_HALF=1 (with all other Wave 6 toggles explicitly off) still fails closed.
        let err = preflight_tri_from_env(
            &env_map(&[
                (k, v),
                (ENV_MOE_HALF, "1"),
                (ENV_W6_PF_MOE2048, "0"),
                (ENV_W6D_MOE_SMAT, "0"),
                (ENV_WAVE6_HC_PF, "0"),
                (ENV_WAVE6_MPS_PF, "0"),
                (ENV_W6G_GDN_WY, "0"),
                (ENV_W6E_QSA_MASKED, "0"),
            ]),
            None,
            true,
        )
        .unwrap_err();
        assert!(
            matches!(&err, RuntimeError::Config(m) if m.contains(ENV_MOE_HALF) || m.contains(k)),
            "standalone MOE_HALF=1 under {k}={v}: {err:?}"
        );
    }
}

#[test]
fn p1_2_gpu_bind_demotes_auto_and_fails_closed_on_explicit_on() {
    // 1. resolve_w6a_6d_bind: Auto w6a failure cascades Auto moe_smat off.
    let mut tri = PrefillTri::default();
    let (mut pf, mut smat) = (true, true);
    let (a, d) = resolve_w6a_6d_bind::<u32, u32>(
        &mut tri,
        false,
        false,
        &mut pf,
        &mut smat,
        |_, _| Err("w6a compile fail".into()),
        |_, _| Ok(42),
    )
    .unwrap();
    assert_eq!((a, d), (None, None));
    assert!(!pf && !smat);
    assert_eq!((tri.pf_moe2048, tri.moe_smat), (Tri::Off, Tri::Off));

    // Explicit pf_moe2048=On or opt-in dense_smem fails closed on w6a error.
    let mut tri_on = PrefillTri {
        pf_moe2048: Tri::On,
        ..PrefillTri::default()
    };
    let (mut pf, mut smat) = (true, true);
    assert!(matches!(
        resolve_w6a_6d_bind::<u32, u32>(
            &mut tri_on,
            false,
            false,
            &mut pf,
            &mut smat,
            |_, _| Err("w6a tg limit".into()),
            |_, _| Ok(1),
        ),
        Err(RuntimeError::Config(m)) if m.contains("w6a tg limit")
    ));
    let mut tri_auto = PrefillTri::default();
    let (mut pf, mut smat) = (true, true);
    assert!(matches!(
        resolve_w6a_6d_bind::<u32, u32>(
            &mut tri_auto,
            true,
            false,
            &mut pf,
            &mut smat,
            |_, _| Err("dense_smem fail".into()),
            |_, _| Ok(1),
        ),
        Err(RuntimeError::Config(m)) if m.contains("dense_smem fail")
    ));

    // Auto w6d failure clears only moe_smat and keeps w6a intact; On moe_smat fails closed.
    let mut tri_d = PrefillTri::default();
    let (mut pf, mut smat) = (true, true);
    let (a, d) = resolve_w6a_6d_bind::<u32, u32>(
        &mut tri_d,
        false,
        false,
        &mut pf,
        &mut smat,
        |_, _| Ok(7),
        |_, _| Err("w6d compile fail".into()),
    )
    .unwrap();
    assert_eq!((a, d), (Some(7), None));
    assert!(pf && !smat);
    assert_eq!((tri_d.pf_moe2048, tri_d.moe_smat), (Tri::Auto, Tri::Off));

    let mut tri_d_on = PrefillTri {
        moe_smat: Tri::On,
        ..PrefillTri::default()
    };
    let (mut pf, mut smat) = (true, true);
    assert!(matches!(
        resolve_w6a_6d_bind::<u32, u32>(
            &mut tri_d_on,
            false,
            false,
            &mut pf,
            &mut smat,
            |_, _| Ok(7),
            |_, _| Err("w6d fail".into()),
        ),
        Err(RuntimeError::Config(m)) if m.contains("w6d fail")
    ));

    // 2. resolve_single_bind: Auto hc_pf failure cascades Auto mps_pf off, fails closed if mps_pf=On.
    let (mut hc, mut mps) = (Tri::Auto, Tri::Auto);
    assert!(!resolve_single_bind(&mut hc, Some(&mut mps), Err("hc tg".into())).unwrap());
    assert_eq!((hc, mps), (Tri::Off, Tri::Off));

    let (mut hc, mut mps) = (Tri::Auto, Tri::On);
    assert!(matches!(
        resolve_single_bind(&mut hc, Some(&mut mps), Err("hc tg".into())),
        Err(RuntimeError::Config(m)) if m.contains("hc tg")
    ));

    let mut gdn = Tri::Auto;
    assert!(!resolve_single_bind(&mut gdn, None, Err("gdn tg".into())).unwrap());
    assert_eq!(gdn, Tri::Off);
    let mut gdn_on = Tri::On;
    assert!(matches!(
        resolve_single_bind(&mut gdn_on, None, Err("gdn tg".into())),
        Err(RuntimeError::Config(m)) if m.contains("gdn tg")
    ));
}

#[test]
fn p1_2_loaded_gates_demote_auto_and_fail_closed_on_explicit_on() {
    // reconcile_loaded_gates_tri: Auto clears + cascades; On fails closed.
    let mut tri_g = PrefillTri::default();
    let cl = reconcile_loaded_gates_tri(
        &mut tri_g,
        (false, false),
        LoadedGateChecks {
            w6_batch: Err("no batch".into()),
            hc_pf: Err("no hc".into()),
            qsa_masked: Err("no qsa".into()),
            gdn_wy: Err("no gdn".into()),
            moe_half: Ok(()),
        },
    )
    .unwrap();
    assert!(
        cl.clear_pf_moe2048
            && cl.clear_moe_smat
            && cl.clear_hc_pf
            && cl.clear_mps_pf
            && cl.clear_qsa_masked
            && cl.clear_gdn_wy
            && !cl.clear_moe_half
    );
    assert_eq!(
        (
            tri_g.moe_half,
            tri_g.pf_moe2048,
            tri_g.moe_smat,
            tri_g.hc_pf,
            tri_g.mps_pf,
            tri_g.qsa_masked,
            tri_g.gdn_wy
        ),
        (
            Tri::Auto,
            Tri::Off,
            Tri::Off,
            Tri::Off,
            Tri::Off,
            Tri::Off,
            Tri::Off
        )
    );

    // Loaded moe_half gate failure under Auto cascades pf_moe2048 + moe_smat off.
    let mut tri_mh = PrefillTri::default();
    let cl_mh = reconcile_loaded_gates_tri(
        &mut tri_mh,
        (false, false),
        LoadedGateChecks {
            moe_half: Err("no moe_half".into()),
            ..LoadedGateChecks::default()
        },
    )
    .unwrap();
    assert!(cl_mh.clear_moe_half && cl_mh.clear_pf_moe2048 && cl_mh.clear_moe_smat);
    assert_eq!(
        (tri_mh.moe_half, tri_mh.pf_moe2048, tri_mh.moe_smat),
        (Tri::Off, Tri::Off, Tri::Off)
    );

    // Explicit On on any loaded gate returns Err(Config).
    let mut tri_q = PrefillTri {
        qsa_masked: Tri::On,
        ..PrefillTri::default()
    };
    assert!(matches!(
        reconcile_loaded_gates_tri(
            &mut tri_q,
            (false, false),
            LoadedGateChecks {
                qsa_masked: Err("qsa gate fail".into()),
                ..LoadedGateChecks::default()
            },
        ),
        Err(RuntimeError::Config(m)) if m.contains("qsa gate fail")
    ));
}

#[test]
fn r2_p1_1_wave6a_moe_scratch_check_accepts_w6_and_w6d_when_w2_moe_is_omitted() {
    // Scr::with_wave2_w6 omits w2.moe when pf_moe2048 is active; active w6.moe + w6d.moe_smat must pass.
    let active_w6 = MoeLoadedScratch {
        moe_half: true,
        pf_moe2048: true,
        moe_smat: true,
        stq_on: true,
        has_w2_moe: false,
        has_w6_moe: true,
        has_w6d_moe_smat: true,
    };
    assert!(check_moe_loaded_scratch(active_w6, None).is_ok());
    for mode in [Tri::Auto, Tri::On] {
        let mut tri = PrefillTri {
            moe_half: mode,
            pf_moe2048: mode,
            moe_smat: mode,
            ..PrefillTri::default()
        };
        let cl = reconcile_loaded_gates_tri(
            &mut tri,
            (false, false),
            LoadedGateChecks {
                moe_half: check_moe_loaded_scratch(active_w6, None),
                ..LoadedGateChecks::default()
            },
        )
        .unwrap();
        assert_eq!(cl, ClearedRuntimeFlags::default(), "mode={mode:?}");
        assert_eq!(
            (tri.moe_half, tri.pf_moe2048, tri.moe_smat),
            (mode, mode, mode)
        );
    }
    // Missing w6.moe when pf_moe2048 is active fails (Auto demotes, On rejects).
    let no_w6 = MoeLoadedScratch {
        has_w6_moe: false,
        ..active_w6
    };
    assert!(check_moe_loaded_scratch(no_w6, None)
        .unwrap_err()
        .contains(ENV_W6_PF_MOE2048));
    // Missing w6d.moe_smat when moe_smat is active fails.
    let no_w6d = MoeLoadedScratch {
        has_w6d_moe_smat: false,
        ..active_w6
    };
    assert!(check_moe_loaded_scratch(no_w6d, None)
        .unwrap_err()
        .contains(ENV_W6D_MOE_SMAT));
    // Standalone moe_half (!pf_moe2048) requires w2.moe.
    let standalone_ok = MoeLoadedScratch {
        pf_moe2048: false,
        moe_smat: false,
        has_w2_moe: true,
        has_w6_moe: false,
        has_w6d_moe_smat: false,
        ..active_w6
    };
    assert!(check_moe_loaded_scratch(standalone_ok, None).is_ok());
    let standalone_missing = MoeLoadedScratch {
        has_w2_moe: false,
        ..standalone_ok
    };
    assert!(check_moe_loaded_scratch(standalone_missing, None)
        .unwrap_err()
        .contains(ENV_MOE_HALF));
}

#[cfg(target_os = "macos")]
#[test]
fn r2_p1_2_qsa_topk_latched_from_snapshot_ignores_later_env_change() {
    let cell = std::sync::OnceLock::new();
    let validated = crate::qsa::cached_or_parse_topk_in(&cell, Err(VarError::NotPresent)).unwrap();
    assert_eq!(validated, 512);
    assert_eq!(crate::qsa::init_topk_in(&cell, validated), 512);
    // Any subsequent read against a mutated env value still observes the snapshot-latched 512.
    assert_eq!(
        crate::qsa::cached_or_parse_topk_in(&cell, Ok("16".into())).unwrap(),
        512
    );
    assert_eq!(crate::qsa::init_topk_in(&cell, 16), 512);
    // Wiring: init_topk(topk) runs after mark_entering_load and before load_model_with_prefill_tri.
    let step = include_str!("step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    let mark = lu.find("locked.profile.mark_entering_load(").unwrap();
    let pin = lu.find("crate::qsa::init_topk(topk);").unwrap();
    let load = lu.find("load_model_with_prefill_tri(").unwrap();
    assert!(mark < pin && pin < load);
}

#[cfg(target_os = "macos")]
mod macos_r2_tests {
    use super::*;
    use crate::model_cfg::ModelCfg;
    use erallm_runtime::DEFAULT_PREFILL_M;

    const FULL_STORE: StorePrefillFacts = StorePrefillFacts {
        is_stq: true,
        has_gdn: true,
        has_qsa: true,
        all_layers_stq_batch: true,
        all_hc_a8: true,
    };

    #[test]
    fn p1_1_stateful_getter_reads_each_env_key_once_and_pins_downstream() {
        let calls: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
        // On 1st read every key is absent (default Auto); on any 2nd read it flips to a conflicting value.
        let getter = |k: &str| -> std::result::Result<String, VarError> {
            let mut m = calls.borrow_mut();
            let c = m.entry(k.to_string()).or_insert(0);
            *c += 1;
            if *c == 1 {
                Err(VarError::NotPresent)
            } else {
                Ok("0".to_string())
            }
        };
        let snap = preflight_snapshot_from(&getter, DEFAULT_PREFILL_M, None, true).unwrap();
        // Every captured key was read at most once.
        for (k, &count) in calls.borrow().iter() {
            assert_eq!(count, 1, "env key {k} read {count} times during preflight");
        }
        // Snapshot-backed lookup returns the pinned 1st-read values (absent), never calling getter again.
        let lookup = snap.raw_lookup();
        assert!(matches!(
            lookup("Q38_PREFILL_PF"),
            Err(VarError::NotPresent)
        ));
        assert!(matches!(lookup(ENV_WAVE6_HC_PF), Err(VarError::NotPresent)));
        let res = resolve_prefill_open(
            &snap,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &ModelCfg::qwen4_35b(),
        )
        .unwrap();
        assert_eq!(res.chunk_m, METAL_AUTO_PREFILL_M);
        assert!(res.tri.is_auto_stack_active());
    }

    #[test]
    fn p1_4_bmax_malformed_multislot_and_oversized_resolution_and_scratch_sizing() {
        let c35 = ModelCfg::qwen4_35b();
        // 1. Malformed Q38_BMAX="abc": Auto demotes all 7 and pins bmax_raw = Some(0) (never None).
        let snap_bad = preflight_snapshot_from(
            &env_map(&[("Q38_BMAX", "abc")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let res_bad = resolve_prefill_open(
            &snap_bad,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res_bad.chunk_m, DEFAULT_PREFILL_M);
        assert_eq!(res_bad.w6.bmax_raw, Some(0));
        assert!(!res_bad.w2.moe_half && !res_bad.w6.pf_moe2048 && !res_bad.w6.w6d.moe_smat);
        assert_eq!(
            (
                res_bad.tri.hc_pf,
                res_bad.tri.mps_pf,
                res_bad.tri.gdn_wy,
                res_bad.tri.qsa_masked
            ),
            (Tri::Off, Tri::Off, Tri::Off, Tri::Off)
        );
        // Explicit On with Q38_BMAX="abc" fails closed.
        for flag in [ENV_W6_PF_MOE2048, ENV_W6G_GDN_WY, ENV_WAVE6_HC_PF] {
            assert!(
                matches!(
                    preflight_snapshot_from(
                        &env_map(&[("Q38_BMAX", "abc"), (flag, "1")]),
                        DEFAULT_PREFILL_M,
                        None,
                        true,
                    ),
                    Err(RuntimeError::Config(_))
                ),
                "Q38_BMAX=abc + {flag}=1"
            );
        }

        // 2. Multi-slot Q38_BMAX="2": stays at 256 (does NOT auto-promote to 1024), pins Some(2).
        let snap_2 = preflight_snapshot_from(
            &env_map(&[("Q38_BMAX", "2")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let res_2 = resolve_prefill_open(
            &snap_2,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res_2.chunk_m, DEFAULT_PREFILL_M);
        assert_eq!(res_2.w6.bmax_raw, Some(2));
        assert!(res_2.tri.is_auto_stack_active());

        // 3. Oversized Q38_BMAX=usize::MAX: Auto demotes all active kernels and pins safe Some(0);
        //    explicit On (including GDN_WY=1) fails closed with RuntimeError::Config.
        let huge = usize::MAX.to_string();
        let snap_huge = preflight_snapshot_from(
            &env_map(&[("Q38_BMAX", &huge)]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let res_huge = resolve_prefill_open(
            &snap_huge,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res_huge.chunk_m, DEFAULT_PREFILL_M);
        assert_eq!(res_huge.w6.bmax_raw, Some(0));
        assert!(!res_huge.w6.pf_moe2048 && !res_huge.w6.w6d.moe_smat);
        assert_eq!(
            (
                res_huge.tri.hc_pf,
                res_huge.tri.mps_pf,
                res_huge.tri.gdn_wy,
                res_huge.tri.qsa_masked
            ),
            (Tri::Off, Tri::Off, Tri::Off, Tri::Off)
        );
        for flag in [
            ENV_W6_PF_MOE2048,
            ENV_W6G_GDN_WY,
            ENV_WAVE6_HC_PF,
            ENV_W6E_QSA_MASKED,
        ] {
            let res = preflight_snapshot_from(
                &env_map(&[("Q38_BMAX", &huge), (flag, "1")]),
                DEFAULT_PREFILL_M,
                None,
                true,
            )
            .and_then(|s| {
                resolve_prefill_open(
                    &s,
                    (DEFAULT_PREFILL_M, false),
                    (32_768, 32_832, 512),
                    true,
                    &c35,
                )
            });
            assert!(
                matches!(res, Err(RuntimeError::Config(_))),
                "Q38_BMAX=MAX + {flag}=1: {res:?}"
            );
        }
    }

    #[test]
    fn p1_5_standalone_moe_half_non_stq_and_alloc_m_one() {
        let c35 = ModelCfg::qwen4_35b();
        // Standalone MOE_HALF=1 on non-STQ store fails closed.
        let mut s = preflight_snapshot_from(
            &env_map(&[
                (ENV_MOE_HALF, "1"),
                (ENV_W6_PF_MOE2048, "0"),
                (ENV_W6D_MOE_SMAT, "0"),
                (ENV_WAVE6_HC_PF, "0"),
                (ENV_WAVE6_MPS_PF, "0"),
                (ENV_W6G_GDN_WY, "0"),
                (ENV_W6E_QSA_MASKED, "0"),
            ]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        assert!(matches!(
            apply_store_gate(
                &mut s,
                StorePrefillFacts {
                    is_stq: false,
                    ..FULL_STORE
                },
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_MOE_HALF)
        ));
        // Standalone MOE_HALF=1 at chunk_m=1 fails closed.
        let s1 = preflight_snapshot_from(
            &env_map(&[
                (ENV_PREFILL_M, "1"),
                (ENV_MOE_HALF, "1"),
                (ENV_W6_PF_MOE2048, "0"),
                (ENV_W6D_MOE_SMAT, "0"),
                (ENV_WAVE6_HC_PF, "0"),
                (ENV_WAVE6_MPS_PF, "0"),
                (ENV_W6G_GDN_WY, "0"),
                (ENV_W6E_QSA_MASKED, "0"),
            ]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        assert!(matches!(
            resolve_prefill_open(
                &s1,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_MOE_HALF)
        ));
    }

    #[test]
    fn p2_7_mps_device_ineligible_blocks_1024_promotion_and_fails_on_explicit_mps() {
        let c35 = ModelCfg::qwen4_35b();
        let snap = preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        let res = resolve_prefill_open(
            &snap,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            false,
            &c35,
        )
        .unwrap();
        assert_eq!(res.chunk_m, DEFAULT_PREFILL_M);
        assert_eq!((res.tri.hc_pf, res.tri.mps_pf), (Tri::Auto, Tri::Off));

        let snap_on = preflight_snapshot_from(
            &env_map(&[(ENV_WAVE6_MPS_PF, "1")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        assert!(matches!(
            resolve_prefill_open(
                &snap_on,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                false,
                &c35,
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_WAVE6_MPS_PF)
        ));
    }

    #[test]
    fn p2_8_explicit_prefill_m_256_preserves_256_while_default_promotes_to_1024() {
        let c35 = ModelCfg::qwen4_35b();
        let snap = preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        let res_default = resolve_prefill_open(
            &snap,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res_default.chunk_m, METAL_AUTO_PREFILL_M);

        let res_explicit = resolve_prefill_open(
            &snap,
            (DEFAULT_PREFILL_M, true),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res_explicit.chunk_m, DEFAULT_PREFILL_M);
        assert!(res_explicit.tri.is_auto_stack_active());
    }
}
