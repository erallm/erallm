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
fn tri_flag_parsing_defaults_to_auto_and_rejects_malformed() {
    let all_seven = [
        ENV_MOE_HALF,
        ENV_W6_PF_MOE2048,
        ENV_W6D_MOE_SMAT,
        ENV_WAVE6_HC_PF,
        ENV_WAVE6_MPS_PF,
        ENV_W6G_GDN_WY,
        ENV_W6E_QSA_MASKED,
    ];
    let tri = preflight_tri_from_env(&env_map(&[]), None, true).unwrap();
    assert_eq!(
        tri,
        PrefillTri {
            moe_half: Tri::Auto,
            pf_moe2048: Tri::Auto,
            moe_smat: Tri::Auto,
            hc_pf: Tri::Auto,
            mps_pf: Tri::Auto,
            gdn_wy: Tri::Auto,
            qsa_masked: Tri::Auto,
        }
    );
    let empty_pairs: Vec<(&str, &str)> = all_seven.iter().map(|&k| (k, "")).collect();
    assert_eq!(
        preflight_tri_from_env(&env_map(&empty_pairs), None, true).unwrap(),
        tri
    );
    let off_pairs: Vec<(&str, &str)> = all_seven.iter().map(|&k| (k, "0")).collect();
    assert_eq!(
        preflight_tri_from_env(&env_map(&off_pairs), None, true).unwrap(),
        PrefillTri {
            moe_half: Tri::Off,
            pf_moe2048: Tri::Off,
            moe_smat: Tri::Off,
            hc_pf: Tri::Off,
            mps_pf: Tri::Off,
            gdn_wy: Tri::Off,
            qsa_masked: Tri::Off,
        }
    );
    let on_pairs: Vec<(&str, &str)> = all_seven.iter().map(|&k| (k, "1")).collect();
    assert_eq!(
        preflight_tri_from_env(&env_map(&on_pairs), None, true).unwrap(),
        PrefillTri {
            moe_half: Tri::On,
            pf_moe2048: Tri::On,
            moe_smat: Tri::On,
            hc_pf: Tri::On,
            mps_pf: Tri::On,
            gdn_wy: Tri::On,
            qsa_masked: Tri::On,
        }
    );
    for &flag in &all_seven {
        for bad in [" 1", "1 ", "0 ", "true", "false", "2", "yes", "on"] {
            let err = preflight_tri_from_env(&env_map(&[(flag, bad)]), None, true).unwrap_err();
            assert!(
                matches!(&err, RuntimeError::Config(m) if m.contains(flag)),
                "{flag}={bad:?}: {err:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let err = preflight_tri_from_env(
                &|k: &str| {
                    if k == flag {
                        Err(VarError::NotUnicode(std::ffi::OsString::from_vec(vec![
                            0xfe,
                        ])))
                    } else {
                        Err(VarError::NotPresent)
                    }
                },
                None,
                true,
            )
            .unwrap_err();
            assert!(
                matches!(&err, RuntimeError::Config(m) if m.contains(flag)),
                "non-UTF-8 {flag}: {err:?}"
            );
        }
    }
}

#[test]
fn topological_cascade_demotes_auto_and_fails_closed_on_explicit_on() {
    // MOE_HALF=0 cascades PF_MOE2048 + MOE_SMAT off under Auto; HC/MPS/GDN/QSA stay Auto.
    let t = preflight_tri_from_env(&env_map(&[(ENV_MOE_HALF, "0")]), None, true).unwrap();
    assert_eq!(
        (t.moe_half, t.pf_moe2048, t.moe_smat),
        (Tri::Off, Tri::Off, Tri::Off)
    );
    assert_eq!(
        (t.hc_pf, t.mps_pf, t.gdn_wy, t.qsa_masked),
        (Tri::Auto, Tri::Auto, Tri::Auto, Tri::Auto)
    );
    // MOE_HALF=0 + PF_MOE2048=1 fails closed.
    assert!(matches!(
        preflight_tri_from_env(&env_map(&[(ENV_MOE_HALF, "0"), (ENV_W6_PF_MOE2048, "1")]), None, true),
        Err(RuntimeError::Config(m)) if m.contains(ENV_W6_PF_MOE2048) && m.contains(ENV_MOE_HALF)
    ));
    // PF_MOE2048=0 cascades MOE_SMAT off while leaving MOE_HALF Auto.
    let t = preflight_tri_from_env(&env_map(&[(ENV_W6_PF_MOE2048, "0")]), None, true).unwrap();
    assert_eq!(
        (t.moe_half, t.pf_moe2048, t.moe_smat),
        (Tri::Auto, Tri::Off, Tri::Off)
    );
    assert!(matches!(
        preflight_tri_from_env(&env_map(&[(ENV_W6_PF_MOE2048, "0"), (ENV_W6D_MOE_SMAT, "1")]), None, true),
        Err(RuntimeError::Config(m)) if m.contains(ENV_W6D_MOE_SMAT)
    ));
    // HC_PF=0 cascades MPS_PF off while leaving MoE/GDN/QSA Auto.
    let t = preflight_tri_from_env(&env_map(&[(ENV_WAVE6_HC_PF, "0")]), None, true).unwrap();
    assert_eq!((t.hc_pf, t.mps_pf), (Tri::Off, Tri::Off));
    assert_eq!(
        (t.moe_half, t.pf_moe2048, t.moe_smat, t.gdn_wy, t.qsa_masked),
        (Tri::Auto, Tri::Auto, Tri::Auto, Tri::Auto, Tri::Auto)
    );
    assert!(matches!(
        preflight_tri_from_env(&env_map(&[(ENV_WAVE6_HC_PF, "0"), (ENV_WAVE6_MPS_PF, "1")]), None, true),
        Err(RuntimeError::Config(m)) if m.contains(ENV_WAVE6_MPS_PF) && m.contains(ENV_WAVE6_HC_PF)
    ));
    // Exclusive K6 opt-ins or missing MPS classes demote Auto MPS_PF only, fail closed on =1.
    for opt in [
        "ERALLM_METAL_WAVE6_K6_SMAT",
        "ERALLM_METAL_PREFILL_UNPACK_K6",
        "ERALLM_METAL_WAVE6_DENSE_SMEM",
    ] {
        let t = preflight_tri_from_env(&env_map(&[(opt, "1")]), None, true).unwrap();
        assert_eq!((t.hc_pf, t.mps_pf), (Tri::Auto, Tri::Off), "{opt}");
        #[cfg(target_os = "macos")]
        assert!(
            matches!(
                preflight_tri_from_env(&env_map(&[(opt, "1"), (ENV_WAVE6_MPS_PF, "1")]), None, true),
                Err(RuntimeError::Config(m)) if m.contains(ENV_WAVE6_MPS_PF)
            ),
            "{opt} + MPS_PF=1"
        );
    }
    let no_mps = preflight_tri_from_env(&env_map(&[]), None, false).unwrap();
    assert_eq!((no_mps.hc_pf, no_mps.mps_pf), (Tri::Auto, Tri::Off));
    assert!(matches!(
        preflight_tri_from_env(&env_map(&[(ENV_WAVE6_MPS_PF, "1")]), None, false),
        Err(RuntimeError::Config(m)) if m.contains(ENV_WAVE6_MPS_PF)
    ));
}

#[test]
fn incompatible_env_overrides_demote_auto_and_fail_closed_on_explicit_on() {
    let all_off = PrefillTri {
        moe_half: Tri::Off,
        pf_moe2048: Tri::Off,
        moe_smat: Tri::Off,
        hc_pf: Tri::Off,
        mps_pf: Tri::Off,
        gdn_wy: Tri::Off,
        qsa_masked: Tri::Off,
    };
    for (k, v) in [
        ("Q38_PREFILL_PF", "0"),
        ("Q38_FUSE", "0"),
        ("Q38_MEGA", "1"),
        ("Q38_GDN", "f16w"),
        ("Q38_RTR_BF16", "0"),
    ] {
        let t = preflight_tri_from_env(&env_map(&[(k, v)]), None, true).unwrap();
        assert_eq!(t, all_off, "{k}={v}");
    }
    // Latched Q38_PREFILL_PF=0 demotes all Auto toggles cleanly.
    assert_eq!(
        preflight_tri_from_env(&env_map(&[]), Some(false), true).unwrap(),
        all_off
    );
    // Q38_HC2=0 / Q38_HC2MMA=0|2 demotes HC_PF + MPS_PF only.
    for (k, v) in [("Q38_HC2", "0"), ("Q38_HC2MMA", "0"), ("Q38_HC2MMA", "2")] {
        let t = preflight_tri_from_env(&env_map(&[(k, v)]), None, true).unwrap();
        assert_eq!((t.hc_pf, t.mps_pf), (Tri::Off, Tri::Off), "{k}={v}");
        assert_eq!(t.pf_moe2048, Tri::Auto, "{k}={v}");
    }
    // ERALLM_METAL_QSA_PF_UNION=1 demotes QSA_MASKED only.
    let t_u = preflight_tri_from_env(&env_map(&[("ERALLM_METAL_QSA_PF_UNION", "1")]), None, true)
        .unwrap();
    assert_eq!((t_u.qsa_masked, t_u.gdn_wy), (Tri::Off, Tri::Auto));
    // Malformed Q38_BMAX demotes Auto Wave 6 toggles.
    let t_bm = preflight_tri_from_env(&env_map(&[("Q38_BMAX", "bad")]), None, true).unwrap();
    assert_eq!(
        (
            t_bm.pf_moe2048,
            t_bm.moe_smat,
            t_bm.hc_pf,
            t_bm.mps_pf,
            t_bm.gdn_wy,
            t_bm.qsa_masked
        ),
        (Tri::Off, Tri::Off, Tri::Off, Tri::Off, Tri::Off, Tri::Off)
    );
    #[cfg(target_os = "macos")]
    {
        // Explicit =1 fails closed with the env conflict reason (not a misleading ancestor error).
        let e = preflight_tri_from_env(
            &env_map(&[("Q38_PREFILL_PF", "0"), (ENV_W6_PF_MOE2048, "1")]),
            None,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("Q38_PREFILL_PF=0"), "{e}");
        for flag in [
            ENV_W6_PF_MOE2048,
            ENV_W6D_MOE_SMAT,
            ENV_WAVE6_HC_PF,
            ENV_WAVE6_MPS_PF,
            ENV_W6G_GDN_WY,
            ENV_W6E_QSA_MASKED,
        ] {
            assert!(
                matches!(
                    preflight_tri_from_env(&env_map(&[("Q38_FUSE", "0"), (flag, "1")]), None, true),
                    Err(RuntimeError::Config(_))
                ),
                "{flag}=1 + Q38_FUSE=0"
            );
            assert!(
                matches!(
                    preflight_tri_from_env(&env_map(&[(flag, "1")]), Some(false), true),
                    Err(RuntimeError::Config(_))
                ),
                "{flag}=1 + latched Q38_PREFILL_PF=0"
            );
        }
    }
}

#[test]
fn recipe_b_demotes_auto_and_preserves_explicit_on() {
    let mut t = PrefillTri::default();
    t.apply_recipe_b(true, false);
    assert_eq!(t.hc_pf, Tri::Off);
    assert_eq!(t.mps_pf, Tri::Off);
    assert_eq!(t.pf_moe2048, Tri::Off);
    assert_eq!(t.moe_smat, Tri::Off);
    assert_eq!(t.moe_half, Tri::Off);
    assert_eq!(t.gdn_wy, Tri::Off);
    assert_eq!(t.qsa_masked, Tri::Off);

    let mut explicit = PrefillTri {
        hc_pf: Tri::On,
        mps_pf: Tri::On,
        ..PrefillTri::default()
    };
    explicit.apply_recipe_b(false, true);
    assert_eq!((explicit.hc_pf, explicit.mps_pf), (Tri::On, Tri::On));
    assert_eq!(explicit.pf_moe2048, Tri::Off);
}

#[test]
fn resolve_mps_bind_respects_tri_semantics() {
    assert_eq!(
        resolve_mps_bind::<u32>(Tri::Off, Err("boom".into())).unwrap(),
        None
    );
    assert_eq!(resolve_mps_bind::<u32>(Tri::Auto, Ok(7)).unwrap(), Some(7));
    assert_eq!(
        resolve_mps_bind::<u32>(Tri::Auto, Err("no mps".into())).unwrap(),
        None
    );
    assert_eq!(resolve_mps_bind::<u32>(Tri::On, Ok(9)).unwrap(), Some(9));
    assert!(matches!(
        resolve_mps_bind::<u32>(Tri::On, Err("no mps".into())),
        Err(RuntimeError::Config(m)) if m == "no mps"
    ));
}

#[cfg(target_os = "macos")]
mod macos_tests {
    use std::cell::RefCell;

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
    fn store_gate_demotes_auto_and_fails_closed_on_explicit_non_stq() {
        let mut snap =
            preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        assert!(!snap.unpack_k6 && !snap.dense_smem && !snap.k6_smat && snap.tail_merge_max == 0);
        apply_store_gate(
            &mut snap,
            StorePrefillFacts {
                is_stq: false,
                ..FULL_STORE
            },
        )
        .unwrap();
        assert_eq!(
            (
                snap.tri.moe_half,
                snap.tri.pf_moe2048,
                snap.tri.moe_smat,
                snap.tri.hc_pf,
                snap.tri.mps_pf,
                snap.tri.gdn_wy,
                snap.tri.qsa_masked,
            ),
            (
                Tri::Off,
                Tri::Off,
                Tri::Off,
                Tri::Off,
                Tri::Off,
                Tri::Off,
                Tri::Off,
            )
        );
        // Explicit =1 on non-STQ fails closed.
        for flag in [
            ENV_W6_PF_MOE2048,
            ENV_W6D_MOE_SMAT,
            ENV_WAVE6_HC_PF,
            ENV_WAVE6_MPS_PF,
        ] {
            let mut s =
                preflight_snapshot_from(&env_map(&[(flag, "1")]), DEFAULT_PREFILL_M, None, true)
                    .unwrap();
            assert!(
                matches!(
                    apply_store_gate(
                        &mut s,
                        StorePrefillFacts {
                            is_stq: false,
                            ..FULL_STORE
                        }
                    ),
                    Err(RuntimeError::Config(_))
                ),
                "non-STQ {flag}=1"
            );
        }
        // Layer presence and HC a8 gating under Auto.
        let mut s_no_gdn =
            preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        apply_store_gate(
            &mut s_no_gdn,
            StorePrefillFacts {
                has_gdn: false,
                ..FULL_STORE
            },
        )
        .unwrap();
        assert_eq!(
            (s_no_gdn.tri.gdn_wy, s_no_gdn.tri.qsa_masked),
            (Tri::Off, Tri::Auto)
        );

        let mut s_no_qsa =
            preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        apply_store_gate(
            &mut s_no_qsa,
            StorePrefillFacts {
                has_qsa: false,
                ..FULL_STORE
            },
        )
        .unwrap();
        assert_eq!(
            (s_no_qsa.tri.qsa_masked, s_no_qsa.tri.gdn_wy),
            (Tri::Off, Tri::Auto)
        );

        let mut s_no_hc =
            preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        apply_store_gate(
            &mut s_no_hc,
            StorePrefillFacts {
                all_hc_a8: false,
                ..FULL_STORE
            },
        )
        .unwrap();
        assert_eq!(
            (
                s_no_hc.tri.hc_pf,
                s_no_hc.tri.mps_pf,
                s_no_hc.tri.pf_moe2048
            ),
            (Tri::Off, Tri::Off, Tri::Auto)
        );
    }

    #[test]
    fn adaptive_1024_promotes_only_when_default_and_full_stack_fits() {
        for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
            let snap =
                preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
            let res = resolve_prefill_open(
                &snap,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &cfg,
            )
            .unwrap();
            assert_eq!(res.chunk_m, METAL_AUTO_PREFILL_M);
            assert!(res.w2.moe_half && res.w6.pf_moe2048 && res.w6.w6d.moe_smat);
            assert!(!res.w2.unpack_k6 && !res.w6.dense_smem && !res.w6.w6d.k6_smat);
            assert_eq!(
                (
                    res.tri.hc_pf,
                    res.tri.mps_pf,
                    res.tri.gdn_wy,
                    res.tri.qsa_masked
                ),
                (Tri::Auto, Tri::Auto, Tri::Auto, Tri::Auto)
            );
        }

        let c35 = ModelCfg::qwen4_35b();
        // Explicit ERALLM_METAL_PREFILL_M is always respected.
        for &m in &[256usize, 512, 2048] {
            let ms = m.to_string();
            let snap = preflight_snapshot_from(
                &env_map(&[(ENV_PREFILL_M, &ms)]),
                DEFAULT_PREFILL_M,
                None,
                true,
            )
            .unwrap();
            let res = resolve_prefill_open(
                &snap,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            )
            .unwrap();
            assert_eq!(res.chunk_m, m, "ERALLM_METAL_PREFILL_M={m}");
        }
        // Explicit --prefill-m != DEFAULT_PREFILL_M is always respected.
        for &m in &[128usize, 512] {
            let snap = preflight_snapshot_from(&env_map(&[]), m, None, true).unwrap();
            let res =
                resolve_prefill_open(&snap, (m, true), (32_768, 32_832, 512), true, &c35).unwrap();
            assert_eq!(res.chunk_m, m, "spec.prefill_m={m}");
        }
        // Disabling any of the 4 core stack toggles keeps chunk_m at 256.
        for flag in [
            ENV_MOE_HALF,
            ENV_W6_PF_MOE2048,
            ENV_W6D_MOE_SMAT,
            ENV_WAVE6_HC_PF,
            ENV_WAVE6_MPS_PF,
        ] {
            let snap =
                preflight_snapshot_from(&env_map(&[(flag, "0")]), DEFAULT_PREFILL_M, None, true)
                    .unwrap();
            let res = resolve_prefill_open(
                &snap,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            )
            .unwrap();
            assert_eq!(res.chunk_m, DEFAULT_PREFILL_M, "{flag}=0");
        }
        // Disabling GDN_WY or QSA_MASKED still promotes to 1024 because the 4 core switches are active.
        for flag in [ENV_W6G_GDN_WY, ENV_W6E_QSA_MASKED] {
            let snap =
                preflight_snapshot_from(&env_map(&[(flag, "0")]), DEFAULT_PREFILL_M, None, true)
                    .unwrap();
            let res = resolve_prefill_open(
                &snap,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            )
            .unwrap();
            assert_eq!(res.chunk_m, METAL_AUTO_PREFILL_M, "{flag}=0");
        }
        // tmax / nslot < 1024 falls back cleanly to 256 with the full stack intact.
        let snap = preflight_snapshot_from(&env_map(&[]), DEFAULT_PREFILL_M, None, true).unwrap();
        let res = resolve_prefill_open(
            &snap,
            (DEFAULT_PREFILL_M, false),
            (512, 512, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(res.chunk_m, DEFAULT_PREFILL_M);
        assert!(res.tri.is_auto_stack_active());
    }

    #[test]
    fn small_chunk_widths_demote_auto_cleanly_and_fail_closed_on_explicit_on() {
        let c35 = ModelCfg::qwen4_35b();
        // chunk_m = 32: MPS_PF (< 64) demotes, HC_PF + MOE_SMAT + PF_MOE2048 + GDN_WY + QSA stay on.
        let s32 = preflight_snapshot_from(
            &env_map(&[(ENV_PREFILL_M, "32")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let r32 = resolve_prefill_open(
            &s32,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(r32.chunk_m, 32);
        assert_eq!(
            (r32.tri.hc_pf, r32.tri.mps_pf, r32.tri.moe_smat),
            (Tri::Auto, Tri::Off, Tri::Auto)
        );

        let s32_on = preflight_snapshot_from(
            &env_map(&[(ENV_PREFILL_M, "32"), (ENV_WAVE6_MPS_PF, "1")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        assert!(matches!(
            resolve_prefill_open(
                &s32_on,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_WAVE6_MPS_PF)
        ));

        // chunk_m = 4: HC_PF, MPS_PF, MOE_SMAT (< 7) demote; PF_MOE2048, GDN_WY, QSA stay on.
        let s4 = preflight_snapshot_from(
            &env_map(&[(ENV_PREFILL_M, "4")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let r4 = resolve_prefill_open(
            &s4,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(r4.chunk_m, 4);
        assert_eq!(
            (
                r4.tri.hc_pf,
                r4.tri.mps_pf,
                r4.tri.moe_smat,
                r4.tri.pf_moe2048,
                r4.tri.gdn_wy
            ),
            (Tri::Off, Tri::Off, Tri::Off, Tri::Auto, Tri::Auto)
        );
        // Explicit MOE_SMAT=1 at chunk_m=4 fails closed at preflight!
        assert!(matches!(
            preflight_snapshot_from(
                &env_map(&[(ENV_PREFILL_M, "4"), (ENV_W6D_MOE_SMAT, "1")]),
                DEFAULT_PREFILL_M,
                None,
                true,
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_W6D_MOE_SMAT)
        ));

        // chunk_m = 1: all batched Auto toggles demote cleanly to Off; explicit GDN_WY=1 fails closed.
        let s1 = preflight_snapshot_from(
            &env_map(&[(ENV_PREFILL_M, "1")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        let r1 = resolve_prefill_open(
            &s1,
            (DEFAULT_PREFILL_M, false),
            (32_768, 32_832, 512),
            true,
            &c35,
        )
        .unwrap();
        assert_eq!(r1.chunk_m, 1);
        assert!(!r1.w2.moe_half && !r1.w6.pf_moe2048 && !r1.w6.w6d.moe_smat);
        assert_eq!(
            (
                r1.tri.hc_pf,
                r1.tri.mps_pf,
                r1.tri.gdn_wy,
                r1.tri.qsa_masked
            ),
            (Tri::Off, Tri::Off, Tri::Off, Tri::Off)
        );
        let s1_gdn = preflight_snapshot_from(
            &env_map(&[(ENV_PREFILL_M, "1"), (ENV_W6G_GDN_WY, "1")]),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        assert!(matches!(
            resolve_prefill_open(
                &s1_gdn,
                (DEFAULT_PREFILL_M, false),
                (32_768, 32_832, 512),
                true,
                &c35,
            ),
            Err(RuntimeError::Config(m)) if m.contains(ENV_W6G_GDN_WY)
        ));
    }

    #[test]
    fn snapshot_is_zero_toctou_across_subsequent_env_mutations() {
        let store = RefCell::new(HashMap::<String, String>::new());
        let snap = preflight_snapshot_from(
            &|k| store.borrow().get(k).cloned().ok_or(VarError::NotPresent),
            DEFAULT_PREFILL_M,
            None,
            true,
        )
        .unwrap();
        // Flip every env var after preflight; resolve_prefill_open must remain pinned to snapshot.
        {
            let mut m = store.borrow_mut();
            m.insert("Q38_PREFILL_PF".into(), "0".into());
            m.insert(ENV_WAVE6_HC_PF.into(), "0".into());
            m.insert(ENV_PREFILL_M.into(), "16".into());
        }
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
}
