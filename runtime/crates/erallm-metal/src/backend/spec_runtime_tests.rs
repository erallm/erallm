use super::*;

#[test]
fn m4b_mtp2_reuses_ready_draft_across_accept_reject_and_logits_transition() {
    let mut seed_state = MtpSeedState::NeedsLayerAndDraft;
    let mut pending: Vec<u32> = Vec::new();
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::SeedThenRun
    );
    seed_state = MtpSeedState::Ready;
    pending = vec![202];
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::ReuseCached(202)
    );
    pending = vec![303];
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::ReuseCached(303)
    );
    seed_state = MtpSeedState::NeedsLayerAndDraft;
    pending.clear();
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::SeedThenRun
    );
    seed_state = MtpSeedState::Ready;
    pending = vec![404];
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::ReuseCached(404)
    );
    pending.clear();
    assert_eq!(
        plan_mtp2_greedy_action(seed_state, &pending),
        Mtp2GreedyAction::SerialFallback
    );
}

#[test]
fn m2_context_limit_error_does_not_mutate_anchor_or_mtp_state() {
    use super::super::guards::check_decode_context_fits;

    let cfg = MetalSpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
    let (mut rt, _) = build_metal_session_parts(
        cfg,
        true,
        true,
        128,
        "10.10,12.10,14.20,17.20,19.10,20.40",
        2,
        true,
        false,
    );
    rt.pld.observe(&[10, 20, 30, 40, 50, 99, 10, 20]);
    rt.pld_needs_anchor = true;
    let mut seed_state = MtpSeedState::NeedsLayerAndDraft;

    let mut attempt_decode = |c_val: usize, pos_val: usize, tok: u32| -> Result<()> {
        check_decode_context_fits(c_val, pos_val, 4096, 4160)?;
        rt.observe_anchor_if_needed(tok);
        seed_state = MtpSeedState::Ready;
        Ok(())
    };
    assert!(attempt_decode(4096, 4096, 30).is_err());
    assert!(rt.pld_needs_anchor);
    assert_eq!(seed_state, MtpSeedState::NeedsLayerAndDraft);
    assert_eq!(rt.pld.extend(&[30], 3), Vec::<u32>::new());
    assert_eq!(
        metal_width_strategy(2, true, false),
        AutoWidthStrategy::MetalBaselineMtpFloor
    );
    assert_eq!(
        metal_width_strategy(5, true, false),
        AutoWidthStrategy::V2AllWidths
    );
    // R1-M2: heads without `p_hat` (e.g. L38) keep MetalBaselineMtpFloor so pending drafts are not discarded.
    assert_eq!(
        metal_width_strategy(5, false, false),
        AutoWidthStrategy::MetalBaselineMtpFloor
    );
}

#[test]
fn wave6b_v2_fused_floor_env_is_strict_and_selects_floor_strategy() {
    let env = |v: Option<&'static str>| {
        move |k: &str| match (k, v) {
            (ENV_V2_FUSED_FLOOR, Some(s)) => Ok(s.to_string()),
            _ => Err(std::env::VarError::NotPresent),
        }
    };
    assert!(!parse_v2_fused_floor(&env(None)).unwrap());
    assert!(!parse_v2_fused_floor(&env(Some(""))).unwrap());
    assert!(!parse_v2_fused_floor(&env(Some("0"))).unwrap());
    assert!(parse_v2_fused_floor(&env(Some("1"))).unwrap());
    for bad in ["2", "true", "on", "yes", "01", "-1", "1x", " 1", "0 "] {
        let e = parse_v2_fused_floor(&env(Some(bad)))
            .unwrap_err()
            .to_string();
        assert!(e.contains(ENV_V2_FUSED_FLOOR), "{bad}: {e}");
        assert!(preflight_wave6b_env(&env(Some(bad))).is_err());
    }
    assert!(preflight_wave6b_env(&env(Some("1"))).is_ok());
    assert!(preflight_wave6b_env(&env(None)).is_ok());
    // Off: the V2AllWidths / MetalBaselineMtpFloor selection is byte-for-byte the pre-Wave-6B mapping.
    for (drafts, phat) in [(1, true), (2, true), (5, false), (3, true), (5, true)] {
        let off = metal_width_strategy(drafts, phat, false);
        let on = metal_width_strategy(drafts, phat, true);
        if drafts > 2 && phat {
            assert_eq!(off, AutoWidthStrategy::V2AllWidths);
            assert_eq!(on, AutoWidthStrategy::V2FusedMtpFloor);
        } else {
            assert_eq!(off, AutoWidthStrategy::MetalBaselineMtpFloor);
            assert_eq!(on, AutoWidthStrategy::MetalBaselineMtpFloor);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn wave6b_lm_argmax_env_is_validated_at_preflight_and_rejects_non_stq_heads() {
    let env = |lm: &'static str, q38_lmh: Option<&'static str>| {
        move |k: &str| match (k, q38_lmh) {
            (crate::lmf1::ENV_WAVE6_LM_ARGMAX, _) => Ok(lm.to_string()),
            ("Q38_LMH", Some(v)) => Ok(v.to_string()),
            _ => Err(std::env::VarError::NotPresent),
        }
    };
    assert_eq!(
        preflight_wave6b_env(&env("", None)).unwrap().lm_argmax,
        Tri::Auto
    );
    assert_eq!(
        preflight_wave6b_env(&env("", Some("dense")))
            .unwrap()
            .lm_argmax,
        Tri::Off
    );
    assert_eq!(
        preflight_wave6b_env(&env("0", Some("dense")))
            .unwrap()
            .lm_argmax,
        Tri::Off
    );
    assert_eq!(
        preflight_wave6b_env(&env("1", None)).unwrap().lm_argmax,
        Tri::On
    );
    for conflict in ["dense", "frt1"] {
        let e = preflight_wave6b_env(&env("1", Some(conflict)))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(crate::lmf1::ENV_WAVE6_LM_ARGMAX) && e.contains(conflict),
            "{conflict}: {e}"
        );
    }
    for bad in ["2", "true", "on"] {
        let e = preflight_wave6b_env(&env(bad, None))
            .unwrap_err()
            .to_string();
        assert!(e.contains(crate::lmf1::ENV_WAVE6_LM_ARGMAX), "{bad}: {e}");
    }
    assert!(validate_wave6b_lm_head(false, false).is_ok());
    assert!(validate_wave6b_lm_head(true, true).is_ok());
    assert!(validate_wave6b_lm_head(true, false).is_err());
    // Pre-validated fused_floor flows directly into session parts without re-reading env.
    let cfg = MetalSpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
    let (mut rt_on, _) = build_metal_session_parts(
        cfg.clone(),
        true,
        true,
        128,
        "10.10,12.10,14.20,17.20,19.10,20.40",
        5,
        true,
        true,
    );
    let (mut rt_off, _) = build_metal_session_parts(
        cfg,
        true,
        true,
        128,
        "10.10,12.10,14.20,17.20,19.10,20.40",
        5,
        true,
        false,
    );
    rt_on.pending_drafts = vec![42];
    rt_on.pending_probs = vec![0.01];
    rt_off.pending_drafts = vec![42];
    rt_off.pending_probs = vec![0.01];
    assert_eq!(rt_on.build_candidates(10, 1000, 6), vec![10, 42]);
    assert_eq!(rt_off.build_candidates(10, 1000, 6), vec![10]);
}

#[cfg(target_os = "macos")]
#[test]
fn wave6b_lm_argmax_metadata_preflight_tri_semantics() {
    // Metadata preflight: rejects missing STQ trellis, non-K6 rate (K4=64), and oversized K6 trellis as Config.
    use super::super::open_guards::TensorShapeDesc;
    let check_meta = |mode: Tri, d: usize, v: usize, rate_n: Option<usize>| {
        let t_shape = [d / 16, v / 16, rate_n.unwrap_or(0)];
        let u_shape = [d];
        let v_shape = [v];
        let t_bytes = rate_n.map(|r| (d / 16) * (v / 16) * r * 2).unwrap_or(0);
        resolve_wave6b_lm_head_metadata(mode, &(), d, v, |_, k| match k {
            "language_model.lm_head.trellis" if rate_n.is_some() => Some(TensorShapeDesc {
                dtype: "U16",
                shape: &t_shape,
                byte_len: t_bytes,
            }),
            "language_model.lm_head.suh" if rate_n.is_some() => Some(TensorShapeDesc {
                dtype: "F16",
                shape: &u_shape,
                byte_len: d * 2,
            }),
            "language_model.lm_head.svh" if rate_n.is_some() => Some(TensorShapeDesc {
                dtype: "F16",
                shape: &v_shape,
                byte_len: v * 2,
            }),
            _ => None,
        })
    };
    assert_eq!(check_meta(Tri::Off, 2048, 248_320, None).unwrap(), Tri::Off);
    assert_eq!(
        check_meta(Tri::Off, 2048, 248_320, Some(96)).unwrap(),
        Tri::Off
    );
    assert_eq!(
        check_meta(Tri::On, 2048, 248_320, Some(96)).unwrap(),
        Tri::On
    );
    assert_eq!(
        check_meta(Tri::Auto, 2048, 248_320, Some(96)).unwrap(),
        Tri::Auto
    );
    assert_eq!(
        check_meta(Tri::Auto, 2048, 248_320, None).unwrap(),
        Tri::Off
    );
    assert_eq!(
        check_meta(Tri::Auto, 2048, 248_320, Some(64)).unwrap(),
        Tri::Off
    );
    assert_eq!(
        check_meta(Tri::Auto, 32_768, 1_048_576, Some(96)).unwrap(),
        Tri::Off
    );
    for (d, v, rate) in [
        (2048, 248_320, None),
        (2048, 248_320, Some(64)),
        (32_768, 1_048_576, Some(96)),
    ] {
        assert!(matches!(
            check_meta(Tri::On, d, v, rate),
            Err(erallm_runtime::RuntimeError::Config(_))
        ));
    }
}

#[test]
fn wave6k2_metal_dyn_c_priors_select_w6h_35b_only_when_unset() {
    let base = "10.10,12.10,14.20,17.20,19.10,20.40";
    let miss = || Err(std::env::VarError::NotPresent);
    assert_eq!(
        resolve_metal_dyn_c_csv(true, false, base, miss()).unwrap(),
        base
    );
    assert_eq!(
        resolve_metal_dyn_c_csv(true, false, base, Ok("bad".into())).unwrap(),
        base
    );
    assert_eq!(
        resolve_metal_dyn_c_csv(true, true, base, miss()).unwrap(),
        METAL_DYN_C_35B_W6H_CSV
    );
    assert_eq!(
        dinkelbach_from_csv(
            &resolve_metal_dyn_c_csv(true, true, base, miss()).unwrap(),
            METAL_DYN_C_35B,
            METAL_PLD_Q
        )
        .step_costs,
        METAL_DYN_C_35B_W6H
    );
    assert_eq!(
        resolve_metal_dyn_c_csv(false, true, "18.91,21.77,24.44,30.19,33.47,34.89", miss())
            .unwrap(),
        "18.91,21.77,24.44,30.19,33.47,34.89"
    );
    assert_eq!(
        resolve_metal_dyn_c_csv(true, true, base, Ok("9,10,11,12,13,14".into())).unwrap(),
        "9,10,11,12,13,14"
    );
    for bad in [
        "",
        "bad",
        "   ",
        "1,2,3,4,5",
        "1,2,3,4,5,6,bad",
        "1,2,3,4,5,6,7",
        "1,2,3,4,5,0",
        "1,2,3,4,5,-1",
        "1,2,3,4,5,inf",
        "1,2,3,4,5,NaN",
    ] {
        assert!(
            matches!(
                resolve_metal_dyn_c_csv(true, true, base, Ok(bad.into())),
                Err(erallm_runtime::RuntimeError::Config(_))
            ),
            "expected Config error for Q38_DYN_C={bad:?}"
        );
        assert!(
            matches!(
                resolve_metal_dyn_c_csv(false, true, base, Ok(bad.into())),
                Err(erallm_runtime::RuntimeError::Config(_))
            ),
            "125B must also reject Q38_DYN_C={bad:?}"
        );
    }
    for bad_pf in ["", "bad"] {
        assert!(matches!(
            preflight_wave6b_env(&|k| match k {
                "ERALLM_METAL_WAVE6_DECODE" => Ok("1".into()),
                "Q38_DYN_C" => Ok(bad_pf.into()),
                _ => Err(std::env::VarError::NotPresent),
            }),
            Err(erallm_runtime::RuntimeError::Config(_))
        ));
        // Under default `Tri::Auto`, malformed `Q38_DYN_C` demotes decode to `Tri::Off` at preflight so
        // open succeeds with baseline priors instead of failing after `promote_ready`.
        let auto = preflight_wave6b_env(&|k| match k {
            "Q38_DYN_C" => Ok(bad_pf.into()),
            _ => Err(std::env::VarError::NotPresent),
        })
        .unwrap();
        assert_eq!(auto.decode, Tri::Off);
        assert_eq!(
            resolve_metal_dyn_c_csv(true, false, base, Ok(bad_pf.into())).unwrap(),
            base
        );
    }
    // Non-UTF-8 `Q38_DYN_C`: explicit `=1` rejects at preflight; `Auto` demotes cleanly to `Tri::Off`.
    let non_utf8_dyn = |decode_on: bool| {
        move |k: &str| match k {
            "ERALLM_METAL_WAVE6_DECODE" if decode_on => Ok("1".into()),
            "Q38_DYN_C" => Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "bad",
            ))),
            _ => Err(std::env::VarError::NotPresent),
        }
    };
    assert!(matches!(
        preflight_wave6b_env(&non_utf8_dyn(true)),
        Err(erallm_runtime::RuntimeError::Config(_))
    ));
    assert_eq!(
        preflight_wave6b_env(&non_utf8_dyn(false)).unwrap().decode,
        Tri::Off
    );
    // Valid explicit `Q38_DYN_C` keeps `Auto` enabled.
    assert_eq!(
        preflight_wave6b_env(&|k| match k {
            "Q38_DYN_C" => Ok("9,10,11,12,13,14".into()),
            _ => Err(std::env::VarError::NotPresent),
        })
        .unwrap()
        .decode,
        Tri::Auto
    );
}

#[test]
fn wave6l2_decode_mma_without_decode_is_a_config_error_on_every_target() {
    let env = |decode: Option<&'static str>| {
        move |k: &str| match (k, decode) {
            ("ERALLM_METAL_WAVE6_DECODE_MMA", _) => Ok("1".to_string()),
            ("ERALLM_METAL_WAVE6_DECODE", Some(v)) => Ok(v.to_string()),
            _ => Err(std::env::VarError::NotPresent),
        }
    };
    for decode in [None, Some(""), Some("0")] {
        let r = preflight_wave6b_env(&env(decode));
        assert!(
            matches!(&r, Err(erallm_runtime::RuntimeError::Config(m))
                if m.contains("ERALLM_METAL_WAVE6_DECODE_MMA=1 requires")),
            "DECODE={decode:?}: {r:?}"
        );
    }
    let on = preflight_wave6b_env(&env(Some("1"))).unwrap();
    assert_eq!(on.decode, Tri::On);
    assert!(on.decode_mma);
}
