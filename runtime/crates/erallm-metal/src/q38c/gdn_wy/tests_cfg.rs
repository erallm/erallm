//! Wave 6G-1 / Wave 6L-1 strict raw toggle, preflight conflicts, shape & checked overflow bounds,
//! loaded-model gates, source wiring order, and MSL structural checks.

use super::super::*;
use std::env::VarError;

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Result<String, VarError> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
            .ok_or(VarError::NotPresent)
    }
}

#[test]
fn wave6g_toggle_is_strict_raw_and_rejects_non_utf8() {
    assert_eq!(parse_toggle(Err(VarError::NotPresent)), Ok(false));
    assert_eq!(parse_toggle(Ok(String::new())), Ok(false));
    assert_eq!(parse_toggle(Ok("0".into())), Ok(false));
    assert_eq!(parse_toggle(Ok("1".into())), Ok(true));
    for bad in [" 1", "1 ", "0 ", " 0", "true", "yes", "2", "01", "on"] {
        let err = parse_toggle(Ok(bad.into())).unwrap_err();
        assert!(err.contains(ENV_W6G_GDN_WY), "{bad:?}: {err}");
    }
    use std::os::unix::ffi::OsStringExt;
    let nu = parse_toggle(Err(VarError::NotUnicode(std::ffi::OsString::from_vec(
        vec![0xfe],
    ))));
    assert!(nu.unwrap_err().contains(ENV_W6G_GDN_WY));
}

#[test]
fn wave6g_preflight_rejects_conflicts_only_when_on() {
    let on = (ENV_W6G_GDN_WY, "1");
    assert_eq!(preflight_env(env(&[on]), None), Ok(true));
    assert_eq!(
        preflight_env(
            env(&[
                on,
                ("Q38_GDN", "f32r4"),
                ("Q38_FUSE", "1"),
                ("Q38_MEGA", "0")
            ]),
            Some(true)
        ),
        Ok(true)
    );
    assert_eq!(
        preflight_env(env(&[on, ("Q38_GDN", "f32r8")]), None),
        Ok(true)
    );
    for bad in [
        ("Q38_PREFILL_PF", "0"),
        ("Q38_MEGA", "1"),
        ("Q38_FUSE", "0"),
        ("Q38_GDN", "f16w"),
        ("Q38_GDN", "r1"),
        ("Q38_GDN", "bogus"),
        ("Q38_BMAX", "bad"),
    ] {
        let e = preflight_env(env(&[on, bad]), None).unwrap_err();
        assert!(e.starts_with(ENV_W6G_GDN_WY), "{bad:?}: {e}");
        assert_eq!(
            preflight_env(env(&[bad]), None),
            Ok(false),
            "off ignores {bad:?}"
        );
    }
    let e = preflight_env(env(&[on]), Some(false)).unwrap_err();
    assert!(e.contains("already latched"), "{e}");
    assert!(preflight_env(env(&[on, ("Q38_PREFILL_PF", "0")]), Some(true)).is_err());
    assert!(preflight_env(env(&[(ENV_W6G_GDN_WY, "yes")]), None).is_err());
}

#[test]
fn wave6g_shape_plan_bounds_and_loaded_gate() {
    for cfg in [
        crate::model_cfg::ModelCfg::qwen4_35b(),
        crate::model_cfg::ModelCfg::qwen38_125b(),
    ] {
        assert_eq!(validate_shape(&cfg), Ok(()));
        for &m in &[1usize, 31, 32, 256, 2048, 4096] {
            let p = W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, m).unwrap();
            assert_eq!(p.n_chunks, m.div_ceil(W6G_BT));
            assert_eq!(
                p.u_bytes,
                p.n_chunks * cfg.gdn_vh * W6G_BT * cfg.gdn_vd_head * 4
            );
            assert!(p.total_bytes() > 0 && p.glast_bytes >= 16 && p.mqk_bytes >= 16);
            assert_eq!(index_bounds(&cfg, m), Ok(()));
        }
        assert!(W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, 0).is_err());
        assert!(
            W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, W6G_MAX_ALLOC_M + 1).is_err()
        );
        let on = (ENV_W6G_GDN_WY, "1");
        assert_eq!(
            open_check_at(true, &cfg, (256, 0), env(&[on]), None, None),
            Ok(Some(0))
        );
        assert_eq!(
            open_check_at(
                true,
                &cfg,
                (256, 0),
                env(&[on, ("Q38_BMAX", "12")]),
                None,
                None
            ),
            Ok(Some(12))
        );
        assert_eq!(
            open_check_at(
                true,
                &cfg,
                (256, 0),
                env(&[on, ("Q38_BMAX", "12")]),
                None,
                Some(4)
            ),
            Ok(Some(4))
        );
        assert!(open_check_at(true, &cfg, (1, 0), env(&[on]), None, None).is_err());
        assert_eq!(
            open_check_at(false, &cfg, (1, 0), env(&[]), Some(false), None),
            Ok(None)
        );
    }
    let mut bad = crate::model_cfg::ModelCfg::qwen4_35b();
    bad.gdn_vh = 33;
    assert!(validate_shape(&bad).is_err());
    bad.gdn_vh = 32;
    bad.gdn_kd = 64;
    assert!(validate_shape(&bad).is_err());
    bad.gdn_kd = 128;
    bad.gdn_vd_head = 64;
    assert!(validate_shape(&bad).is_err());
    bad.gdn_vd_head = 128;
    bad.gdn_conv_k = 3;
    assert!(validate_shape(&bad).is_err());
    assert!(W6gGdnPlan::new(usize::MAX, 128, 128, 4096).is_err());

    assert_eq!(
        loaded_gate(false, Some("nope"), false, false, false),
        Ok(())
    );
    assert_eq!(loaded_gate(true, None, true, true, true), Ok(()));
    assert!(loaded_gate(true, Some("Q38_GDN=f16w"), true, true, true).is_err());
    assert!(loaded_gate(true, None, false, true, true).is_err());
    assert!(loaded_gate(true, None, true, false, true).is_err());
    assert!(loaded_gate(true, None, true, true, false).is_err());
}

#[test]
fn wave6g_scratch_rows_reject_mt_above_alloc_m() {
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    let plan = |m: usize| W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, m).unwrap();
    let (p33, p34) = (plan(33), plan(34));
    // mt=33 and mt=34 share 2 chunk-padded chunks, so byte sizes alone cannot reject mt=34.
    assert_eq!(p33.total_bytes(), p34.total_bytes());
    let lens = |p: &W6gGdnPlan| {
        [
            p.u_bytes,
            p.w_bytes,
            p.qs_bytes,
            p.kd_bytes,
            p.mqk_bytes,
            p.glast_bytes,
        ]
        .map(Some)
    };
    let alloc33 = lens(&p33);
    assert!(p33.fits(33, alloc33));
    assert!(!p34.fits(33, alloc33), "alloc_m=33 must reject mt=34");
    assert!(p34.fits(34, alloc33));
    assert!(plan(1).fits(33, alloc33));
    let mut short = alloc33;
    short[5] = Some(p33.glast_bytes - 4);
    assert!(!p33.fits(33, short));
    short[5] = None;
    assert!(!p33.fits(33, short));
    let gl = p33.n_chunks * cfg.gdn_vh * W6G_GINFO_STRIDE * 4;
    assert_eq!((W6G_GINFO_STRIDE, p33.glast_bytes), (100, gl));
    let pf = include_str!("mod.rs");
    let enc = &pf[pf.find("pub(crate) fn encode_pipe_gdn").unwrap()..];
    assert!(enc.find("if mt > w6g.alloc_m {").unwrap() < enc.find("w6g.covers(&plan)").unwrap());
}

#[test]
fn wave6g_msl_and_wiring_invariants() {
    for (cfg, hv_lit) in [
        (crate::model_cfg::ModelCfg::qwen4_35b(), "W6G_HV = 32u"),
        (crate::model_cfg::ModelCfg::qwen38_125b(), "W6G_HV = 48u"),
    ] {
        let src = wave6g_gdn_wy_library_src(&cfg);
        assert!(src.contains(hv_lit), "missing {hv_lit}");
        for k in W6G_KERNELS {
            assert_eq!(src.matches(&format!("kernel void {k}(")).count(), 1, "{k}");
        }
        assert!(src.contains("W6G_BT = 32u, W6G_PIPE_DB = 16u, W6G_NT = 128u;"));
        assert!(src.contains("simdgroup_float8x8 s0, s1, s2, s3, s4, s5, s6, s7;"));
        assert!(src.contains("if (c == n_chunks - 1u)"));
        assert!(src.contains("w6g_invert_tril_32x32("));
        assert!(!src.contains("w6g_wy_legacy_recur"));
        assert!(!src.contains("-30.0f") && !src.contains("-104.0f"));
        assert!(src.contains("device float* u_out"));
        assert!(src.contains("const float g_val = exp(lg);\n      is_zero = (g_val == 0.0f);"));
        assert!(src.contains("W6G_GINFO_STRIDE = 100u;"));
        assert!(src.contains("vv_sc_s[sg] = vv_sc;") && src.contains("= half4(vv / sc);"));
        assert!(src.contains("if (vv_sc > 1.0f) w6g_stage_v("));
        assert!(src.contains(
            "ginfo_out[ch_idx * ulong(W6G_GINFO_STRIDE) + 65ul + ulong(sg * 8u + fm)] = w_sc;"
        ));
        assert!(src.contains("p3.thread_elements()[1] *= s_sc * gi[65u + 25u + fn];"));
    }

    let pa = include_str!("../../backend/prefill_auto.rs");
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(pa.contains("crate::gdn_wy::preflight_env("));
    assert!(pao.contains("crate::gdn_wy::open_check_at("));
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    let at = |s: &str| lu.find(s).unwrap_or_else(|| panic!("{s}"));
    assert!(
        at("METAL_OPEN_LOCK") < at("resolve_prefill_open(")
            && at("resolve_prefill_open(") < at("locked.profile.mark_entering_load(")
            && at("BmaxPinGuard::pin(w6.bmax_raw)")
                < at("try_bind_prefill_waves_tri(&mut pf_tri)?;")
            && at("try_bind_prefill_waves_tri(&mut pf_tri)?;")
                < at("locked.profile.promote_ready(verified_profile);")
    );
    let ex = include_str!("../../backend/spec_exec.rs");
    assert!(ex.contains("crate::gdn_wy::w6g_batch_gate(model.s.w6g_gdn.on, unmet)"));
    assert!(pao.contains("crate::gdn_wy::w6g_open_gate(model, unmet)"));
    let pf = include_str!("../eng/enc_prefill.rs");
    assert!(
        pf.contains("if s.w6g_gdn.on {")
            && pf.contains("self.w6g_gdn_pipe(")
            && !pf.contains("self.w6g_gdn_wy(")
    );
    let scr = include_str!("../eng/scratch.rs");
    assert!(scr.contains("v.extend(s.w6g_gdn.bufs());"));
    let audit = include_str!("../../backend/audit.rs");
    assert!(audit.contains("\"wave6g_gdn_wy.metal\","));
}
