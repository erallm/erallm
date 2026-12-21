//! ADR-0003 Metal Wave 6C 0-GPU open-path tests: strict `ERALLM_METAL_WAVE6_HC_PF` parse (no trim) before the
//! locks / quarantine reap, pre-load prerequisites (`Q38_FUSE`, latched `Q38_PREFILL_PF`, HC2 MMA, shape), scratch
//! capacity / 32-bit bounds, the loaded-model gate, one-parse propagation (diagnostic load off, no env re-read),
//! fail-fast dispatch anchors, and the untouched baseline `hc2m16` MMA8 / MMA16 generators.
use super::wave6_hc::{validate_shape, DOWN, KERNELS, TG_SMEM_BYTES, UP, WR_NORM};
use super::wave6_hc_cfg::{
    check_capacity, index_bounds, loaded_gate, open_check_at, HcPfLayout, HcPfLoaded, HcPfScrBytes,
};
use crate::backend::spec_runtime::{preflight_wave6b_env, Tri, ENV_WAVE6_HC_PF};

fn lookup(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let m: std::collections::HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent)
}

const Q4: (usize, usize, usize) = (2048, 256, 4);
const Q38: (usize, usize, usize) = (2560, 320, 4);

#[test]
fn wave6c_toggle_is_strict_and_parsed_in_the_pre_lock_preflight() {
    let get = |v: Option<&str>| {
        let kv: Vec<(&str, &str)> = v.map(|v| vec![(ENV_WAVE6_HC_PF, v)]).unwrap_or_default();
        preflight_wave6b_env(&lookup(&kv))
    };
    for auto in [None, Some("")] {
        assert_eq!(get(auto).unwrap().hc_pf, Tri::Auto, "{auto:?}");
    }
    assert_eq!(get(Some("0")).unwrap().hc_pf, Tri::Off);
    assert_eq!(get(Some("1")).unwrap().hc_pf, Tri::On);
    for bad in [" 1 ", " 1", "1 ", "true", "01", "2", "on", "yes", "0 "] {
        match get(Some(bad)) {
            Err(erallm_runtime::RuntimeError::Config(m)) => {
                assert!(m.contains(ENV_WAVE6_HC_PF), "{m}")
            }
            other => panic!("{bad:?}: expected Config, got {other:?}"),
        }
    }
    use std::os::unix::ffi::OsStringExt;
    let nu = preflight_wave6b_env(&|k: &str| {
        if k == ENV_WAVE6_HC_PF {
            Err(std::env::VarError::NotUnicode(
                std::ffi::OsString::from_vec(vec![0xfe]),
            ))
        } else {
            Err(std::env::VarError::NotPresent)
        }
    });
    assert!(matches!(nu, Err(erallm_runtime::RuntimeError::Config(_))));
    // Parsed by `preflight_metal_open` before the quarantine reap and before `METAL_OPEN_LOCK` /
    // `LOCKED_PROCESS_PROFILE` (taken inside `load_model_under_lock`); passed down, never re-read.
    let step = include_str!("../../backend/step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (pre, reap, call) = (
        lb.find("let (env_cfg, mut w6b, mut pf_snap) = preflight_metal_open(spec.prefill_m)?;")
            .unwrap(),
        lb.find("reap_quarantined_devices();").unwrap(),
        lb.find("load_model_under_lock(").unwrap(),
    );
    assert!(pre < reap && reap < call);
    assert!(lb[call..].contains("w6b,\n"));
    let pa = include_str!("../../backend/prefill_auto.rs");
    assert!(pa.contains("hc_pf: parse(ENV_WAVE6_HC_PF)?,"));
}

#[test]
fn wave6c_open_check_runs_under_the_lock_before_load_and_ready() {
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    assert!(lu.contains("    w6b: Wave6bEnvCfg,\n"));
    assert!(!lu.contains("std::env::var(crate::backend::spec_runtime::ENV_WAVE6_HC_PF"));
    let (lock, chk, mark, load, ready) = (
        lu.find("METAL_OPEN_LOCK").unwrap(),
        lu.find("let pf = resolve_prefill_open(").unwrap(),
        lu.find("locked.profile.mark_entering_load(").unwrap(),
        lu.find("try_bind_prefill_waves_tri(&mut pf_tri)?;")
            .unwrap(),
        lu.find("locked.profile.promote_ready(verified_profile);")
            .unwrap(),
    );
    assert!(lock < chk && chk < mark && mark < load && load < ready);
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(pao.contains("crate::hc2m16::wave6_hc_cfg::open_check_cfg_bmax("));
    // Loaded-model gate inside `w6_open_gate` -> `apply_loaded_gates_tri` (rolled back before Ready).
    let ex = include_str!("../../backend/spec_exec.rs");
    let g = &ex[ex.find("pub(crate) fn w6_open_gate(").unwrap()..];
    let g = &g[..g.find("\n}\n").unwrap()];
    assert!(g.contains("super::prefill_auto::apply_loaded_gates_tri(model, unmet, tri)"));
    assert!(pao.contains("crate::hc2m16::w6c_open_gate(model, unmet)"));
}

#[test]
fn wave6c_open_check_rejects_unmet_prerequisites_with_config() {
    let ok = |kv: &[(&str, &str)], latched| open_check_at(true, Q4, (2048, 0), lookup(kv), latched);
    assert!(ok(&[], None).is_ok() && ok(&[], Some(true)).is_ok());
    assert!(open_check_at(true, Q38, (64, 0), lookup(&[]), None).is_ok());
    for (kv, why) in [
        (vec![("Q38_FUSE", "0")], "Q38_FUSE=0"),
        (vec![("Q38_PREFILL_PF", "0")], "Q38_PREFILL_PF=0"),
        (vec![("Q38_HC2MMA", "0")], "Q38_HC2MMA=0"),
        (vec![("Q38_HC2", "0")], "Q38_HC2=0"),
        (vec![("Q38_MEGA", "1")], "Q38_MEGA"),
        (vec![("Q38_GDN", "f16w")], "Q38_GDN"),
    ] {
        let e = ok(&kv, None).unwrap_err();
        assert!(e.contains(ENV_WAVE6_HC_PF) && e.contains(why), "{e}");
    }
    let e = ok(&[], Some(false)).unwrap_err();
    assert!(
        e.contains("latched") && e.contains("Q38_PREFILL_PF=0"),
        "{e}"
    );
    let e = open_check_at(true, Q4, (6, 0), lookup(&[]), None).unwrap_err();
    assert!(e.contains("> 6 rows"), "{e}");
    for shape in [(2048, 256, 3), (2176, 256, 4), (2048, 96, 4), (2048, 0, 4)] {
        let e = open_check_at(true, shape, (2048, 0), lookup(&[]), None).unwrap_err();
        assert!(e.contains("unsupported model shape"), "{shape:?}: {e}");
    }
    // Toggle off: nothing is checked.
    let bad = lookup(&[("Q38_FUSE", "0"), ("Q38_PREFILL_PF", "0")]);
    assert!(open_check_at(false, (1, 1, 3), (1, 0), bad, Some(false)).is_ok());
    assert!(validate_shape(2048, 256, 4).is_ok() && validate_shape(2560, 320, 4).is_ok());
}

#[test]
fn wave6c_layout_capacity_and_32bit_bounds() {
    let (d, low) = (2048usize, 256usize);
    let l = HcPfLayout::new(d, low, 33);
    assert_eq!(l.xg_down_off, (2 * 33 * 4 * 2048u64).div_ceil(256) * 256);
    assert_eq!(l.xg_up_off % 256, 0);
    assert!(l.xg_up_off >= 2 * 33 * 256 && l.xg_down_off % 256 == 0);
    assert_eq!(l.xg_down_off_f32() as u64 * 4, l.xg_down_off);
    // `Scr::n` (FP32 `M x FH`), `Scr::part` (`M x 16 FLOW`) and `Scr::blk` (`M x 4 (d / 256) 4`) as `Scr`
    // allocates them always hold the FP16 halves + 256 B aligned partials.
    for (d, low) in [(d, low), (Q38.0, Q38.1)] {
        let full = |m: u64| HcPfScrBytes {
            h: 4 * m * 4 * d as u64,
            n: 4 * m * 4 * d as u64,
            part: 4 * m * 16 * low as u64,
            blk: 4 * m * 16 * (d / 256) as u64,
            mixed: 4 * m * d as u64,
            inj: 4 * m * 4,
            br: 4 * m * d as u64,
        };
        for m in [7usize, 32, 33, 1024, 2048] {
            assert!(
                check_capacity(d, low, m, &full(m as u64)).is_ok(),
                "{d} {m}"
            );
        }
    }
    let exact = |m: usize| {
        let l = HcPfLayout::new(d, low, m);
        let mm = m as u64;
        HcPfScrBytes {
            h: 4 * mm * 4 * d as u64,
            n: l.n_bytes,
            part: l.part_bytes,
            blk: l.blk_bytes,
            mixed: 4 * mm * d as u64,
            inj: 4 * mm * 4,
            br: 4 * mm * d as u64,
        }
    };
    let b = exact(100);
    assert!(check_capacity(d, low, 100, &b).is_ok());
    type Field = fn(&mut HcPfScrBytes) -> &mut u64;
    let fields: [(Field, &str); 7] = [
        (|b| &mut b.h, "`h`"),
        (|b| &mut b.n, "`n (n_h16"),
        (|b| &mut b.part, "`part (m_h16"),
        (|b| &mut b.blk, "`blk"),
        (|b| &mut b.mixed, "`mixed`"),
        (|b| &mut b.inj, "`inj`"),
        (|b| &mut b.br, "`stq_br`"),
    ];
    for (f, name) in fields {
        let mut s = b;
        *f(&mut s) -= 1;
        let e = check_capacity(d, low, 100, &s).unwrap_err();
        assert!(e.contains(name) && e.contains(ENV_WAVE6_HC_PF), "{e}");
    }
    assert!(index_bounds(2560, 320, crate::prefill::PREFILL_M_MAX).is_ok());
    let e = index_bounds(2560, 320, 1 << 20).unwrap_err();
    assert!(e.contains("u32::MAX"), "{e}");
}

#[test]
fn wave6c_loaded_gate_rejects_every_unmet_fact() {
    let (d, low) = (Q4.0, Q4.1);
    let good = HcPfLoaded {
        hc_pf: true,
        batch_unmet: None,
        fuse: true,
        hc2: true,
        hc2mma: true,
        pf_on: true,
        all_hc_a8: true,
        missing_kernel: None,
        rows: 64,
        scr: HcPfScrBytes {
            h: u64::MAX,
            n: u64::MAX,
            part: u64::MAX,
            blk: u64::MAX,
            mixed: u64::MAX,
            inj: u64::MAX,
            br: u64::MAX,
        },
    };
    assert!(loaded_gate(d, low, &good).is_ok());
    let cases: Vec<(HcPfLoaded<'_>, &str)> = vec![
        (
            HcPfLoaded {
                batch_unmet: Some("Q38_FUSE=0 (unfused kernels)"),
                ..good.clone()
            },
            "batched",
        ),
        (
            HcPfLoaded {
                fuse: false,
                ..good.clone()
            },
            "fuse=false",
        ),
        (
            HcPfLoaded {
                hc2: false,
                ..good.clone()
            },
            "hc2=false",
        ),
        (
            HcPfLoaded {
                hc2mma: false,
                ..good.clone()
            },
            "hc2mma=false",
        ),
        (
            HcPfLoaded {
                pf_on: false,
                ..good.clone()
            },
            "prefill_pf=false",
        ),
        (
            HcPfLoaded {
                all_hc_a8: false,
                ..good.clone()
            },
            "a8 MMA8",
        ),
        (
            HcPfLoaded {
                missing_kernel: Some(DOWN),
                ..good.clone()
            },
            DOWN,
        ),
        (
            HcPfLoaded {
                scr: HcPfScrBytes { blk: 0, ..good.scr },
                ..good.clone()
            },
            "`blk",
        ),
    ];
    for (f, why) in cases {
        let e = loaded_gate(d, low, &f).unwrap_err();
        assert!(e.contains(ENV_WAVE6_HC_PF) && e.contains(why), "{why}: {e}");
    }
    let off = HcPfLoaded {
        hc_pf: false,
        fuse: false,
        ..good.clone()
    };
    assert!(loaded_gate(d, low, &off).is_ok());
}

#[test]
fn wave6c_propagates_once_and_diag_load_is_off() {
    let run = include_str!("../run/mod.rs");
    let diag =
        &run[run.find("pub fn load_model(").unwrap()..run.find("pub fn load_model_with(").unwrap()];
    assert!(diag.contains(".with_wave6c(false)") && !diag.contains("std::env"));
    let ww = &run[run.find("pub fn with_wave6c(").unwrap()..];
    let ww = &ww[..ww.find("\n    }\n").unwrap()];
    assert!(
        ww.contains("self.k.bind_wave6c(&self.dev, hc_pf);")
            && ww.contains("self.s.w6c_hc_pf = hc_pf;")
    );
    assert!(include_str!("../eng/scratch.rs").contains("w6c_hc_pf: false,"));
    // No process-env reader of the toggle after open (dispatch reads only `Scr::w6c_hc_pf`).
    for (name, src) in [
        ("enc_wave6c.rs", include_str!("../eng/enc_wave6c.rs")),
        ("enc_hc.rs", include_str!("../eng/enc_hc.rs")),
        (
            "enc_prefill_moe.rs",
            include_str!("../eng/enc_prefill_moe.rs"),
        ),
        ("wave6_hc.rs", include_str!("wave6_hc.rs")),
        ("run/mod.rs", run),
    ] {
        assert!(!src.contains("WAVE6_HC_PF\")"), "{name}");
        assert!(!src.contains("ENV_WAVE6_HC_PF"), "{name}");
    }
    let cfg = include_str!("wave6_hc_cfg.rs");
    assert!(!cfg.contains("get(ENV_WAVE6_HC_PF)") && !cfg.contains("var(ENV_WAVE6_HC_PF)"));
}

#[test]
fn wave6c_dispatch_is_fail_fast_and_fuses_the_residual_write() {
    let hc = include_str!("../eng/enc_hc.rs");
    let w6 = hc.find("if inj && self.w6c_hc_on(s, mt) {").unwrap();
    assert!(w6 < hc.find("crate::hc2m16::ND_PF").unwrap());
    assert!(hc[w6..].starts_with(
        "if inj && self.w6c_hc_on(s, mt) {\n            return self.hc_w6_pf(s, a, w, mt, None);"
    ));
    let moe = include_str!("../eng/enc_prefill_moe.rs");
    let fused = moe.find("if stq_wr && self.w6c_hc_on(s, mt) {").unwrap();
    assert!(fused < moe.find("\"k_stq_hc_write\"").unwrap());
    assert!(moe.contains("self.hc_w6_pf(s, a, &ly.hm, mt, Some((&s.stq_br, &s.inj)));"));
    let enc = include_str!("../eng/enc_wave6c.rs");
    assert!(enc.contains("s.w6c_hc_pf && mt > 1 && self.use_pf(mt)"));
    assert!(enc.contains("refusing to fall back to k_hc2_*_a8_pf"));
    for k in [
        "pipeline `{n}` missing",
        "HC weights must be a8 MMA8",
        "check_capacity(d, low, mt, &bytes)",
    ] {
        assert!(enc.contains(k), "{k}");
    }
    assert!(!enc.contains("ND_PF") && !enc.contains("MO_PF"));
    assert_eq!(KERNELS, [WR_NORM, DOWN, UP]);
    for k in KERNELS {
        assert_eq!(
            crate::run::pfprof_category(&format!("G:{k}")),
            "6_HC2_MTP_Embed_Other"
        );
    }
}

#[test]
fn wave6c_msl_tg_memory_is_the_8_kib_epilogue_tile() {
    for (d, low) in [(2048usize, 256usize), (2560, 320)] {
        let src = super::wave6_hc::msl_for(d, low, 1e-6);
        assert_eq!(
            src.matches("threadgroup float sm[2048];").count(),
            2,
            "down + up epilogue tile = 8,192 B"
        );
        let decls: Vec<&str> = src
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("threadgroup ") && l.ends_with("];"))
            .collect();
        assert_eq!(decls.len(), 3, "{decls:?}");
        let k1 = (8 + 8 * (d / 256) + 32) * 4;
        assert!(k1 <= TG_SMEM_BYTES && decls.contains(&"threadgroup float red[IA + 32u];"));
        assert_eq!(TG_SMEM_BYTES, 2048 * 4);
        assert!(
            src.contains("simdgroup_multiply_accumulate(Q33, A3, B, Q33)")
                && src.contains("simdgroup_half8x8 A0, A1, A2, A3, B;")
        );
    }
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn wave6c_leaves_baseline_hc2_mma8_mma16_and_audit_untouched() {
    let (a, b) = (
        crate::model_cfg::ModelCfg::qwen4_35b(),
        crate::model_cfg::ModelCfg::qwen38_125b(),
    );
    let got = [
        fnv(&super::msl_for(a.d, a.hc_lr, a.eps)),
        fnv(&super::msl_for(b.d, b.hc_lr, b.eps)),
        fnv(&super::msl_mma8_for(a.d, a.hc_lr, a.eps)),
        fnv(&super::msl_mma8_for(b.d, b.hc_lr, b.eps)),
    ];
    assert_eq!(got, BASELINE_FNV, "baseline hc2m16 MSL changed: {got:#x?}");
    for src in [include_str!("mma16.rs"), include_str!("mma8.rs")] {
        assert!(!src.contains("wave6") && !src.contains("w6"));
    }
    let au = include_str!("../../backend/audit.rs");
    assert!(au.contains("\"wave6_hc.metal\"") && au.contains("(\"wave6a.metal\""));
}

/// FNV-1a of the `de04f28` baseline `hc2_mma16.metal` / `hc2_mma8.metal` (qwen4-35b, qwen3.8).
const BASELINE_FNV: [u64; 4] = [
    0x01a9_14b3_6e3b_02b0,
    0x121c_a995_935e_8c85,
    0xadaa_1c57_abfa_1dcf,
    0x18c3_454f_6075_6d24,
];
