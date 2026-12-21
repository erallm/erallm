//! 0-GPU tests for ADR-0003 Metal Wave 6A R1 open-path rules: `Q38_PREFILL_PF=0` rejection, the `DENSE_SMEM=1`
//! fail-fast K6 gate, and `Wave6aCfg` propagation from open to `Scr` (diagnostic load = `WAVE6A_OFF`, no env reread).

use crate::wave2::{
    self, k6_dense_gate, open_cfg_w6, w6_validate_pf, Wave6aCfg, DIAG_WAVES, ENV_MOE_HALF,
    ENV_PREFILL_PF, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM, ENV_W6_PF_MOE2048, UNPACK_K6_MIN_M,
    WAVE2_OFF, WAVE6A_OFF,
};

fn open(kv: &[(&str, &str)]) -> Result<(wave2::Wave2Cfg, Wave6aCfg, usize), String> {
    let m: std::collections::HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    open_cfg_w6(
        |k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent),
        2048,
        8192,
        8192,
        None,
    )
}

#[test]
fn wave6a_pf_moe2048_rejects_prefill_pf_off_at_open() {
    let base = [(ENV_W6_PF_MOE2048, "1"), (ENV_MOE_HALF, "1")];
    let e = open(&[base[0], base[1], (ENV_PREFILL_PF, "0")]).unwrap_err();
    assert!(
        e.contains(ENV_W6_PF_MOE2048) && e.contains(ENV_PREFILL_PF),
        "{e}"
    );
    assert!(wave2::open_cfg(
        |k| match k {
            ENV_W6_PF_MOE2048 | ENV_MOE_HALF => Ok("1".into()),
            ENV_PREFILL_PF => Ok("0".into()),
            _ => Err(std::env::VarError::NotPresent),
        },
        2048,
        8192,
        8192
    )
    .is_err());
    // `prefill_pf_on` treats everything but the exact "0" as on, so those opens keep the Wave 6A path.
    for pf in [None, Some("1"), Some("")] {
        let mut kv = base.to_vec();
        kv.extend(pf.map(|v| (ENV_PREFILL_PF, v)));
        let (_, w6, m) = open(&kv).unwrap();
        assert!(w6.pf_moe2048 && m == 2048, "{pf:?}");
    }
    // Without the Wave 6A MoE toggle `Q38_PREFILL_PF=0` stays the legacy baseline (also with `DENSE_SMEM=1`).
    assert_eq!(open(&[(ENV_PREFILL_PF, "0")]).unwrap().1, WAVE6A_OFF);
    let k6 = [
        (ENV_W6_DENSE_SMEM, "1"),
        (ENV_UNPACK_K6, "1"),
        (ENV_PREFILL_PF, "0"),
    ];
    assert!(open(&k6).unwrap().1.dense_smem);
    assert!(w6_validate_pf(&WAVE6A_OFF, Ok("0".into()), None).is_ok());
}

#[test]
fn wave6a_dense_smem_gate_fails_fast_in_scope() {
    let why = || Some("pipeline k_stq_k6_gemm_f16_smem_w6 missing".to_string());
    let m = UNPACK_K6_MIN_M;
    // In scope + met prerequisites: the unpack-once GEMM runs with or without the TG-staged variant.
    for smem in [false, true] {
        assert_eq!(k6_dense_gate(true, true, m, smem, None), Ok(true));
        assert_eq!(k6_dense_gate(true, true, 2048, smem, None), Ok(true));
    }
    // In scope + unmet: Wave 2 alone falls back; `DENSE_SMEM=1` names the failed prerequisite.
    assert_eq!(k6_dense_gate(true, true, m, false, why()), Ok(false));
    for unmet in [
        "W2Scr::k6 unpack-once K6 scratch not allocated",
        "stq_xp capacity 10 B < 256 x 2048 FP16",
        "pipeline k_stq_k6_gemm_f16_smem_w6 missing",
    ] {
        let e = k6_dense_gate(true, true, m, true, Some(unmet.into())).unwrap_err();
        assert!(e.contains(ENV_W6_DENSE_SMEM) && e.contains(unmet), "{e}");
    }
    // Out of scope never fails (small M, no `*_pf`, unpack-once off), even with an unmet prerequisite.
    for (on, pf, mt) in [
        (true, true, m - 1),
        (true, false, m),
        (false, true, m),
        (true, true, 7),
    ] {
        assert_eq!(
            k6_dense_gate(on, pf, mt, true, why()),
            Ok(false),
            "{on} {pf} {mt}"
        );
    }
    let enc = include_str!("../eng/enc_wave2.rs");
    assert!(enc.contains("Err(e) => return Err(format!(\"ADR-0003 Wave 6A: {e}\")),"));
    assert!(include_str!("../eng/scratch.rs")
        .contains("!w6cfg.dense_smem || !stq_on() || s.w2.k6.is_some()"));
}

#[test]
fn wave6a_cfg_propagates_from_open_and_diag_load_is_off() {
    // Diagnostic `run::load_model`: both waves off, consistent, and independent of any Wave 6A process env.
    assert_eq!(DIAG_WAVES, (WAVE2_OFF, WAVE6A_OFF));
    assert!(DIAG_WAVES.1.validate(&DIAG_WAVES.0).is_ok());
    let run = include_str!("../run/mod.rs");
    let diag =
        &run[run.find("pub fn load_model(").unwrap()..run.find("pub fn load_model_with(").unwrap()];
    assert!(diag.contains("crate::wave2::DIAG_WAVES") && !diag.contains("std::env"));
    assert!(
        run.contains("w6: crate::wave2::Wave6aCfg,")
            && run.contains("Scr::with_waves(&dev, w2, w3, w6)")
    );
    // Open path: the `Wave6aCfg` validated by `open_cfg_w6_model_at` via `resolve_prefill_open` is passed to `load_model_with_lm_argmax`.
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(pao.contains("crate::wave2::open_cfg_w6_model_at("));
    let step = include_str!("../../backend/step_support.rs");
    assert!(step.contains("let pf = resolve_prefill_open("));
    assert!(
        step.contains("crate::run::load_model_with_prefill_tri(")
            && step.contains("lm_argmax_mode")
            && step.contains("w6b.decode")
    );
    // `Scr` never rereads the Wave 6A env after model loading starts.
    let w3 = include_str!("../eng/enc_qsa_wave3.rs");
    let ww = &w3[w3.find("pub fn with_waves(").unwrap()..];
    let ww = &ww[..ww.find("\n    }\n").unwrap()];
    assert!(ww.contains("Self::with_wave2_w6(dev, w2cfg, w6cfg)") && !ww.contains("env"));
    for src in [
        w3,
        include_str!("../eng/scratch.rs"),
        include_str!("../eng/enc_wave6a.rs"),
        run,
    ] {
        assert!(!src.contains("Wave6aCfg::from_"), "late Wave 6A env reread");
    }
    let (w2, w6, _) = open(&[
        (ENV_W6_PF_MOE2048, "1"),
        (ENV_MOE_HALF, "1"),
        (ENV_W6_DENSE_SMEM, "1"),
        (ENV_UNPACK_K6, "1"),
    ])
    .unwrap();
    assert!(w2.moe_half && w2.unpack_k6);
    assert_eq!(
        w6,
        Wave6aCfg {
            pf_moe2048: true,
            dense_smem: true,
            ..Default::default()
        }
    );
}
