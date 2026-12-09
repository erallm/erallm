//! Ignored live M4 Max kprof (Wave 6L-2): per-kernel GPU us of the real decode (`Q38_KPROF_M` unset / 1) or verify
//! step (`Q38_KPROF_M = 2..6`) at context `Q38_KPROF_CTX`, i.e. the measured inputs of the `Q38_DYN_C` step-cost
//! priors. Loads through the backend's own validated open path (every `ERALLM_METAL_*` toggle and preflight).
//! Run the test binary with `kprof` as its first argument (the filter) so `eng::mtp_proc()` sees the `kprof`
//! subcommand. env: `Q38_W6L2_MODEL` (checkpoint dir), `Q38_W6L2_IDS` (whitespace-separated prompt token ids, at
//! least `Q38_KPROF_CTX + 20`), optional `ERALLM_METAL_PREFILL_M`.

/// Strict `Q38_KPROF_M` (unset: `1`; else an integer in `1..=MMAX`), checked before any checkpoint work.
fn kprof_m(v: Result<String, std::env::VarError>) -> Result<usize, String> {
    let mmax = crate::eng::MMAX;
    match v {
        Err(std::env::VarError::NotPresent) => Ok(1),
        Err(e) => Err(format!("Q38_KPROF_M: {e}")),
        Ok(s) => match s.parse::<usize>() {
            Ok(m) if (1..=mmax).contains(&m) => Ok(m),
            _ => Err(format!(
                "Q38_KPROF_M={s:?}: expected an integer in 1..={mmax}"
            )),
        },
    }
}

#[test]
fn kprof_m_is_validated_before_load() {
    use std::env::VarError;
    assert_eq!(kprof_m(Err(VarError::NotPresent)), Ok(1));
    for m in 1..=crate::eng::MMAX {
        assert_eq!(kprof_m(Ok(m.to_string())), Ok(m));
    }
    for bad in ["0", "7", "", "-1", " 2", "2.0", "x"] {
        assert!(kprof_m(Ok(bad.into())).is_err(), "Q38_KPROF_M={bad:?}");
    }
    assert!(kprof_m(Err(VarError::NotUnicode("x".into()))).is_err());
}

#[test]
#[ignore = "live checkpoint GPU kprof; run under qrun.sh gpu -- with `kprof` as the first argument"]
fn kprof_w6l2_live() {
    let m = kprof_m(std::env::var("Q38_KPROF_M")).unwrap_or_else(|e| panic!("{e}"));
    let dir = std::env::var("Q38_W6L2_MODEL").expect("Q38_W6L2_MODEL");
    let ids_path = std::env::var("Q38_W6L2_IDS").expect("Q38_W6L2_IDS");
    let ids: Vec<u32> = std::fs::read_to_string(&ids_path)
        .expect("read Q38_W6L2_IDS")
        .split_whitespace()
        .map(|t| t.parse().expect("token id"))
        .collect();
    let ctx: usize =
        std::env::var("Q38_KPROF_CTX").map_or(0, |v| v.parse().expect("Q38_KPROF_CTX"));
    let (warm, steps) = (2usize, 16usize);
    let need = ctx + warm + steps + 2;
    assert!(ids.len() >= need, "{ids_path}: {} ids < {need}", ids.len());
    let mut spec = erallm_runtime::BackendLoadSpec::new(&dir);
    spec.speculative = if m >= 2 {
        erallm_runtime::SpeculativeMode::Mtp
    } else {
        erallm_runtime::SpeculativeMode::Off
    };
    if let Ok(pm) = std::env::var("ERALLM_METAL_PREFILL_M") {
        spec.prefill_m = pm.parse().expect("ERALLM_METAL_PREFILL_M");
    }
    let b = super::super::step_support::load_metal_bundle_locked(&spec).expect("Metal load");
    assert_eq!(
        b.mtp.is_some(),
        m >= 2,
        "MTP head load must follow Q38_KPROF_M={m}"
    );
    b.model.kprof(&ids[..need], warm, b.mtp.as_ref());
}
