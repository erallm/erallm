//! Ignored live M4 Max pfprof (Wave 6M): per-kernel GPU ms of the production batched prefill
//! (`prefill_batched_range` chunking: main layers over `p` rows, MTP layer over `p - 1` rows) of a
//! tokenized prompt file cycled to `Q38_W6M_P` tokens (the `erallm bench --prompt-file --prompt-len` ids).
//! Loads through the backend's own validated open path (every `ERALLM_METAL_*` toggle and preflight).
//! Run the test binary with `pfprof` as its first argument (the filter): `eng::mtp_proc()` then stays
//! `false`, matching `erallm bench`. env: `Q38_W6M_MODEL` (checkpoint dir), `Q38_W6M_PROMPT` (UTF-8 text
//! file), optional `Q38_W6M_P` (`2..=eng::tmax()`: batched prefill needs >= 2 rows; default 4096),
//! `Q38_W6M_MTP` (`0|1`, default 0), `Q38_W6M_WALLS` (`1..=16`, default 3), `ERALLM_METAL_PREFILL_M`.
//! A loaded model that production would prefill token-by-token (`can_batch_prefill_safe` false, e.g.
//! `ERALLM_METAL_PREFILL_M=1`) fails with the unmet batch-prefill prerequisite instead of being profiled.

use std::env::VarError;

/// Strict integer env in `lo..=hi` (unset: `default`), checked before any checkpoint work.
fn env_usize(
    key: &str,
    v: Result<String, VarError>,
    default: usize,
    (lo, hi): (usize, usize),
) -> Result<usize, String> {
    match v {
        Err(VarError::NotPresent) => Ok(default),
        Err(e) => Err(format!("{key}: {e}")),
        Ok(s) => match s.parse::<usize>() {
            Ok(n) if (lo..=hi).contains(&n) => Ok(n),
            _ => Err(format!("{key}={s:?}: expected an integer in {lo}..={hi}")),
        },
    }
}

/// Strict `0|1` toggle (unset: off).
fn env_toggle(key: &str, v: Result<String, VarError>) -> Result<bool, String> {
    match v.as_deref() {
        Err(VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        Ok(s) => Err(format!("{key}={s:?}: expected 0 or 1")),
        Err(e) => Err(format!("{key}: {e}")),
    }
}

/// `Q38_W6M_P` prompt length: batched minimum `2` (production prefills `p - start > 1` rows batched) up to the
/// effective KV ceiling `tmax`; validated before the checkpoint load.
fn w6m_prompt_len(v: Result<String, VarError>, tmax: usize) -> Result<usize, String> {
    env_usize("Q38_W6M_P", v, 4096.min(tmax), (2, tmax))
}

/// `erallm bench` prompt ids: the tokenized file cycled to `p` tokens.
fn cycle_ids(toks: &[u32], p: usize) -> Vec<u32> {
    assert!(!toks.is_empty(), "prompt tokenized to 0 tokens");
    (0..p).map(|i| toks[i % toks.len()]).collect()
}

#[test]
fn pfprof_env_is_validated_before_load() {
    let ok = |s: &str| Ok(s.to_string());
    assert_eq!(env_usize("K", Err(VarError::NotPresent), 7, (1, 9)), Ok(7));
    assert_eq!(env_usize("K", ok("9"), 7, (1, 9)), Ok(9));
    for bad in ["0", "10", "", " 3", "3 ", "-1", "2.0", "x"] {
        assert!(env_usize("K", ok(bad), 7, (1, 9)).is_err(), "{bad:?}");
    }
    assert!(env_usize("K", Err(VarError::NotUnicode("x".into())), 7, (1, 9)).is_err());
    assert_eq!(env_toggle("T", Err(VarError::NotPresent)), Ok(false));
    assert_eq!(env_toggle("T", ok("0")), Ok(false));
    assert_eq!(env_toggle("T", ok("1")), Ok(true));
    for bad in ["", " 1", "1 ", "true", "2"] {
        assert!(env_toggle("T", ok(bad)).is_err(), "{bad:?}");
    }
    assert!(env_toggle("T", Err(VarError::NotUnicode("x".into()))).is_err());
    assert_eq!(cycle_ids(&[5, 6, 7], 7), vec![5, 6, 7, 5, 6, 7, 5]);
    assert_eq!(cycle_ids(&[5, 6, 7], 2), vec![5, 6]);
    // Q38_W6M_P bounds: batched minimum 2 and the effective tmax ceiling.
    assert_eq!(w6m_prompt_len(Err(VarError::NotPresent), 32768), Ok(4096));
    assert_eq!(w6m_prompt_len(ok("2"), 32768), Ok(2));
    assert_eq!(w6m_prompt_len(ok("32768"), 32768), Ok(32768));
    assert_eq!(w6m_prompt_len(ok("4096"), 4096), Ok(4096));
    for bad in ["0", "1", "32769", "65536"] {
        assert!(w6m_prompt_len(ok(bad), 32768).is_err(), "{bad:?}");
    }
    assert!(w6m_prompt_len(ok("4097"), 4096).is_err());
}

#[test]
#[ignore = "live checkpoint GPU pfprof; run under qrun.sh gpu -- with `pfprof` as the first argument"]
fn pfprof_w6m_live() {
    let p = w6m_prompt_len(std::env::var("Q38_W6M_P"), crate::eng::tmax())
        .unwrap_or_else(|e| panic!("{e}"));
    let mtp =
        env_toggle("Q38_W6M_MTP", std::env::var("Q38_W6M_MTP")).unwrap_or_else(|e| panic!("{e}"));
    let walls = env_usize("Q38_W6M_WALLS", std::env::var("Q38_W6M_WALLS"), 3, (1, 16))
        .unwrap_or_else(|e| panic!("{e}"));
    let dir = std::env::var("Q38_W6M_MODEL").expect("Q38_W6M_MODEL");
    let prompt = std::env::var("Q38_W6M_PROMPT").expect("Q38_W6M_PROMPT");
    let tok = erallm_tokenizer::BpeTokenizer::from_file(
        &std::path::Path::new(&dir).join("tokenizer.json"),
    )
    .expect("tokenizer.json");
    let text = std::fs::read_to_string(&prompt).expect("read Q38_W6M_PROMPT");
    let ids = cycle_ids(&tok.encode(&text, true), p);
    let mut spec = erallm_runtime::BackendLoadSpec::new(&dir);
    spec.speculative = if mtp {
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
        mtp,
        "MTP head load must follow Q38_W6M_MTP"
    );
    let (m, pm, gdn_pf) = (&b.model, b.allocated_prefill_m, b.has_gdn_prefill_pipeline);
    if !super::super::spec_exec::can_batch_prefill_safe(m, pm, gdn_pf) {
        panic!(
            "pfprof_w6m_live: loaded model is ineligible for batched prefill (production would prefill \
             token-by-token): {} (allocated_prefill_m={pm}, has_gdn_prefill_pipeline={gdn_pf})",
            super::super::spec_exec::batch_prefill_unmet(m, pm, gdn_pf).unwrap_or("unknown")
        );
    }
    b.model
        .pfprof_prod(&ids, b.mtp.as_ref(), b.allocated_prefill_m, walls);
}
