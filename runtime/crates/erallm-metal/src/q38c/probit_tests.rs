use std::collections::BTreeMap;

use super::*;
use crate::model_cfg::ModelCfg;
use crate::stq_kern::{stq_msl_for, wave6h_cfg};

fn extra(kv: &[(&str, &str)]) -> BTreeMap<String, String> {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn parse(kv: &[(&str, &str)]) -> Result<Option<ProbitRequest>, String> {
    ProbitRequest::parse(&extra(kv), |_| None)
}

fn csv(nl: usize, f: impl Fn(usize) -> f32) -> String {
    (0..nl)
        .map(|l| format!("{}", f(l)))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn probit_reexports_support_per_call_env_and_sigma_bits() {
    let env = |k: &str| (k == ENV_SIGMA).then(|| "1.5".to_string());
    let from_env = ProbitRequest::parse(&extra(&[]), env).unwrap().unwrap();
    assert_eq!(
        (from_env.sigma, from_env.tau),
        (ProbitSigma::Ramp(1.5), DEFAULT_TAU)
    );
    let p = ProbitRequest::parse(&extra(&[(KEY_SIGMAS, "0.0,1.5")]), env)
        .unwrap()
        .unwrap()
        .resolve(2)
        .unwrap();
    assert_eq!(
        (p.sigma_bits(0), p.sigma_bits(1), p.sigma_bits(2)),
        (0, 1.5f32.to_bits(), 0)
    );
    assert_eq!(SENTINEL_EID, 0xFFFF_FFFF);
}

#[test]
fn model_cfg_with_probit_tracks_base_topk_and_rejects_other_geometry() {
    let base = ModelCfg::qwen4_35b();
    assert_eq!(base.base_topk(), 8);
    assert_eq!(base.probit_sigma_bits(3), 0);
    let req = parse(&[(KEY_SIGMA, "1.0")]).unwrap().unwrap();
    let p = base.clone().with_probit(&req).unwrap();
    assert_eq!((p.topk, p.base_topk()), (9, 8));
    assert!(p.is_35b() && !p.is_125b_legacy());
    assert_eq!(p.default_dyn_c(), base.default_dyn_c());
    assert_ne!(p, base);
    assert_eq!(
        p.probit_sigma_bits(p.nl),
        0,
        "MTP layer index stays hard top-K"
    );
    assert!(p.probit_sigma_bits(0) != 0);
    assert!(p.clone().with_probit(&req).is_err());

    let e = ModelCfg::qwen38_125b().with_probit(&req).unwrap_err();
    assert!(e.contains("35B"), "{e}");
    let mut odd = ModelCfg::qwen4_35b();
    odd.model_type = "qwen4_exp".into();
    assert!(odd.with_probit(&req).is_err());
    let short = parse(&[(KEY_SIGMAS, &csv(39, |_| 1.0))]).unwrap().unwrap();
    assert!(ModelCfg::qwen4_35b().with_probit(&short).is_err());
}

fn store_tensors(nl: usize, bf16_router: bool, stq: bool, mtp: bool) -> BTreeMap<String, String> {
    let mut t = BTreeMap::new();
    let mut layer = |p: String| {
        let sw = format!("{p}mlp.switch_mlp.gate_proj");
        let name = if stq {
            format!("{sw}.g0.trellis")
        } else {
            format!("{sw}.weight")
        };
        t.insert(name, "U16".to_string());
        t.insert(
            format!("{p}mlp.gate.weight"),
            if bf16_router { "BF16" } else { "U32" }.to_string(),
        );
    };
    for l in 0..nl {
        layer(format!("{}{l}.", crate::eng::PFX));
    }
    if mtp {
        layer(format!("{}layers.0.", crate::mtp::P));
    }
    t
}

fn gate(
    t: &BTreeMap<String, String>,
    nl: usize,
    stq: bool,
    mega: bool,
    rtr_bf16_disabled: bool,
) -> Result<(), String> {
    check_store(
        |k| t.contains_key(k),
        |k| t.get(k).cloned(),
        nl,
        stq,
        mega,
        rtr_bf16_disabled,
    )
}

#[test]
fn probit_store_gate_requires_stq_moe_bf16_router_everywhere() {
    let ok = store_tensors(4, true, true, true);
    gate(&ok, 4, true, false, false).unwrap();
    assert!(gate(&ok, 4, false, false, false)
        .unwrap_err()
        .contains("STQ"));
    assert!(gate(&ok, 4, true, true, false)
        .unwrap_err()
        .contains("Q38_MEGA"));
    assert!(gate(&ok, 4, true, false, true)
        .unwrap_err()
        .contains("Q38_RTR_BF16"));
    // affine experts
    let e = gate(&store_tensors(4, true, false, false), 4, true, false, false).unwrap_err();
    assert!(e.contains("not STQ"), "{e}");
    // affine / 8-bit router
    let e = gate(&store_tensors(4, false, true, false), 4, true, false, false).unwrap_err();
    assert!(e.contains("BF16"), "{e}");
    // missing trunk layer
    assert!(gate(&ok, 5, true, false, false).is_err());
    // an MTP layer with an affine router is rejected too (it would hit the hard top-9 `k_topk`)
    let mut bad_mtp = ok.clone();
    bad_mtp.insert(
        format!("{}layers.0.mlp.gate.weight", crate::mtp::P),
        "U32".into(),
    );
    assert!(gate(&bad_mtp, 4, true, false, false)
        .unwrap_err()
        .contains("mtp"));
    // Metal's gate does not probe a lone grouped `g0.trellis` (unlike CUDA); preserve that contract here.
    let mut grouped_only_mtp = store_tensors(4, true, true, false);
    grouped_only_mtp.insert(
        format!(
            "{}layers.0.mlp.switch_mlp.gate_proj.g0.trellis",
            crate::mtp::P
        ),
        "U16".into(),
    );
    gate(&grouped_only_mtp, 4, true, false, false).unwrap();
    // no MTP at all is fine
    gate(&store_tensors(4, true, true, false), 4, true, false, false).unwrap();
}

#[test]
fn probit_off_msl_has_no_probit_symbols_and_legacy_write_block() {
    let off = ModelCfg::qwen4_35b();
    assert_eq!(consts_msl(&off), "");
    assert_eq!(helper_msl(&off), "");
    let legacy = r#"      float sm = 0.0f;
      for (uint k = 0u; k < STQ_TOPK; k++) sm += p[sel[k]];
      for (uint k = 0u; k < STQ_TOPK; k++) {
        eid[t * STQ_TOPK + k] = sel[k];
        ew[t * STQ_TOPK + k] = p[sel[k]] / sm;
      }
"#;
    assert_eq!(rtr_write_block(&off, 6), legacy);
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for src in [stq_msl_for(&cfg), wave6h_cfg::library(&cfg)] {
            assert!(
                !src.contains("PROBIT") && !src.contains("probit"),
                "{}",
                cfg.model_type
            );
            assert!(!src.contains("@RTR_WRITE"), "unreplaced placeholder");
        }
    }
}

#[test]
fn probit_msl_has_one_shared_helper_and_every_router_calls_it() {
    let req = parse(&[(KEY_SIGMA, "1.0"), (KEY_TAU, "1.5")])
        .unwrap()
        .unwrap();
    let cfg = ModelCfg::qwen4_35b().with_probit(&req).unwrap();
    let main = stq_msl_for(&cfg);
    let w6h = wave6h_cfg::library(&cfg);
    for (name, src) in [("main", &main), ("w6h", &w6h)] {
        assert!(src.contains("STQ_PROBIT_ON = 1u;"), "{name}");
        assert!(src.contains("STQ_PROBIT_TAU = 1.5f;"), "{name}");
        assert!(
            src.contains("constant constexpr uint STQ_TOPK = 9u;"),
            "{name}"
        );
        assert_eq!(
            src.matches("static inline void stq_probit_write(").count(),
            1,
            "{name}"
        );
        assert_eq!(
            src.matches("0.3275911f").count(),
            1,
            "{name}: erf formula duplicated"
        );
        assert!(
            !src.contains("@RTR_WRITE"),
            "{name}: unreplaced placeholder"
        );
    }
    // decode m1..m6 + m32 + prefill `k_rtr_topk_pf` = 8 call sites in the main library, none of the hard writer left
    assert_eq!(main.matches("stq_probit_write_rows(g, p, sel,").count(), 8);
    assert!(!main.contains("ew[t * STQ_TOPK + k] = p[sel[k]] / sm;"));
    assert_eq!(w6h.matches("stq_probit_write(sel, sw, delta,").count(), 1);
    assert!(!w6h.contains("(sm > 0.0f) ? (sw[lane] / sm)"));
}

#[test]
fn probit_topology_reconcile_allows_raw_read_cfg_after_probit_pin() {
    let raw = ModelCfg::qwen4_35b();
    let req = parse(&[(KEY_SIGMA, "0.025")]).unwrap().unwrap();
    let pinned = raw.clone().with_probit(&req).unwrap();
    assert_eq!(pinned.topk, 9);
    assert_eq!(pinned.base_topk(), 8);
    // `read_cfg` passes raw topology (`topk=8, probit=None`) after `open()` pinned `topk=9, probit=Some(...)`.
    crate::model_cfg::assert_topology_matches(&pinned, &raw);
    assert!(
        std::panic::catch_unwind(|| {
            crate::model_cfg::assert_topology_matches(&pinned, &ModelCfg::qwen38_125b());
        })
        .is_err(),
        "different architecture must still fail topology parity"
    );
}
