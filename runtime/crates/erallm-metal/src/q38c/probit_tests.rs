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
    // grouped MTP trellis without a BF16 gate is probed (matching CUDA) and rejected
    let mut grouped_only_mtp = store_tensors(4, true, true, false);
    grouped_only_mtp.insert(
        format!(
            "{}layers.0.mlp.switch_mlp.gate_proj.g0.trellis",
            crate::mtp::P
        ),
        "U16".into(),
    );
    let err = gate(&grouped_only_mtp, 4, true, false, false).unwrap_err();
    assert!(err.contains("mtp") && err.contains("BF16"), "{err}");
    // no MTP at all is fine
    gate(&store_tensors(4, true, true, false), 4, true, false, false).unwrap();
}

type TensorEntry = (&'static str, &'static str);
type MtpGateCase = (&'static str, &'static [TensorEntry], Option<&'static str>);

const MTP_GATE_CASES: &[MtpGateCase] = &[
    ("absent_mtp", &[], None),
    (
        "grouped_mtp_bf16_router",
        &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "BF16"),
        ],
        None,
    ),
    (
        "grouped_mtp_missing_router",
        &[("mlp.switch_mlp.gate_proj.g0.trellis", "U16")],
        Some("BF16"),
    ),
    (
        "grouped_mtp_u32_router",
        &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "U32"),
        ],
        Some("BF16"),
    ),
    (
        "grouped_mtp_f16_router",
        &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "F16"),
        ],
        Some("BF16"),
    ),
    (
        "bare_mtp_bf16_router",
        &[
            ("mlp.switch_mlp.gate_proj.trellis", "U16"),
            ("mlp.gate.weight", "BF16"),
        ],
        None,
    ),
    (
        "bare_mtp_missing_router",
        &[("mlp.switch_mlp.gate_proj.trellis", "U16")],
        Some("BF16"),
    ),
    (
        "bare_mtp_u32_router",
        &[
            ("mlp.switch_mlp.gate_proj.trellis", "U16"),
            ("mlp.gate.weight", "U32"),
        ],
        Some("BF16"),
    ),
    (
        "router_only_no_stq",
        &[("mlp.gate.weight", "BF16")],
        Some("not STQ"),
    ),
    (
        "affine_mtp_bf16_router",
        &[
            ("mlp.switch_mlp.gate_proj.weight", "U32"),
            ("mlp.gate.weight", "BF16"),
        ],
        Some("not STQ"),
    ),
];

#[test]
fn probit_store_gate_mtp_presence_table() {
    let mtp_prefix = format!("{}layers.0.", crate::mtp::P);
    assert_eq!(crate::eng::PFX, erallm_assets::probit::TRUNK_LAYER_PREFIX);
    assert_eq!(mtp_prefix, erallm_assets::probit::MTP_LAYER_PREFIX);
    for &(name, mtp_entries, want_err) in MTP_GATE_CASES {
        let mut t = store_tensors(4, true, true, false);
        for &(suffix, dtype) in mtp_entries {
            t.insert(format!("{mtp_prefix}{suffix}"), dtype.into());
        }
        match want_err {
            None => gate(&t, 4, true, false, false)
                .unwrap_or_else(|e| panic!("{name}: unexpected err '{e}'")),
            Some(needle) => {
                let err = gate(&t, 4, true, false, false).expect_err(name);
                assert!(
                    err.contains("mtp") && err.contains(needle),
                    "{name}: '{err}' lacks 'mtp' and '{needle}'"
                );
            }
        }
    }
}

#[test]
fn probit_erf_constants_and_writer_match_metal_msl() {
    let req = parse(&[(KEY_SIGMA, "1.0")]).unwrap().unwrap();
    let cfg = ModelCfg::qwen4_35b().with_probit(&req).unwrap();
    let msl = helper_msl(&cfg);
    for (lit, val) in erallm_assets::probit::ERF_POS_AS_LITERALS {
        assert_eq!(msl.matches(lit).count(), 1, "{lit} must appear once");
        let parsed: f32 = lit.trim_end_matches('f').parse().unwrap();
        assert_eq!(parsed.to_bits(), val.to_bits(), "{lit}");
    }
    assert!(msl.contains("return 1.0f - poly * exp(-x * x);"));
    assert!(msl.contains("0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)))"));
    assert!(msl.contains("if (STQ_PROBIT_TAPER_ON != 0u)"));
    assert!(msl.contains("const float h = t * t * (3.0f - 2.0f * t);"));
    assert!(msl.contains("if (STQ_PROBIT_CHEAP != 0u)"));
    assert!(msl.contains("static inline void stq_probit_stats_add("));
    assert!(msl.contains("if (sigma_l > 0.0f && delta < STQ_PROBIT_TAU * sigma_l)"));
    assert!(msl.contains("eid_out[K] = (w9 > 0.0f) ? sk[K] : 0xFFFFFFFFu;"));
    assert!(msl.contains("ew_out[k] = (smk > 0.0f) ? (pk[k] / smk) : (1.0f / float(K));"));
    assert!(!msl.contains("bf16_round_f32") && !msl.contains("bfloat"));
}

struct PrecisionCase {
    name: &'static str,
    pk: [f32; BASE_TOPK + 1],
    delta: f32,
    sigma: f32,
    tau: f32,
    in_band: bool,
    want_id8: u32,
}

fn assert_metal_precision_case(sk: &[u32; BASE_TOPK + 1], c: &PrecisionCase) {
    let (ids, wts) = probit_write_ref(sk, &c.pk, c.delta, c.sigma, c.tau);
    assert_eq!(&ids[..BASE_TOPK], &sk[..BASE_TOPK], "{} top-k ids", c.name);
    assert_eq!(ids[BASE_TOPK], c.want_id8, "{} slot 8 id", c.name);
    let smk: f32 = c.pk[..BASE_TOPK].iter().copied().sum();
    if c.in_band {
        let raw = blend_in_band_f32(&c.pk, smk, c.delta, c.sigma);
        for k in 0..=BASE_TOPK {
            assert_eq!(wts[k].to_bits(), raw[k].to_bits(), "{} w[{k}]", c.name);
        }
        assert_eq!(
            wts[BASE_TOPK] > 0.0,
            c.want_id8 != SENTINEL_EID,
            "{}",
            c.name
        );
    } else {
        for (k, (&got, &p)) in wts[..BASE_TOPK].iter().zip(&c.pk[..BASE_TOPK]).enumerate() {
            assert_eq!(got.to_bits(), (p / smk).to_bits(), "{} w[{k}]", c.name);
        }
        assert_eq!(wts[BASE_TOPK].to_bits(), 0, "{} oob w[8]", c.name);
    }
}

fn subnormal_pair_pk(bits: u32) -> [f32; BASE_TOPK + 1] {
    let mut pk = [0.0f32; BASE_TOPK + 1];
    pk[0] = 1.0;
    pk[7] = f32::from_bits(bits);
    pk[8] = f32::from_bits(bits);
    pk
}

#[test]
fn probit_write_ref_preserves_metal_f32_precision_vectors() {
    let sk = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
    let base_pk = [0.25f32, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05];
    let tiny_norm = [0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 1.0e-5, 1.0e-6];
    let exp_m92 = [
        1.0,
        1e-38,
        1e-38,
        1e-38,
        1e-38,
        1e-38,
        1e-38,
        (-88.0f32).exp(),
        (-92.0f32).exp(),
    ];
    let mut zero_p9 = base_pk;
    zero_p9[8] = 0.0;
    let mk = |name, pk, delta, sigma, tau, in_band, want_id8| PrecisionCase {
        name,
        pk,
        delta,
        sigma,
        tau,
        in_band,
        want_id8,
    };
    let cases = [
        mk("tie", base_pk, 0.0, 1.0, 1.5, true, 18),
        mk(
            "just_below_tau",
            base_pk,
            f32::from_bits(1.5f32.to_bits() - 1),
            1.0,
            1.5,
            true,
            18,
        ),
        mk("exact_tau", base_pk, 1.5, 1.0, 1.5, false, SENTINEL_EID),
        mk(
            "zero_sigma_pos",
            base_pk,
            0.0,
            0.0,
            1.5,
            false,
            SENTINEL_EID,
        ),
        mk(
            "zero_sigma_neg",
            base_pk,
            0.0,
            -0.0,
            1.5,
            false,
            SENTINEL_EID,
        ),
        mk("tiny_normal_p9", tiny_norm, 0.5, 1.0, 1.5, true, 18),
        // 2^-134 stays positive in f32 (unlike CUDA BF16); 0.5 * 2^-149 ties to even -> 0.0 in f32.
        mk(
            "tiny_bf16_tie_live_f32",
            subnormal_pair_pk(0x0001_0000),
            0.0,
            1.0,
            1.5,
            true,
            18,
        ),
        mk(
            "tiny_f32_underflow",
            subnormal_pair_pk(1),
            0.0,
            1.0,
            1.5,
            true,
            SENTINEL_EID,
        ),
        mk("tiny_exp_m92_live_f32", exp_m92, 4.0, 2.0, 3.0, true, 18),
        mk("saturated_q", base_pk, 9.0, 1.0, 10.0, true, SENTINEL_EID),
        mk("underflow_p9", zero_p9, 0.5, 1.0, 1.5, true, SENTINEL_EID),
    ];
    for c in &cases {
        assert_metal_precision_case(&sk, c);
    }
    // Pin full f32 retention (no BF16 rounding) and Metal's 1/K fallback when smk == 0.
    let (_, w_tiny) = probit_write_ref(&sk, &tiny_norm, 0.5, 1.0, 1.5);
    let w_tiny_bf16 = erallm_assets::bf16_to_f32(erallm_assets::f32_to_bf16_u16(w_tiny[8]));
    assert_ne!(w_tiny[8].to_bits(), w_tiny_bf16.to_bits());
    let (z_ids, z_wts) = probit_write_ref(&sk, &[0.0; 9], 0.0, 0.0, 1.5);
    assert_eq!(z_ids[8], SENTINEL_EID);
    assert_eq!(z_wts[8].to_bits(), 0);
    assert!(z_wts[..BASE_TOPK].iter().all(|w| *w == 0.125));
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
        assert!(src.contains("STQ_PROBIT_CHEAP = 0u;"), "{name}");
        assert!(src.contains("STQ_PROBIT_TAPER_ON = 0u;"), "{name}");
        assert!(src.contains("STQ_PROBIT_TAPER_LO = 0.0f;"), "{name}");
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

    let cheap_req = parse(&[
        (KEY_SIGMA, "1.0"),
        (KEY_TAU, "2.0"),
        (KEY_MODE, "cheap"),
        (KEY_TAPER_LO, "1.0"),
    ])
    .unwrap()
    .unwrap();
    let cheap_cfg = ModelCfg::qwen4_35b().with_probit(&cheap_req).unwrap();
    let cheap_consts = consts_msl(&cheap_cfg);
    assert!(cheap_consts.contains("STQ_PROBIT_TAU = 2.0f;"));
    assert!(cheap_consts.contains("STQ_PROBIT_CHEAP = 1u;"));
    assert!(cheap_consts.contains("STQ_PROBIT_TAPER_ON = 1u;"));
    assert!(cheap_consts.contains("STQ_PROBIT_TAPER_LO = 1.0f;"));
    #[cfg(target_os = "macos")]
    {
        let p_ref = crate::backend::open_guards::KernelModelProfile::from_model_cfg(&cfg);
        let p_cheap = crate::backend::open_guards::KernelModelProfile::from_model_cfg(&cheap_cfg);
        assert_ne!(p_ref.probit, p_cheap.probit);
        assert_eq!(stats_buf_offset(0, 40), 0);
        assert_eq!(stats_buf_offset(39, 40), 0);
        assert_eq!(stats_buf_offset(40, 40), 16);
    }
}

#[test]
fn probit_write_ref_with_cheap_and_taper_lo_fixtures() {
    let sk = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
    let pk = [0.25f32, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04];
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let (ids_c, wts_c) = probit_write_ref_with(&sk, &pk, 0.5, 1.0, 2.0, ProbitMode::Cheap, None);
    assert_eq!(ids_c, sk);
    let q = probit_q_tapered(0.5, 1.0, 2.0, None);
    for k in 0..BASE_TOPK - 1 {
        assert!((wts_c[k] - pk[k] / smk).abs() < 1e-6);
    }
    let wk = pk[BASE_TOPK - 1] / smk;
    assert!((wts_c[BASE_TOPK - 1] - q * wk).abs() < 1e-6);
    assert!((wts_c[BASE_TOPK] - (1.0 - q) * wk).abs() < 1e-6);
    assert!((wts_c.iter().sum::<f32>() - 1.0).abs() < 1e-6);

    // At u = 1.5 with taper_lo = 1.0, tau = 2.0, h(0.5) = 0.5, so q_taper > q_raw and w9_taper < w9_raw.
    let (_, w_raw) = probit_write_ref_with(&sk, &pk, 1.5, 1.0, 2.0, ProbitMode::Cheap, None);
    let (_, w_tap) = probit_write_ref_with(&sk, &pk, 1.5, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    assert!(w_tap[BASE_TOPK] > 0.0 && w_tap[BASE_TOPK] < w_raw[BASE_TOPK]);
    assert!((w_tap.iter().sum::<f32>() - 1.0).abs() < 1e-6);

    // At u == tau = 2.0 -> hard cutoff sentinel.
    let (ids_cut, w_cut) =
        probit_write_ref_with(&sk, &pk, 2.0, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    assert_eq!(ids_cut[BASE_TOPK], SENTINEL_EID);
    assert_eq!(w_cut[BASE_TOPK].to_bits(), 0);
}

#[test]
fn probit_metal_cheap_preserves_hard_top7_weights_bitwise() {
    // Regression witness: smk = 0.72, where `pk[k] * (1.0f / smk)` differs by 1 ULP from `pk[k] / smk`.
    let sk = [0u32, 1, 2, 3, 4, 5, 6, 7, 8];
    let pk = [0.16f32, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.05];
    let (_, w_hard) = probit_write_ref_with(&sk, &pk, 5.0, 1.0, 2.0, ProbitMode::Cheap, None);
    let (ids_c, w_cheap) = probit_write_ref_with(&sk, &pk, 0.5, 1.0, 2.0, ProbitMode::Cheap, None);
    let (_, w_taper) = probit_write_ref_with(&sk, &pk, 1.5, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    assert_eq!(ids_c[BASE_TOPK], 8);
    for k in 0..(BASE_TOPK - 1) {
        assert_eq!(
            w_cheap[k].to_bits(),
            w_hard[k].to_bits(),
            "cheap top-7 slot {k}"
        );
        assert_eq!(
            w_taper[k].to_bits(),
            w_hard[k].to_bits(),
            "taper top-7 slot {k}"
        );
    }
    let q = probit_q_tapered(0.5, 1.0, 2.0, None);
    assert_eq!(
        w_cheap[BASE_TOPK - 1].to_bits(),
        (q * w_hard[BASE_TOPK - 1]).to_bits()
    );
    assert_eq!(
        w_cheap[BASE_TOPK].to_bits(),
        ((1.0f32 - q) * w_hard[BASE_TOPK - 1]).to_bits()
    );
}

#[cfg(target_os = "macos")]
#[test]
fn probit_on_libraries_compile_offline_with_zero_warnings() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/probit_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    for (tag, kv) in [
        ("ref", vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "2.0")]),
        (
            "cheap_taper",
            vec![
                (KEY_SIGMA, "1.0"),
                (KEY_TAU, "2.0"),
                (KEY_MODE, "cheap"),
                (KEY_TAPER_LO, "1.0"),
            ],
        ),
        (
            "k10",
            vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "2.0"), (KEY_MODE, "k10")],
        ),
        (
            "k10_taper",
            vec![
                (KEY_SIGMA, "1.0"),
                (KEY_TAU, "2.0"),
                (KEY_MODE, "k10"),
                (KEY_TAPER_LO, "1.0"),
            ],
        ),
    ] {
        let req = parse(&kv).unwrap().unwrap();
        let cfg = ModelCfg::qwen4_35b().with_probit(&req).unwrap();
        for (kind, src) in [
            ("stq", stq_msl_for(&cfg)),
            ("w6h", wave6h_cfg::library(&cfg)),
        ] {
            let name = format!("probit_{tag}_{kind}.metal");
            let path = dir.join(&name);
            std::fs::write(&path, src).unwrap();
            match crate::tests_offline_metal::compile(&path) {
                None => {
                    eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}")
                }
                Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name}: {stderr}"),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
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

#[test]
fn probit_k10_cfg_msl_and_f32_writer_fixtures() {
    let raw = ModelCfg::qwen4_35b();
    let req = parse(&[
        (KEY_SIGMA, "1.0"),
        (KEY_TAU, "2.0"),
        (KEY_MODE, "k10"),
        (KEY_TAPER_LO, "1.0"),
    ])
    .unwrap()
    .unwrap();
    let k10 = raw.clone().with_probit(&req).unwrap();
    assert_eq!((k10.topk, k10.base_topk()), (10, 8));
    assert!(k10.is_35b() && !k10.is_125b_legacy());
    crate::model_cfg::assert_topology_matches(&k10, &raw);
    assert!(consts_msl(&k10).contains("constant constexpr uint STQ_PROBIT_K10 = 1u;"));
    let main = stq_msl_for(&k10);
    let w6h = wave6h_cfg::library(&k10);
    for (name, src) in [("main", &main), ("w6h", &w6h)] {
        assert!(
            src.contains("constant constexpr uint STQ_TOPK = 10u;"),
            "{name}"
        );
        assert!(
            src.contains("constant constexpr uint STQ_PROBIT_K10 = 1u;"),
            "{name}"
        );
        assert!(src.contains("stq_probit_write_k10("), "{name}");
        assert!(src.contains("stq_probit_write_k10_simd("), "{name}");
        assert!(src.contains("simd_ballot(p == 0u)"), "{name}");
        assert!(
            src.contains("old_ext > 0xFFFFFFFFu - extra_count"),
            "{name}"
        );
        for row in &PROBIT_K10_U_QMC4_HALF {
            for &v in row {
                let s = format!("{v:.9}f");
                assert!(src.contains(&s), "{name} missing K10 QMC literal {s}");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let p_ref = crate::backend::open_guards::KernelModelProfile::from_model_cfg(
            &raw.clone()
                .with_probit(&parse(&[(KEY_SIGMA, "1.0")]).unwrap().unwrap())
                .unwrap(),
        );
        let p_k10 = crate::backend::open_guards::KernelModelProfile::from_model_cfg(&k10);
        assert_ne!(p_ref.probit, p_k10.probit);
        assert_eq!(p_k10.topk, 10);
    }

    // Host reference fixtures (out-of-band, single-boundary, double-boundary, taper, zero-weight sentinels).
    let sk = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19];
    let mk_pk = |z: [f32; 10]| -> ([f32; 10], [f32; 4]) {
        let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: [f32; 10] = std::array::from_fn(|i| (z[i] - mx).exp());
        let tot: f32 = ex.iter().sum();
        (
            std::array::from_fn(|i| ex[i] / tot),
            [z[6], z[7], z[8], z[9]],
        )
    };
    let (pk0, lg0) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.5, 2.0, -0.5, -1.0]);
    let (id0, wt0) = probit_write_k10_ref(&sk, &pk0, lg0, 1.0, 2.0, None);
    assert_eq!((id0[8], id0[9]), (SENTINEL_EID, SENTINEL_EID));
    assert_eq!((wt0[8].to_bits(), wt0[9].to_bits()), (0, 0));

    let (pk1, lg1) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.4, 2.0, 1.5, -0.5]);
    let sk9: [u32; 9] = std::array::from_fn(|i| sk[i]);
    let pk1_9: [f32; 9] = std::array::from_fn(|i| pk1[i]);
    let (id1, wt1) = probit_write_k10_ref(&sk, &pk1, lg1, 1.0, 2.0, Some(1.0));
    let (r_id, r_wt) =
        probit_write_ref_with(&sk9, &pk1_9, 0.5, 1.0, 2.0, ProbitMode::Ref, Some(1.0));
    assert_eq!(&id1[..9], &r_id[..]);
    for k in 0..9 {
        assert_eq!(wt1[k].to_bits(), r_wt[k].to_bits(), "single-boundary {k}");
    }
    assert_eq!((id1[9], wt1[9].to_bits()), (SENTINEL_EID, 0));

    let (pk2, lg2) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.2, 2.0, 1.5, 0.5]);
    let (id2, wt2) = probit_write_k10_ref(&sk, &pk2, lg2, 1.0, 2.0, None);
    let (id2t, wt2t) = probit_write_k10_ref(&sk, &pk2, lg2, 1.0, 2.0, Some(1.0));
    assert_eq!((id2[8], id2[9], id2t[8], id2t[9]), (18, 19, 18, 19));
    assert!((wt2.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((wt2t.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(wt2t[9] > 0.0 && wt2t[9] < wt2[9]);

    let (z_ids, z_wts) = probit_write_k10_ref(&sk, &[0.0; 10], lg0, 0.0, 2.0, None);
    assert_eq!((z_ids[8], z_ids[9]), (SENTINEL_EID, SENTINEL_EID));
    assert!(z_wts[..BASE_TOPK].iter().all(|w| *w == 0.125));
}
