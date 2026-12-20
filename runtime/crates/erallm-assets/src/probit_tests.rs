use super::*;

fn extra(kv: &[(&str, &str)]) -> BTreeMap<String, String> {
    kv.iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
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
fn probit_off_and_depth_ramp_and_tau_default() {
    assert_eq!(parse(&[]).unwrap(), None);
    let r = parse(&[(KEY_SIGMA, "2.0")]).unwrap().unwrap();
    assert_eq!(
        (r.tau, r.mode, r.taper_lo),
        (DEFAULT_TAU, ProbitMode::Ref, None)
    );
    let p = r.resolve(40).unwrap();
    assert_eq!(p.sigmas.len(), 40);
    assert_eq!(p.sigmas[0], 2.0 * 0.25);
    assert_eq!(p.sigmas[39], 2.0 * (0.25 + 0.75));
    assert!(p.sigmas.windows(2).all(|w| w[0] < w[1]));
    assert_eq!((p.mode, p.taper_lo), (ProbitMode::Ref, None));
    // one-layer model: l / max(1, nl - 1) = 0
    assert_eq!(r.resolve(1).unwrap().sigmas, vec![0.5]);
    assert!(r.resolve(0).unwrap().sigmas.is_empty());
    let t = parse(&[(KEY_SIGMA, " 1 "), (KEY_TAU, "2.25")])
        .unwrap()
        .unwrap();
    assert_eq!(t.tau, 2.25);
}

#[test]
fn probit_mode_and_taper_lo_parsing_and_env_fallback() {
    let r = parse(&[
        (KEY_SIGMA, "1.0"),
        (KEY_TAU, "2.0"),
        (KEY_MODE, " cheap "),
        (KEY_TAPER_LO, "1.0"),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(
        (r.tau, r.mode, r.taper_lo),
        (2.0, ProbitMode::Cheap, Some(1.0))
    );
    let resolved = r.resolve(4).unwrap();
    assert_eq!(
        (resolved.mode, resolved.taper_lo),
        (ProbitMode::Cheap, Some(1.0))
    );

    // taper_lo == 0.0 and -0.0 normalize to +0.0 and are accepted when tau > 0.
    let zero_taper = parse(&[(KEY_SIGMA, "1.0"), (KEY_TAPER_LO, "-0.0")])
        .unwrap()
        .unwrap();
    assert_eq!(zero_taper.taper_lo.unwrap().to_bits(), 0);
    let explicit_ref = parse(&[(KEY_SIGMA, "1.0"), (KEY_MODE, "ref")])
        .unwrap()
        .unwrap();
    assert_eq!(explicit_ref.mode, ProbitMode::Ref);

    // Env fallback parses mode and taper_lo cleanly.
    let env = |k: &str| match k {
        ENV_SIGMA => Some("1.2".to_string()),
        ENV_TAU => Some("2.0".to_string()),
        ENV_MODE => Some("cheap".to_string()),
        ENV_TAPER_LO => Some("0.75".to_string()),
        _ => None,
    };
    let from_env = ProbitRequest::parse(&extra(&[]), env).unwrap().unwrap();
    assert_eq!(
        (
            from_env.sigma,
            from_env.tau,
            from_env.mode,
            from_env.taper_lo
        ),
        (ProbitSigma::Ramp(1.2), 2.0, ProbitMode::Cheap, Some(0.75))
    );
    // Any probit key in `extra` suppresses all env probit keys (all-or-nothing).
    let only_extra = ProbitRequest::parse(&extra(&[(KEY_SIGMA, "1.0")]), env)
        .unwrap()
        .unwrap();
    assert_eq!(
        (only_extra.tau, only_extra.mode, only_extra.taper_lo),
        (DEFAULT_TAU, ProbitMode::Ref, None)
    );
    // Mode or taper_lo alone in `extra` still suppresses env and fails cleanly.
    assert!(ProbitRequest::parse(&extra(&[(KEY_MODE, "cheap")]), env).is_err());
    assert!(ProbitRequest::parse(&extra(&[(KEY_TAPER_LO, "0.5")]), env).is_err());

    // Stats env parser: unset / "" / "0" -> false, "1" -> true, anything else -> Err.
    assert!(!parse_stats_env(None).unwrap());
    assert!(!parse_stats_env(Some("")).unwrap());
    assert!(!parse_stats_env(Some(" 0 ")).unwrap());
    assert!(parse_stats_env(Some("1")).unwrap());
    assert!(parse_stats_env(Some(" 1 ")).unwrap());
    assert!(parse_stats_env(Some("2")).is_err());
    assert!(parse_stats_env(Some("true")).is_err());
}

#[test]
fn probit_sigmas_vector_sawtooth_and_signed_zero() {
    let list = csv(40, |l| if l % 2 == 0 { 0.0 } else { 0.5 + l as f32 });
    let p = parse(&[(KEY_SIGMAS, &list)])
        .unwrap()
        .unwrap()
        .resolve(40)
        .unwrap();
    assert_eq!(
        (p.sigmas[0], p.sigmas[1], p.sigmas.len() * 4),
        (0.0, 1.5, 160)
    );
    // MTP layer (index nl) and beyond stay hard top-K (+0.0)
    assert_eq!((p.sigma(40).to_bits(), p.sigma_bits(40)), (0, 0));
    assert_eq!((p.sigma(1), p.sigma_bits(1)), (1.5, 1.5f32.to_bits()));
    let z = parse(&[(KEY_SIGMAS, "-0.0,1.0")])
        .unwrap()
        .unwrap()
        .resolve(2)
        .unwrap();
    assert_eq!(z.sigma_bits(0), 0);
}

#[test]
fn probit_rejects_malformed_and_inconsistent_options() {
    const CASES: &[(&[(&str, &str)], &str)] = &[
        (&[(KEY_SIGMA, "0")], KEY_SIGMA),
        (&[(KEY_SIGMA, "-1")], KEY_SIGMA),
        (&[(KEY_SIGMA, "nan")], "not finite"),
        (&[(KEY_SIGMA, "inf")], "not finite"),
        (&[(KEY_SIGMA, "abc")], "not a number"),
        (&[(KEY_SIGMA, "")], "not a number"),
        (&[(KEY_SIGMAS, "1.0,-0.5")], "negative"),
        (&[(KEY_SIGMAS, "1.0,NaN")], "not finite"),
        (&[(KEY_SIGMAS, "1.0,inf")], "not finite"),
        (&[(KEY_SIGMAS, "1.0,-inf")], "not finite"),
        (&[(KEY_SIGMAS, "0.0,0.0")], "at least one"),
        (&[(KEY_SIGMAS, "-0.0,0.0")], "at least one"),
        (&[(KEY_SIGMAS, "1.0,,2.0")], "not a number"),
        (&[(KEY_SIGMAS, "")], "not a number"),
        (&[(KEY_TAU, "1.5")], "requires"),
        (&[(KEY_MODE, "cheap")], "requires"),
        (&[(KEY_TAPER_LO, "0.5")], "requires"),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "0")], KEY_TAU),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "-2")], KEY_TAU),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "nan")], "not finite"),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "inf")], "not finite"),
        (&[(KEY_SIGMA, "1.0"), (KEY_MODE, "fast")], "unknown mode"),
        (&[(KEY_SIGMA, "1.0"), (KEY_MODE, "REF")], "unknown mode"),
        (&[(KEY_SIGMA, "1.0"), (KEY_MODE, "")], "unknown mode"),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAPER_LO, "-0.1")], KEY_TAPER_LO),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAPER_LO, "nan")], "not finite"),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAPER_LO, "inf")], "not finite"),
        (&[(KEY_SIGMA, "1.0"), (KEY_TAPER_LO, "abc")], "not a number"),
        (
            &[(KEY_SIGMA, "1.0"), (KEY_TAU, "1.5"), (KEY_TAPER_LO, "1.5")],
            "must be <",
        ),
        (
            &[(KEY_SIGMA, "1.0"), (KEY_TAU, "1.5"), (KEY_TAPER_LO, "2.0")],
            "must be <",
        ),
    ];
    for &(kv, needle) in CASES {
        let e = parse(kv).unwrap_err();
        assert!(e.contains(needle), "{kv:?}: '{e}' lacks '{needle}'");
    }
    let ok40 = csv(40, |_| 1.0);
    let e = parse(&[(KEY_SIGMA, "1.0"), (KEY_SIGMAS, &ok40)]).unwrap_err();
    assert!(e.contains("mutually exclusive"), "{e}");
    for n in [39usize, 41] {
        let r = parse(&[(KEY_SIGMAS, &csv(n, |_| 1.0))]).unwrap().unwrap();
        let e = r.resolve(40).unwrap_err();
        assert!(e.contains("expected one per layer (40)"), "{e}");
    }
}

#[test]
fn probit_env_fallback_is_per_call_and_only_without_extra_keys() {
    let env = |k: &str| match k {
        ENV_SIGMA => Some("1.5".to_string()),
        ENV_TAU => Some("2.0".to_string()),
        ENV_SIGMAS => Some("  ".to_string()), // blank == unset
        _ => None,
    };
    let from_env = ProbitRequest::parse(&extra(&[]), env).unwrap().unwrap();
    assert_eq!(
        (
            from_env.sigma,
            from_env.tau,
            from_env.mode,
            from_env.taper_lo
        ),
        (ProbitSigma::Ramp(1.5), 2.0, ProbitMode::Ref, None)
    );
    // Any explicit probit key in `extra` disables env entirely (never even called).
    let from_extra = ProbitRequest::parse(&extra(&[(KEY_SIGMA, "3")]), |_| {
        panic!("env must not be read when extra carries a probit key")
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (from_extra.sigma, from_extra.tau),
        (ProbitSigma::Ramp(3.0), DEFAULT_TAU)
    );
    // `probit_tau` alone in `extra` still disables env and is rejected.
    assert!(ProbitRequest::parse(&extra(&[(KEY_TAU, "2")]), env).is_err());
    // Blank `extra` key is still an error, never falls through to env.
    assert!(ProbitRequest::parse(&extra(&[(KEY_SIGMA, "")]), env).is_err());
    // Unrelated `extra` key still allows env fallback; subsequent call can disable probit.
    assert!(ProbitRequest::parse(&extra(&[("other", "1")]), env)
        .unwrap()
        .is_some());
    assert_eq!(ProbitRequest::parse(&extra(&[]), |_| None).unwrap(), None);
    assert!(ProbitRequest::parse(&extra(&[]), |k| (k == ENV_SIGMA).then(|| "-2".into())).is_err());
    assert!(ProbitRequest::parse(&extra(&[]), |k| (k == ENV_TAU).then(|| "1.0".into())).is_err());
}

fn valid_trunk(nl: usize) -> BTreeMap<String, String> {
    let mut t = BTreeMap::new();
    for l in 0..nl {
        let p = format!("{TRUNK_LAYER_PREFIX}{l}.");
        t.insert(
            format!("{p}{}", STQ_MOE_GATE_TRELLIS_SUFFIXES[0]),
            "U16".into(),
        );
        t.insert(format!("{p}{ROUTER_GATE_WEIGHT_SUFFIX}"), "BF16".into());
    }
    t
}

type TensorEntry = (&'static str, &'static str);

struct MtpStoreCase {
    name: &'static str,
    mtp_entries: &'static [TensorEntry],
    want_present: bool,
    want_stq: bool,
    want_err: Option<&'static str>,
}

const MTP_STORE_CASES: &[MtpStoreCase] = &[
    MtpStoreCase {
        name: "absent_mtp",
        mtp_entries: &[],
        want_present: false,
        want_stq: false,
        want_err: None,
    },
    MtpStoreCase {
        name: "unrelated_mtp_tensor",
        mtp_entries: &[("self_attn.q_proj.trellis", "U16")],
        want_present: false,
        want_stq: false,
        want_err: None,
    },
    MtpStoreCase {
        name: "grouped_mtp_bf16_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "BF16"),
        ],
        want_present: true,
        want_stq: true,
        want_err: None,
    },
    MtpStoreCase {
        name: "grouped_mtp_missing_router",
        mtp_entries: &[("mlp.switch_mlp.gate_proj.g0.trellis", "U16")],
        want_present: true,
        want_stq: true,
        want_err: Some("BF16"),
    },
    MtpStoreCase {
        name: "grouped_mtp_u32_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "U32"),
        ],
        want_present: true,
        want_stq: true,
        want_err: Some("BF16"),
    },
    MtpStoreCase {
        name: "grouped_mtp_f16_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
            ("mlp.gate.weight", "F16"),
        ],
        want_present: true,
        want_stq: true,
        want_err: Some("BF16"),
    },
    MtpStoreCase {
        name: "bare_mtp_bf16_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.trellis", "U16"),
            ("mlp.gate.weight", "BF16"),
        ],
        want_present: true,
        want_stq: true,
        want_err: None,
    },
    MtpStoreCase {
        name: "bare_mtp_missing_router",
        mtp_entries: &[("mlp.switch_mlp.gate_proj.trellis", "U16")],
        want_present: true,
        want_stq: true,
        want_err: Some("BF16"),
    },
    MtpStoreCase {
        name: "bare_mtp_u32_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.trellis", "U16"),
            ("mlp.gate.weight", "U32"),
        ],
        want_present: true,
        want_stq: true,
        want_err: Some("BF16"),
    },
    MtpStoreCase {
        name: "router_only_no_stq",
        mtp_entries: &[("mlp.gate.weight", "BF16")],
        want_present: true,
        want_stq: false,
        want_err: Some("not STQ"),
    },
    MtpStoreCase {
        name: "affine_mtp_bf16_router",
        mtp_entries: &[
            ("mlp.switch_mlp.gate_proj.weight", "U32"),
            ("mlp.gate.weight", "BF16"),
        ],
        want_present: true,
        want_stq: false,
        want_err: Some("not STQ"),
    },
];

#[test]
fn probit_mtp_presence_and_store_gate_table() {
    for &MtpStoreCase {
        name,
        mtp_entries,
        want_present,
        want_stq,
        want_err,
    } in MTP_STORE_CASES
    {
        let mut t = valid_trunk(2);
        for &(suffix, dtype) in mtp_entries {
            t.insert(format!("{MTP_LAYER_PREFIX}{suffix}"), dtype.into());
        }
        assert_eq!(
            has_mtp_probit_layer(MTP_LAYER_PREFIX, |k| t.contains_key(k)),
            want_present,
            "{name}: presence mismatch"
        );
        assert_eq!(
            has_stq_moe_experts(MTP_LAYER_PREFIX, |k| t.contains_key(k)),
            want_stq,
            "{name}: stq expert mismatch"
        );
        let res = check_stq_moe_store(
            |k| t.contains_key(k),
            |k| t.get(k).cloned(),
            TRUNK_LAYER_PREFIX,
            MTP_LAYER_PREFIX,
            2,
        );
        match want_err {
            None => assert_eq!(res, Ok(()), "{name}: expected Ok"),
            Some(needle) => {
                let err = res.expect_err(name);
                assert!(
                    err.contains("mtp") && err.contains(needle),
                    "{name}: '{err}' lacks 'mtp' and '{needle}'"
                );
            }
        }
    }
    // Every individual MTP presence suffix triggers detection.
    for suffix in MTP_PRESENCE_SUFFIXES {
        let key = format!("{MTP_LAYER_PREFIX}{suffix}");
        assert!(has_mtp_probit_layer(MTP_LAYER_PREFIX, |k| k == key));
    }
    // Trunk failures still fire before optional MTP.
    let mut no_stq_trunk = valid_trunk(2);
    no_stq_trunk.remove(&format!(
        "{TRUNK_LAYER_PREFIX}1.{}",
        STQ_MOE_GATE_TRELLIS_SUFFIXES[0]
    ));
    let err = check_stq_moe_store(
        |k| no_stq_trunk.contains_key(k),
        |k| no_stq_trunk.get(k).cloned(),
        TRUNK_LAYER_PREFIX,
        MTP_LAYER_PREFIX,
        2,
    )
    .unwrap_err();
    assert!(err.contains("not STQ"), "{err}");
}

#[test]
fn probit_math_helpers_and_boundary_vectors() {
    for (lit, val) in ERF_POS_AS_LITERALS {
        let parsed: f32 = lit.trim_end_matches('f').parse().unwrap();
        assert_eq!(parsed.to_bits(), val.to_bits(), "{lit}");
    }
    for (u, want) in [
        (0.0f32, 0.5f64),
        (1.0, 0.760_249_938_906_523_3),
        (1.5, 0.855_577_816_826_757_6),
    ] {
        let q = probit_q(u * 0.5, 0.5);
        assert!((f64::from(q) - want).abs() <= 2.5e-7, "u={u}: q={q}");
    }
    assert_eq!(probit_q(0.0, 1.0), 0.5);
    assert_eq!(probit_q(9.0, 1.0), 1.0);

    let just_below_tau = f32::from_bits(1.5f32.to_bits() - 1);
    for (delta, sigma, tau, want) in [
        (0.0f32, 1.0f32, 1.5f32, true),
        (just_below_tau, 1.0, 1.5, true),
        (1.5, 1.0, 1.5, false),
        (1.5, 0.5, 3.0, false),
        (2.0, 1.0, 1.5, false),
        (0.0, 0.0, 1.5, false),
        (0.0, -0.0, 1.5, false),
        (0.5, 0.0, 1.5, false),
        (0.0, -1.0, 1.5, false),
    ] {
        assert_eq!(
            is_in_band(delta, sigma, tau),
            want,
            "delta={delta} sigma={sigma} tau={tau}"
        );
    }

    // Tie (delta == 0, q == 0.5): equal probabilities in slots 7 and 8 split symmetrically.
    let tie_pk = [0.25, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05];
    let tie_smk: f32 = tie_pk[..BASE_TOPK].iter().copied().sum();
    let tie_w = blend_in_band_f32(&tie_pk, tie_smk, 0.0, 1.0);
    assert_eq!(tie_w[7].to_bits(), tie_w[8].to_bits());
    assert!((tie_w.iter().sum::<f32>() - 1.0).abs() <= 1e-6);

    // Exact BF16 half-ULP tie (2^-134) remains strictly positive in unrounded f32.
    let mut sub_pk = [0.0f32; BASE_TOPK + 1];
    sub_pk[0] = 1.0;
    sub_pk[7] = f32::from_bits(0x0001_0000);
    sub_pk[8] = f32::from_bits(0x0001_0000);
    let sub_w = blend_in_band_f32(&sub_pk, 1.0, 0.0, 1.0);
    assert_eq!(sub_w[8].to_bits(), 0x0000_8000);
    assert_eq!(crate::f32_to_bf16_u16(sub_w[8]), 0);

    // Saturated q == 1.0 and zero pk[8] both yield exact 0.0 in slot 8.
    let sat_w = blend_in_band_f32(&tie_pk, tie_smk, 9.0, 1.0);
    assert_eq!(sat_w[8].to_bits(), 0);
    let mut zero_p9 = tie_pk;
    zero_p9[8] = 0.0;
    assert_eq!(
        blend_in_band_f32(&zero_p9, tie_smk, 0.5, 1.0)[8].to_bits(),
        0
    );
}

#[test]
fn probit_cheap_and_c1_taper_reference_fixtures() {
    // Canonical 3-logit toy fixture z = (2.0, 1.0, 0.5), sigma = 1.0 (delta = 0.5, u = 0.5),
    // mapped to K = 8 with 7 equal leaders at logit 2.0, slot 7 at 1.0, slot 8 at 0.5.
    let logits_f64 = [2.0f64, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.5];
    let ex: [f64; 9] = std::array::from_fn(|i| (logits_f64[i] - 2.0).exp());
    let z_tot: f64 = ex.iter().sum();
    let pk_f64: [f64; 9] = std::array::from_fn(|i| ex[i] / z_tot);
    let pk: [f32; 9] = std::array::from_fn(|i| pk_f64[i] as f32);
    let smk_f64: f64 = pk_f64[..BASE_TOPK].iter().sum();
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();

    // (a) mode=ref, taper_lo=None is bit-identical to v0.1.5 `blend_in_band_f32`.
    let w_v015 = blend_in_band_f32(&pk, smk, 0.5, 1.0);
    let w_ref = blend_in_band_with_f32(&pk, smk, 0.5, 1.0, 2.0, ProbitMode::Ref, None);
    for k in 0..=BASE_TOPK {
        assert_eq!(w_ref[k].to_bits(), w_v015[k].to_bits(), "slot {k}");
    }

    // (b) mode=cheap leaves top-(K-1) baseline weights untouched, splits w_K^(0), sums to 1.
    let q_05 = f64::from(probit_q(0.5, 1.0));
    let w_cheap = blend_in_band_with_f32(&pk, smk, 0.5, 1.0, 2.0, ProbitMode::Cheap, None);
    assert!((w_cheap.iter().sum::<f32>() - 1.0).abs() <= 1e-6);
    for i in 0..(BASE_TOPK - 1) {
        let base_i = pk_f64[i] / smk_f64;
        assert!(
            (f64::from(w_cheap[i]) - base_i).abs() <= 2e-7,
            "cheap slot {i}: got {} want {base_i}",
            w_cheap[i]
        );
    }
    let base_k = pk_f64[BASE_TOPK - 1] / smk_f64;
    assert!((f64::from(w_cheap[7]) - q_05 * base_k).abs() <= 2e-7);
    assert!((f64::from(w_cheap[8]) - (1.0 - q_05) * base_k).abs() <= 2e-7);
    // Single-denominator mass conservation: w_cheap[7] + w_cheap[8] == w_K^(0).
    assert!((f64::from(w_cheap[7] + w_cheap[8]) - base_k).abs() <= 2e-7);

    // Exact 3-logit (K = 2) toy numbers: z = (2.0, 1.0, 0.5), sigma = 1.0.
    let za3 = 1.0 + (-1.0f64).exp();
    let w0_base = 1.0 / za3;
    let w1_base = (-1.0f64).exp() / za3;
    let (w0_c, w1_c, w2_c) = (w0_base, q_05 * w1_base, (1.0 - q_05) * w1_base);
    assert!(((w0_c + w1_c + w2_c) - 1.0).abs() <= 1e-15);

    // (c) C^1 cubic Hermite cutoff taper with taper_lo = 1.0, tau = 2.0, sigma = 1.0:
    let (sigma, tau0, tau) = (1.0f32, 1.0f32, 2.0f32);
    // Below or at tau_0: bit-identical to untapered q_raw.
    for u in [0.0f32, 0.5, 0.999, 1.0] {
        assert_eq!(
            probit_q_tapered(u * sigma, sigma, tau, Some(tau0)).to_bits(),
            probit_q(u * sigma, sigma).to_bits(),
            "u={u}"
        );
    }
    // Midpoint u = 1.5 -> t = 0.5, h = 0.5 -> q = 0.5 * (1 + q_raw(1.5)).
    let q_mid = probit_q_tapered(1.5, sigma, tau, Some(tau0));
    let q_mid_want = 0.5 * (1.0 + 0.855_577_816_826_757_6);
    assert!(
        (f64::from(q_mid) - q_mid_want).abs() <= 2.5e-7,
        "q_mid={q_mid}"
    );
    // C^1 continuity of derivative at tau_0 = 1.0.
    let eps = 1e-3f32;
    let dq_left = (probit_q_tapered(tau0, sigma, tau, Some(tau0))
        - probit_q_tapered(tau0 - eps, sigma, tau, Some(tau0)))
        / eps;
    let dq_right = (probit_q_tapered(tau0 + eps, sigma, tau, Some(tau0))
        - probit_q_tapered(tau0, sigma, tau, Some(tau0)))
        / eps;
    assert!(
        (dq_left - dq_right).abs() < 1e-3,
        "C1 break at tau0: left={dq_left} right={dq_right}"
    );
    // Continuity to 1.0 and zero derivative at tau = 2.0.
    assert_eq!(probit_q_tapered(tau, sigma, tau, Some(tau0)), 1.0);
    assert_eq!(probit_q_tapered(tau + 0.5, sigma, tau, Some(tau0)), 1.0);
    let dq_tau = (1.0f32 - probit_q_tapered(tau - eps, sigma, tau, Some(tau0))) / eps;
    assert!(dq_tau.abs() < 1e-3, "non-zero derivative at tau: {dq_tau}");
    // Monotone non-decreasing across [0, tau] and tapered cheap weights sum to 1.
    let qs: Vec<f32> = (0..=40)
        .map(|i| probit_q_tapered(i as f32 * 0.05, sigma, tau, Some(tau0)))
        .collect();
    assert!(qs.windows(2).all(|w| w[0] <= w[1]));
    let w_ct = blend_in_band_with_f32(&pk, smk, 1.5, sigma, tau, ProbitMode::Cheap, Some(tau0));
    assert!((w_ct.iter().sum::<f32>() - 1.0).abs() <= 1e-6);
    assert!((f64::from(w_ct[8]) - (1.0 - q_mid_want) * base_k).abs() <= 2e-7);

    // (d) Dispatch telemetry formatting and metadata.
    let st = ProbitDispatchStats {
        extra_dispatches: 15,
        total_token_layers: 100,
    };
    assert!((st.k_eff() - 8.15).abs() < 1e-12);
    let line = st.format_stderr_line("metal", "reset");
    assert!(line.contains("\"extra_dispatches\":15"));
    assert!(line.contains("\"total_token_layers\":100"));
    assert!(line.contains("\"k_eff\":8.150000"));
    let cfg = parse(&[
        (KEY_SIGMA, "1.0"),
        (KEY_TAU, "2.0"),
        (KEY_MODE, "cheap"),
        (KEY_TAPER_LO, "1.0"),
    ])
    .unwrap()
    .unwrap()
    .resolve(2)
    .unwrap();
    let mut meta = BTreeMap::new();
    st.insert_metadata(&cfg, &mut meta);
    assert_eq!(meta.get("probit_mode").map(String::as_str), Some("cheap"));
    assert_eq!(meta.get("probit_taper_lo").map(String::as_str), Some("1"));
    assert_eq!(
        meta.get("probit_extra_dispatches").map(String::as_str),
        Some("15")
    );
    assert_eq!(
        meta.get("probit_total_token_layers").map(String::as_str),
        Some("100")
    );
    assert_eq!(
        meta.get("probit_k_eff").map(String::as_str),
        Some("8.150000")
    );
}

#[test]
fn probit_k10_mode_table_and_blend_invariants() {
    assert_eq!(ProbitMode::Ref.extra_slots(), 1);
    assert_eq!(ProbitMode::Cheap.extra_slots(), 1);
    assert_eq!(ProbitMode::K10.extra_slots(), 2);
    assert_eq!(
        (ProbitMode::K10.as_str(), ProbitMode::K10.tag()),
        ("k10", 2u8)
    );
    assert_eq!(ProbitMode::parse(" k10 ").unwrap(), ProbitMode::K10);
    let err = ProbitMode::parse("bogus").unwrap_err();
    assert!(err.contains("'ref', 'cheap', or 'k10'"), "{err}");

    let cfg_ref = parse(&[(KEY_SIGMA, "1.0")])
        .unwrap()
        .unwrap()
        .resolve(2)
        .unwrap();
    let cfg_k10 = parse(&[(KEY_SIGMA, "1.0"), (KEY_MODE, "k10"), (KEY_TAU, "2.0")])
        .unwrap()
        .unwrap()
        .resolve(2)
        .unwrap();
    assert_eq!((cfg_ref.extra_slots(), cfg_ref.runtime_topk()), (1, 9));
    assert_eq!((cfg_k10.extra_slots(), cfg_k10.runtime_topk()), (2, 10));

    // ZCA-whitened 32-pt antithetic table has Cov = (1/16) sum_{m=0..16} u_m u_m^T == I_4.
    for i in 0..4 {
        for j in 0..4 {
            let cov: f64 = PROBIT_K10_U_QMC4_HALF
                .iter()
                .map(|r| f64::from(r[i]) * f64::from(r[j]))
                .sum::<f64>()
                / 16.0;
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((cov - want).abs() < 1e-5, "cov[{i},{j}]={cov}");
        }
    }

    // Helper: construct normalized full softmax pk[0..10] from 10 logits.
    let mk_pk = |z: [f32; 10]| -> ([f32; 10], f32, [f32; 4]) {
        let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: [f32; 10] = std::array::from_fn(|i| (z[i] - mx).exp());
        let tot: f32 = ex.iter().sum();
        let pk: [f32; 10] = std::array::from_fn(|i| ex[i] / tot);
        let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
        (pk, smk, [z[6], z[7], z[8], z[9]])
    };

    // Branch 0: sigma == 0 or d9 >= tau * sigma -> exact hard top-8, slots 8 and 9 are 0.
    let (pk0, smk0, lg0) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.5, 2.0, 0.0, -0.5]);
    let w_b0 = blend_k10_f32(&pk0, smk0, lg0, 1.0, 2.0, None);
    let w_s0 = blend_k10_f32(&pk0, smk0, lg0, 0.0, 2.0, None);
    for w in [w_b0, w_s0] {
        for k in 0..BASE_TOPK {
            assert_eq!(w[k].to_bits(), (pk0[k] / smk0).to_bits());
        }
        assert_eq!((w[8].to_bits(), w[9].to_bits()), (0, 0));
    }

    // Branch 1: d9 < tau * sigma && d10 >= tau * sigma -> bit-exact Ref k9, slot 9 == 0.
    let (pk1, smk1, lg1) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.4, 2.0, 1.3, -0.2]);
    let pk1_9: [f32; 9] = std::array::from_fn(|i| pk1[i]);
    for tl in [None, Some(1.0)] {
        let w_k10 = blend_k10_f32(&pk1, smk1, lg1, 1.0, 2.0, tl);
        let w_ref = blend_in_band_with_f32(&pk1_9, smk1, 0.7, 1.0, 2.0, ProbitMode::Ref, tl);
        for k in 0..9 {
            assert_eq!(w_k10[k].to_bits(), w_ref[k].to_bits(), "b1 slot {k}");
        }
        assert_eq!(w_k10[9].to_bits(), 0);
    }

    // Branch 2: double-boundary QMC (exact tie + general) sums to 1 with live slots 8 & 9.
    let (pk2, smk2, lg2) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.1, 2.0, 1.85, 1.6]);
    let w_b2 = blend_k10_f32(&pk2, smk2, lg2, 1.0, 2.0, None);
    assert!((w_b2.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(w_b2[8] > 0.0 && w_b2[9] > 0.0);

    // Optional C^1 Hermite taper in Branch 2:
    // - u10 <= taper_lo is bit-identical to untapered;
    // - u10 in (taper_lo, tau) smoothly interpolates w_k10 -> w_k9, sums to 1, and hits w_k9 at u10 = tau.
    let w_t_below = blend_k10_f32(&pk2, smk2, lg2, 1.0, 2.0, Some(1.0));
    for k in 0..10 {
        assert_eq!(w_t_below[k].to_bits(), w_b2[k].to_bits(), "below lo {k}");
    }
    let (pk_t, smk_t, lg_t) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.2, 2.0, 1.5, 0.5]);
    let w_ut = blend_k10_f32(&pk_t, smk_t, lg_t, 1.0, 2.0, None);
    let w_tp = blend_k10_f32(&pk_t, smk_t, lg_t, 1.0, 2.0, Some(1.0));
    assert!((w_tp.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(w_tp[9] > 0.0 && w_tp[9] < w_ut[9]);
    // Continuity at u10 = tau = 2.0: just below tau matches Branch 1 within O(eps^2).
    let (pk_e, smk_e, lg_e) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.2, 2.0, 1.5, 0.001]);
    let (pk_c, smk_c, lg_c) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.2, 2.0, 1.5, 0.0]);
    let w_near = blend_k10_f32(&pk_e, smk_e, lg_e, 1.0, 2.0, Some(1.0));
    let w_cut = blend_k10_f32(&pk_c, smk_c, lg_c, 1.0, 2.0, Some(1.0));
    assert!(w_near[9] < 1e-5 && w_cut[9] == 0.0);
    for k in 0..9 {
        assert!((w_near[k] - w_cut[k]).abs() < 1e-4, "continuity slot {k}");
    }

    // Dispatch stats support 0..2 extra experts per token-layer -> k_eff in [8.0, 10.0].
    let st = ProbitDispatchStats {
        extra_dispatches: 145,
        total_token_layers: 100,
    };
    assert!((st.k_eff() - 9.45).abs() < 1e-12);
    let mut meta = BTreeMap::new();
    st.insert_metadata(&cfg_k10, &mut meta);
    assert_eq!(meta.get("probit_mode").map(String::as_str), Some("k10"));
    assert_eq!(
        meta.get("probit_k_eff").map(String::as_str),
        Some("9.450000")
    );
}
