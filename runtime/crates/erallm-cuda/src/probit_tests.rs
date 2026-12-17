use super::*;

fn extra(kv: &[(&str, &str)]) -> BTreeMap<String, String> {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn no_env(_: &str) -> Option<String> {
    None
}

fn parse(kv: &[(&str, &str)]) -> std::result::Result<Option<ProbitRequest>, String> {
    ProbitRequest::parse(&extra(kv), no_env)
}

fn csv(nl: usize, f: impl Fn(usize) -> f32) -> String {
    (0..nl)
        .map(|l| format!("{}", f(l)))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn probit_off_without_any_key() {
    assert_eq!(parse(&[]).unwrap(), None);
}

#[test]
fn probit_sigma_ramp_is_depth_linear_and_tau_defaults() {
    let r = parse(&[(KEY_SIGMA, "2.0")]).unwrap().unwrap();
    assert_eq!(r.tau, DEFAULT_TAU);
    let p = r.resolve(40).unwrap();
    assert_eq!(p.sigmas.len(), 40);
    assert_eq!(p.sigmas[0], 2.0 * 0.25);
    assert_eq!(p.sigmas[39], 2.0 * (0.25 + 0.75));
    assert!(p.sigmas.windows(2).all(|w| w[0] < w[1]));
    // one-layer model: l / max(1, nl - 1) = 0
    assert_eq!(r.resolve(1).unwrap().sigmas, vec![0.5]);
    let t = parse(&[(KEY_SIGMA, " 1 "), (KEY_TAU, "2.25")])
        .unwrap()
        .unwrap();
    assert_eq!(t.tau, 2.25);
}

#[test]
fn probit_sigmas_vector_valid_and_sawtooth() {
    let list = csv(40, |l| if l % 2 == 0 { 0.0 } else { 0.5 + l as f32 });
    let r = parse(&[(KEY_SIGMAS, &list)]).unwrap().unwrap();
    let p = r.resolve(40).unwrap();
    assert_eq!(p.sigmas[0], 0.0);
    assert_eq!(p.sigmas[1], 1.5);
    // the MTP layer (index nl) and anything beyond the trunk stay hard top-K
    assert_eq!(p.sigma(40).to_bits(), 0);
    assert_eq!(p.sigma(1), 1.5);
    // -0.0 is normalized to +0.0
    let z = parse(&[(KEY_SIGMAS, "-0.0,1.0")]).unwrap().unwrap();
    assert_eq!(z.resolve(2).unwrap().sigmas[0].to_bits(), 0);
}

#[test]
fn probit_rejects_malformed_and_inconsistent_options() {
    let ok40 = csv(40, |_| 1.0);
    let cases: Vec<(Vec<(&str, &str)>, &str)> = vec![
        (vec![(KEY_SIGMA, "0")], KEY_SIGMA),
        (vec![(KEY_SIGMA, "-1")], KEY_SIGMA),
        (vec![(KEY_SIGMA, "nan")], KEY_SIGMA),
        (vec![(KEY_SIGMA, "inf")], KEY_SIGMA),
        (vec![(KEY_SIGMA, "abc")], KEY_SIGMA),
        (vec![(KEY_SIGMAS, "1.0,-0.5")], "negative"),
        (vec![(KEY_SIGMAS, "1.0,NaN")], "finite"),
        (vec![(KEY_SIGMAS, "1.0,inf")], "finite"),
        (vec![(KEY_SIGMAS, "0.0,0.0")], "at least one"),
        (vec![(KEY_SIGMAS, "1.0,,2.0")], KEY_SIGMAS),
        (vec![(KEY_SIGMAS, "")], KEY_SIGMAS),
        (
            vec![(KEY_SIGMA, "1.0"), (KEY_SIGMAS, &ok40)],
            "mutually exclusive",
        ),
        (vec![(KEY_TAU, "1.5")], "requires"),
        (vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "0")], KEY_TAU),
        (vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "-2")], KEY_TAU),
        (vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "nan")], KEY_TAU),
        (vec![(KEY_SIGMA, "1.0"), (KEY_TAU, "inf")], KEY_TAU),
    ];
    for (kv, needle) in cases {
        let e = parse(&kv).expect_err(&format!("{kv:?} must be rejected"));
        assert!(e.contains(needle), "{kv:?}: '{e}' lacks '{needle}'");
    }
    // wrong vector length is caught against the checkpoint depth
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
    assert_eq!(from_env.sigma, ProbitSigma::Ramp(1.5));
    assert_eq!(from_env.tau, 2.0);
    // an explicit probit key in `extra` disables env entirely (no mixing, no process-global state)
    let from_extra = ProbitRequest::parse(&extra(&[(KEY_SIGMA, "3")]), env)
        .unwrap()
        .unwrap();
    assert_eq!(from_extra.sigma, ProbitSigma::Ramp(3.0));
    assert_eq!(from_extra.tau, DEFAULT_TAU);
    // `probit_tau` alone in `extra` still disables env and is rejected (no sigma)
    assert!(ProbitRequest::parse(&extra(&[(KEY_TAU, "2")]), env).is_err());
    // two different configs in one process
    let again = ProbitRequest::parse(&extra(&[]), |_| None).unwrap();
    assert_eq!(again, None);
    // malformed env is an error, not silently ignored
    let bad = |k: &str| (k == ENV_SIGMA).then(|| "-2".to_string());
    assert!(ProbitRequest::parse(&extra(&[]), bad).is_err());
    // env tau alone is rejected like the extra key
    let tau_only = |k: &str| (k == ENV_TAU).then(|| "1.0".to_string());
    assert!(ProbitRequest::parse(&extra(&[]), tau_only).is_err());
}

#[test]
fn probit_extra_keys_are_the_only_cuda_backend_opts() {
    let mut spec = erallm_runtime::BackendLoadSpec::new("ckpt");
    for k in EXTRA_KEYS {
        spec.extra.insert(k.to_string(), "1".to_string());
    }
    spec.reject_unknown_extra("cuda", &EXTRA_KEYS).unwrap();
    spec.extra.insert("probit_bogus".into(), "1".into());
    assert!(spec.reject_unknown_extra("cuda", &EXTRA_KEYS).is_err());
}

#[test]
fn probit_geometry_gate_is_top8_norm_topk_and_9_to_256_experts() {
    check_geometry(8, true, 256).unwrap();
    check_geometry(8, true, 9).unwrap();
    for (k, norm, ne, needle) in [
        (4usize, true, 256usize, "top-k"),
        (9, true, 256, "top-k"),
        (16, true, 256, "top-k"),
        (8, false, 256, "norm_topk_prob"),
        (8, true, 8, "experts"),
        (8, true, 257, "experts"),
    ] {
        let e = check_geometry(k, norm, ne).unwrap_err();
        assert!(e.contains(needle), "({k}, {norm}, {ne}): {e}");
    }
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
        layer(format!("{TRUNK_PREFIX}{l}."));
    }
    if mtp {
        layer(MTP_LAYER_PREFIX.to_string());
    }
    t
}

fn gate(t: &BTreeMap<String, String>, nl: usize) -> std::result::Result<(), String> {
    check_store(|k| t.contains_key(k), |k| t.get(k).cloned(), nl)
}

#[test]
fn probit_store_gate_requires_stq_moe_bf16_router_everywhere() {
    let ok = store_tensors(4, true, true, true);
    gate(&ok, 4).unwrap();
    let e = gate(&store_tensors(4, true, false, false), 4).unwrap_err();
    assert!(e.contains("not STQ"), "{e}");
    let e = gate(&store_tensors(4, false, true, false), 4).unwrap_err();
    assert!(e.contains("BF16"), "{e}");
    // missing trunk layer
    assert!(gate(&ok, 5).is_err());
    // an MTP layer with a non-BF16 router is rejected too
    let mut bad_mtp = ok;
    bad_mtp.insert(format!("{MTP_LAYER_PREFIX}mlp.gate.weight"), "U32".into());
    assert!(gate(&bad_mtp, 4).unwrap_err().contains("mtp"));
    // an MTP layer with affine experts is rejected
    let mut affine_mtp = store_tensors(4, true, true, false);
    affine_mtp.insert(format!("{MTP_LAYER_PREFIX}mlp.gate.weight"), "BF16".into());
    assert!(gate(&affine_mtp, 4).unwrap_err().contains("not STQ"));
    // no MTP at all is fine
    gate(&store_tensors(4, true, true, false), 4).unwrap();
}

/// Board R4 canonical fixtures: `delta / sigma in {0, 1, 1.5}` -> `q = 0.5 * (1 + erf(u / 2))`.
const FIXTURES: [(f32, f64); 3] = [
    (0.0, 0.5),
    (1.0, 0.760_249_938_906_523_3),
    (1.5, 0.855_577_816_826_757_6),
];

#[test]
fn probit_q_matches_canonical_fixtures() {
    for (u, want) in FIXTURES {
        for sigma in [1.0f32, 0.025, 0.5, 3.0] {
            let q = probit_q(u * sigma, sigma);
            // A&S 7.1.26: |erf error| <= 1.5e-7 -> |q error| <= 7.5e-8, plus f32 rounding.
            assert!(
                (f64::from(q) - want).abs() <= 2.5e-7,
                "u={u} sigma={sigma}: q={q} want {want}"
            );
        }
    }
    assert_eq!(probit_q(0.0, 1.0), 0.5);
    // q is monotone in delta over the band
    let qs: Vec<f32> = (0..=15).map(|i| probit_q(i as f32 * 0.1, 1.0)).collect();
    assert!(qs.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn probit_erf_constants_are_the_metal_cuda_decimal_literals() {
    // The Rust host reference uses the shortest f32 literals; they must be the same f32 values as the decimal
    // literals of the CUDA / Metal `stq_probit_erf_pos` (so all three compute the same `q`).
    let header = include_str!("../csrc/src/probit_router.cuh");
    for (lit, val) in [
        ("0.3275911f", 0.327_591_1f32),
        ("1.061405429f", 1.061_405_4f32),
        ("1.453152027f", 1.453_152_1f32),
        ("1.421413741f", 1.421_413_8f32),
        ("0.284496736f", 0.284_496_72f32),
        ("0.254829592f", 0.254_829_6f32),
    ] {
        assert_eq!(header.matches(lit).count(), 1, "{lit} must appear once");
        let parsed: f32 = lit.trim_end_matches('f').parse().unwrap();
        assert_eq!(parsed.to_bits(), val.to_bits(), "{lit}");
    }
    assert!(header.contains("return 1.0f - poly * expf(-x * x);"));
    assert!(header.contains("0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)))"));
    assert!(header.contains("constexpr int32_t SENTINEL_EID = -1;"));
    assert_eq!(SENTINEL_EID, -1);
    assert!(header.contains("if (sigma_l > 0.0f && delta < tau * sigma_l)"));
}

#[test]
fn probit_kernels_are_launched_only_behind_probit_on() {
    // OFF keeps the hard kernels with their original arguments; the probit launchers live in one dispatch unit.
    let disp = include_str!("../csrc/src/cuda_engine_probit.cu");
    assert_eq!(disp.matches("if (!probit_on) {").count(), 3);
    assert!(disp.contains("q4dec::launch_router_gemv_topk_shared_m("));
    assert!(disp.contains("q4pre::launch_moe_prefill_router_topk("));
    assert!(
        disp.contains("q4pre::launch_moe_prefill_sum_shared(y_slots, sh_g, sd, out, T, topk, d")
    );
    for src in [
        include_str!("../csrc/src/cuda_engine_decode.cu"),
        include_str!("../csrc/src/cuda_engine_verify.cu"),
        include_str!("../csrc/src/cuda_engine_prefill_layer.cu"),
    ] {
        assert!(
            !src.contains("_probit"),
            "engine call sites go through the dispatcher"
        );
        assert!(!src.contains("launch_router_gemv_topk_shared("));
        assert!(!src.contains("q4pre::launch_moe_prefill_router_topk("));
        assert!(!src.contains("q4pre::launch_moe_prefill_sum_shared("));
    }
    let units = include_str!("../csrc/build_static.sh");
    assert!(units.contains("    probit_router_kernels\n"));
    assert!(units.contains("    cuda_engine_probit\n"));
}
