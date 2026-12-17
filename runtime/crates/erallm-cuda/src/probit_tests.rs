use std::collections::BTreeMap;

use super::*;

#[test]
fn probit_reexports_support_per_call_env_and_extra_lookup() {
    let env = |k: &str| match k {
        ENV_SIGMA => Some("1.5".to_string()),
        ENV_TAU => Some("2.0".to_string()),
        _ => None,
    };
    let from_env = ProbitRequest::parse(&BTreeMap::new(), env)
        .unwrap()
        .unwrap();
    assert_eq!(
        (from_env.sigma, from_env.tau),
        (ProbitSigma::Ramp(1.5), 2.0)
    );
    let extra = BTreeMap::from([(KEY_SIGMA.to_string(), "2.0".to_string())]);
    let cfg = ProbitRequest::parse(&extra, env)
        .unwrap()
        .unwrap()
        .resolve(2)
        .unwrap();
    assert_eq!(
        (cfg.tau, cfg.sigma(0), cfg.sigma(1)),
        (DEFAULT_TAU, 0.5, 2.0)
    );
    assert_eq!(cfg.sigma(2).to_bits(), 0);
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
    // lone grouped MTP trellis without BF16 gate is probed by CUDA (unlike Metal) and rejected
    let mut grouped_only_mtp = store_tensors(4, true, true, false);
    grouped_only_mtp.insert(
        format!("{MTP_LAYER_PREFIX}mlp.switch_mlp.gate_proj.g0.trellis"),
        "U16".into(),
    );
    assert!(gate(&grouped_only_mtp, 4).unwrap_err().contains("BF16"));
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
