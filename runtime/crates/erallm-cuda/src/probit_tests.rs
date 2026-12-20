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
    // grouped MTP trellis without a BF16 gate is probed (matching Metal) and rejected
    let mut grouped_only_mtp = store_tensors(4, true, true, false);
    grouped_only_mtp.insert(
        format!("{MTP_LAYER_PREFIX}mlp.switch_mlp.gate_proj.g0.trellis"),
        "U16".into(),
    );
    assert!(gate(&grouped_only_mtp, 4).unwrap_err().contains("BF16"));
    // no MTP at all is fine
    gate(&store_tensors(4, true, true, false), 4).unwrap();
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
    for &(name, mtp_entries, want_err) in MTP_GATE_CASES {
        let mut t = store_tensors(4, true, true, false);
        for &(suffix, dtype) in mtp_entries {
            t.insert(format!("{MTP_LAYER_PREFIX}{suffix}"), dtype.into());
        }
        match want_err {
            None => gate(&t, 4).unwrap_or_else(|e| panic!("{name}: unexpected err '{e}'")),
            Some(needle) => {
                let err = gate(&t, 4).expect_err(name);
                assert!(
                    err.contains("mtp") && err.contains(needle),
                    "{name}: '{err}' lacks 'mtp' and '{needle}'"
                );
            }
        }
    }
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
fn probit_erf_constants_and_writer_match_cuda_header() {
    // Verifies the CUDA device header (`probit_router.cuh`) matches the shared A&S 7.1.26 literal table
    // and CUDA writer contract (`erallm-metal` verifies its own MSL helper against the same table).
    let header = include_str!("../csrc/src/probit_router.cuh");
    for (lit, val) in erallm_assets::probit::ERF_POS_AS_LITERALS {
        assert_eq!(header.matches(lit).count(), 1, "{lit} must appear once");
        let parsed: f32 = lit.trim_end_matches('f').parse().unwrap();
        assert_eq!(parsed.to_bits(), val.to_bits(), "{lit}");
    }
    assert!(header.contains("return 1.0f - poly * expf(-x * x);"));
    assert!(header.contains("0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)))"));
    assert!(header.contains("constexpr int32_t SENTINEL_EID = -1;"));
    assert_eq!(SENTINEL_EID, -1);
    assert!(header.contains("if (sigma_l > 0.0f && delta < tau * sigma_l)"));
    assert!(header.contains("q4math::bf16_round_f32("));
    assert!(header.contains("const float inv_w = (smk > 0.0f) ? (1.0f / smk) : 1.0f;"));
    assert!(header.contains("ids[K] = (w9 > 0.0f) ? static_cast<int32_t>(sk[K]) : SENTINEL_EID;"));
    assert!(header.contains("constexpr uint32_t FLAG_CHEAP = 1u << 0;"));
    assert!(header.contains("constexpr uint32_t FLAG_TAPER = 1u << 1;"));
    assert!(header.contains("constexpr uint32_t FLAG_K10 = 1u << 3;"));
    assert!(header.contains("t * t * (3.0f - 2.0f * t)"));
    assert!(header.contains("atomicAdd(stats + 1u, 1ULL);"));
    assert!(header.contains("if (live9) atomicAdd(stats + 0u, 1ULL);"));
    assert!(header.contains("void probit_write_k10_warp("));
    assert!(header.contains("__fmul_rn(sigma_l, u.x)"));
    assert!(header.contains("__fadd_rn(lg_b[0], du0)"));
    assert!(header.contains("__ballot_sync(0xFFFFFFFFu, p == 0u)"));
    let kernels = include_str!("../csrc/src/probit_router_kernels.cu");
    assert!(kernels.contains("__constant__ float4 kProbitK10UHalf[16]"));
    for row in &PROBIT_K10_U_QMC4_HALF {
        for &v in row {
            let s = format!("{v:.9}f");
            assert!(
                kernels.contains(&s),
                "CUDA kernels missing K10 QMC literal {s}"
            );
        }
    }
}

struct PrecisionCase {
    name: &'static str,
    pk: [f32; BASE_TOPK + 1],
    delta: f32,
    sigma: f32,
    tau: f32,
    in_band: bool,
    want_id8: i32,
}

fn assert_cuda_precision_case(sk: &[u32; BASE_TOPK + 1], c: &PrecisionCase) {
    let (ids, wts) = probit_write_ref(sk, &c.pk, c.delta, c.sigma, c.tau);
    for k in 0..BASE_TOPK {
        assert_eq!(ids[k], sk[k] as i32, "{} slot {k}", c.name);
    }
    assert_eq!(ids[BASE_TOPK], c.want_id8, "{} slot 8 id", c.name);
    let smk: f32 = c.pk[..BASE_TOPK].iter().copied().sum();
    if c.in_band {
        let raw = blend_in_band_f32(&c.pk, smk, c.delta, c.sigma);
        for k in 0..BASE_TOPK {
            assert_eq!(
                wts[k].to_bits(),
                bf16_round_f32(raw[k]).to_bits(),
                "{} w[{k}]",
                c.name
            );
        }
        if c.want_id8 == SENTINEL_EID {
            assert_eq!(wts[BASE_TOPK].to_bits(), 0, "{} dead w[8]", c.name);
        } else {
            assert_eq!(
                wts[BASE_TOPK].to_bits(),
                bf16_round_f32(raw[8]).to_bits(),
                "{}",
                c.name
            );
            assert!(wts[BASE_TOPK] > 0.0, "{} live w[8]", c.name);
        }
    } else {
        let inv_w = 1.0f32 / smk;
        for (&got, &p) in wts[..BASE_TOPK].iter().zip(&c.pk[..BASE_TOPK]) {
            assert_eq!(
                got.to_bits(),
                bf16_round_f32(p * inv_w).to_bits(),
                "{}",
                c.name
            );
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
fn probit_write_ref_preserves_cuda_bf16_precision_vectors() {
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
        // 0.5 * 2^-133 = 2^-134 ties to even -> 0 in BF16; 0x0001_0002 yields 0x0000_8001 -> rounds up.
        mk(
            "tiny_bf16_tie_zero",
            subnormal_pair_pk(0x0001_0000),
            0.0,
            1.0,
            1.5,
            true,
            SENTINEL_EID,
        ),
        mk(
            "tiny_bf16_above_half",
            subnormal_pair_pk(0x0001_0002),
            0.0,
            1.0,
            1.5,
            true,
            18,
        ),
        mk(
            "tiny_exp_m92_zero",
            exp_m92,
            4.0,
            2.0,
            3.0,
            true,
            SENTINEL_EID,
        ),
        mk("saturated_q", base_pk, 9.0, 1.0, 10.0, true, SENTINEL_EID),
        mk("underflow_p9", zero_p9, 0.5, 1.0, 1.5, true, SENTINEL_EID),
    ];
    for c in &cases {
        assert_cuda_precision_case(&sk, c);
    }
    // Pin CUDA BF16 rounding explicitly on the normal tiny-p9 case, the exp(-92) subnormal case, and smk == 0.
    let raw_tiny = blend_in_band_f32(&tiny_norm, tiny_norm[..8].iter().sum(), 0.5, 1.0);
    let (_, w_tiny) = probit_write_ref(&sk, &tiny_norm, 0.5, 1.0, 1.5);
    assert_ne!(w_tiny[8].to_bits(), raw_tiny[8].to_bits());
    assert!(blend_in_band_f32(&exp_m92, exp_m92[..8].iter().sum(), 4.0, 2.0)[8] > 0.0);
    let (z_ids, z_wts) = probit_write_ref(&sk, &[0.0; 9], 0.0, 0.0, 1.5);
    assert_eq!(z_ids[8], SENTINEL_EID);
    assert!(z_wts.iter().all(|w| w.to_bits() == 0));
}

#[test]
fn probit_write_ref_with_cheap_and_taper_bf16_fixtures() {
    let sk = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
    let base_pk = [0.25f32, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05];
    // Cheap single-denominator split + C1 Hermite taper with CUDA BF16 rounding.
    let (c_ids, c_wts) =
        probit_write_ref_with(&sk, &base_pk, 0.5, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    let raw_c = blend_in_band_with_f32(
        &base_pk,
        base_pk[..8].iter().sum(),
        0.5,
        1.0,
        2.0,
        ProbitMode::Cheap,
        Some(1.0),
    );
    assert_eq!(c_ids[8], 18);
    for k in 0..=BASE_TOPK {
        assert_eq!(
            c_wts[k].to_bits(),
            bf16_round_f32(raw_c[k]).to_bits(),
            "cheap slot {k}"
        );
    }
    // Taper at u = 1.5 in (1.0, 2.0) raises slot 7 and lowers slot 8 vs untapered.
    let (_, w_untap) = probit_write_ref_with(&sk, &base_pk, 1.5, 1.0, 2.0, ProbitMode::Cheap, None);
    let (_, w_tap) =
        probit_write_ref_with(&sk, &base_pk, 1.5, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    assert!(w_tap[7] > w_untap[7] && w_tap[8] < w_untap[8] && w_tap[8] > 0.0);
    // Out-of-band u == tau emits exact sentinel.
    let (oob_ids, oob_wts) =
        probit_write_ref_with(&sk, &base_pk, 2.0, 1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    assert_eq!((oob_ids[8], oob_wts[8].to_bits()), (SENTINEL_EID, 0));
}

#[test]
fn probit_k10_geometry_and_bf16_writer_fixtures() {
    check_geometry_for_mode(8, true, 10, ProbitMode::K10).unwrap();
    check_geometry_for_mode(8, true, 256, ProbitMode::K10).unwrap();
    assert!(check_geometry_for_mode(8, true, 9, ProbitMode::K10)
        .unwrap_err()
        .contains("10..=256"));
    assert!(check_geometry_for_mode(8, true, 257, ProbitMode::K10).is_err());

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

    // Out-of-band -> matches hard top-8, sentinels in slots 8 and 9.
    let (pk0, lg0) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.5, 2.0, -0.5, -1.0]);
    let (id0, wt0) = probit_write_k10_ref(&sk, &pk0, lg0, 1.0, 2.0, None);
    assert_eq!((id0[8], id0[9]), (SENTINEL_EID, SENTINEL_EID));
    assert_eq!((wt0[8].to_bits(), wt0[9].to_bits()), (0, 0));

    // Single-boundary (d9=0.5 < 2.0 <= d10=2.5) -> matches Ref k9 bit-for-bit on slots 0..9, sentinel slot 9.
    let (pk1, lg1) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.4, 2.0, 1.5, -0.5]);
    let sk9: [u32; 9] = std::array::from_fn(|i| sk[i]);
    let pk1_9: [f32; 9] = std::array::from_fn(|i| pk1[i]);
    for tl in [None, Some(1.0)] {
        let (id1, wt1) = probit_write_k10_ref(&sk, &pk1, lg1, 1.0, 2.0, tl);
        let (r_id, r_wt) = probit_write_ref_with(&sk9, &pk1_9, 0.5, 1.0, 2.0, ProbitMode::Ref, tl);
        for k in 0..9 {
            assert_eq!(id1[k], r_id[k], "single-boundary id {k}");
            assert_eq!(
                wt1[k].to_bits(),
                r_wt[k].to_bits(),
                "single-boundary wt {k}"
            );
        }
        assert_eq!((id1[9], wt1[9].to_bits()), (SENTINEL_EID, 0));
    }

    // Double-boundary untapered + tapered: both slots 8 & 9 live; taper attenuates slot 9.
    let (pk2, lg2) = mk_pk([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.2, 2.0, 1.5, 0.5]);
    let (id2, wt2) = probit_write_k10_ref(&sk, &pk2, lg2, 1.0, 2.0, None);
    let (id2t, wt2t) = probit_write_k10_ref(&sk, &pk2, lg2, 1.0, 2.0, Some(1.0));
    assert_eq!((id2[8], id2[9]), (18, 19));
    assert_eq!((id2t[8], id2t[9]), (18, 19));
    assert!(wt2[8] > 0.0 && wt2[9] > 0.0 && wt2t[9] > 0.0 && wt2t[9] < wt2[9]);

    // Zero-weight dead-slot sentinel independently in slot 8 or slot 9 (e.g. underflowed probability).
    let mut pk_z8 = pk2;
    pk_z8[8] = 0.0;
    let (idz8, wtz8) = probit_write_k10_ref(&sk, &pk_z8, lg2, 1.0, 2.0, None);
    assert_eq!((idz8[8], wtz8[8].to_bits()), (SENTINEL_EID, 0));
    assert_eq!(idz8[9], 19);
    assert!(wtz8[9] > 0.0);

    let mut pk_z9 = pk2;
    pk_z9[9] = f32::from_bits(0x0000_0001); // subnormal rounds to 0.0 in BF16
    let (idz9, wtz9) = probit_write_k10_ref(&sk, &pk_z9, lg2, 1.0, 2.0, None);
    assert_eq!(idz9[8], 18);
    assert!(wtz9[8] > 0.0);
    assert_eq!((idz9[9], wtz9[9].to_bits()), (SENTINEL_EID, 0));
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
