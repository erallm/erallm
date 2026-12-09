use super::*;

#[test]
fn stq_pure_rust_decode_project_golden_consistency() {
    // Pure-Rust 0-GPU reference consistency check across rates (n = 48, 64, 80, 96):
    // verifies dense_decode_f64, dense_decode_f32, project_f64(round16=false/true),
    // and project_f64_kernel_ref agree strictly within IEEE-754 bounds without external tools.
    let (in_tiles, out_tiles) = (8usize, 8usize);
    let (in_dim, out_dim) = (in_tiles * 16, out_tiles * 16);
    let x: Vec<f32> = (0..in_dim)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0)
        .collect();
    let suh: Vec<u16> = (0..in_dim)
        .map(|i| f32_to_f16(0.5 + (i % 7) as f32 * 0.1))
        .collect();
    let svh: Vec<u16> = (0..out_dim)
        .map(|o| f32_to_f16(0.75 + (o % 5) as f32 * 0.08))
        .collect();

    for rate_n in [48usize, 64, 80, 96] {
        let tr: Vec<u16> = (0..in_tiles * out_tiles * rate_n)
            .map(|idx| ((idx.wrapping_mul(2654435761) >> 16) ^ rate_n) as u16)
            .collect();
        let w64 = dense_decode_f64(&tr, &suh, &svh, in_tiles, out_tiles, rate_n);
        let w32 = dense_decode_f32(&tr, &suh, &svh, in_tiles, out_tiles, rate_n);
        let max_w_diff = w64
            .iter()
            .zip(&w32)
            .map(|(&a, &b)| (a - b as f64).abs())
            .fold(0.0f64, f64::max);
        let norm_w = w64.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
        assert!(
            max_w_diff / norm_w < 1e-5,
            "rate_n={rate_n}: f32 vs f64 rel {}",
            max_w_diff / norm_w
        );

        let y_proj = project_f64(&x, &tr, &suh, &svh, in_tiles, out_tiles, rate_n, false);
        let y_r16 = project_f64(&x, &tr, &suh, &svh, in_tiles, out_tiles, rate_n, true);
        let y_kref = project_f64_kernel_ref(&x, &tr, &suh, &svh, in_tiles, out_tiles, rate_n);

        let mut y_mat = vec![0.0f64; out_dim];
        for i in 0..in_dim {
            let xi = x[i] as f64;
            for o in 0..out_dim {
                y_mat[o] += xi * w64[i * out_dim + o];
            }
        }
        let y_max = y_mat.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
        let exact_err = y_proj
            .iter()
            .zip(&y_mat)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let kref_err = y_kref
            .iter()
            .zip(&y_proj)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let r16_err = y_r16
            .iter()
            .zip(&y_proj)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            exact_err / y_max < 1e-12,
            "rate_n={rate_n}: project_f64 vs x@W"
        );
        assert!(kref_err / y_max < 2e-3, "rate_n={rate_n}: kref vs f64");
        assert!(r16_err / y_max < 5e-3, "rate_n={rate_n}: round16 vs f64");
    }
}

#[test]
fn stq_rejects_malformed_checkpoint_bounds() {
    // Helper to build a valid in-memory routed MoE header map for one layer (either grouped or ungrouped MTP).
    let make_moe_headers = |pfx: &str,
                            ungrouped: bool,
                            rate_gu: usize,
                            rate_dn: usize,
                            gu_tiles: (usize, usize),
                            dn_tiles: (usize, usize)|
     -> HashMap<String, HeaderTensor> {
        let mut h = HashMap::new();
        let mut add = |base: &str, count: usize, it: usize, ot: usize, rn: usize| {
            let tr_b = (count * it * ot * rn * 2) as u64;
            let su_b = (count * it * 16 * 2) as u64;
            let sv_b = (count * ot * 16 * 2) as u64;
            h.insert(
                format!("{base}.trellis"),
                HeaderTensor {
                    file: "s.safetensors".into(),
                    dtype: "U16".into(),
                    shape: vec![count, it, ot, rn],
                    abs_off: 64,
                    bytes: tr_b,
                },
            );
            h.insert(
                format!("{base}.suh"),
                HeaderTensor {
                    file: "s.safetensors".into(),
                    dtype: "F16".into(),
                    shape: vec![count, it * 16],
                    abs_off: 64,
                    bytes: su_b,
                },
            );
            h.insert(
                format!("{base}.svh"),
                HeaderTensor {
                    file: "s.safetensors".into(),
                    dtype: "F16".into(),
                    shape: vec![count, ot * 16],
                    abs_off: 64,
                    bytes: sv_b,
                },
            );
        };
        if ungrouped {
            add(
                &format!("{pfx}gate_proj"),
                512,
                gu_tiles.0,
                gu_tiles.1,
                rate_gu,
            );
            add(
                &format!("{pfx}up_proj"),
                512,
                gu_tiles.0,
                gu_tiles.1,
                rate_gu,
            );
            add(
                &format!("{pfx}down_proj"),
                512,
                dn_tiles.0,
                dn_tiles.1,
                rate_dn,
            );
        } else {
            add(
                &format!("{pfx}gate_proj.g0"),
                128,
                gu_tiles.0,
                gu_tiles.1,
                rate_gu,
            );
            add(
                &format!("{pfx}gate_proj.g1"),
                384,
                gu_tiles.0,
                gu_tiles.1,
                64,
            );
            add(
                &format!("{pfx}up_proj.g0"),
                128,
                gu_tiles.0,
                gu_tiles.1,
                rate_gu,
            );
            add(&format!("{pfx}up_proj.g1"), 384, gu_tiles.0, gu_tiles.1, 64);
            add(
                &format!("{pfx}down_proj.g0"),
                128,
                dn_tiles.0,
                dn_tiles.1,
                rate_dn,
            );
            add(
                &format!("{pfx}down_proj.g1"),
                384,
                dn_tiles.0,
                dn_tiles.1,
                64,
            );
        }
        h
    };

    let pfx = "language_model.model.layers.0.mlp.switch_mlp.";
    // Baseline valid grouped + MTP ungrouped must pass.
    assert!(build_moe_layer_plan(
        &make_moe_headers(pfx, false, 80, 64, (160, 40), (40, 160)),
        pfx,
        0,
        false
    )
    .is_ok());
    assert!(build_moe_layer_plan(
        &make_moe_headers(pfx, true, 64, 64, (160, 40), (40, 160)),
        pfx,
        0,
        true
    )
    .is_ok());

    // 1. Invalid rate outside the 9 implemented kernel cases (e.g. 60 is in TRELLIS_W15 but not implemented; 100 out of table).
    for bad_rate in [34usize, 60, 100] {
        let err = build_moe_layer_plan(
            &make_moe_headers(pfx, false, bad_rate, 64, (160, 40), (40, 160)),
            pfx,
            0,
            false,
        )
        .unwrap_err();
        assert!(
            err.contains("unsupported STQ kernel rate_n"),
            "bad_rate={bad_rate} err={err}"
        );
        let err_mtp = build_moe_layer_plan(
            &make_moe_headers(pfx, true, 64, bad_rate, (160, 40), (40, 160)),
            pfx,
            0,
            true,
        )
        .unwrap_err();
        assert!(
            err_mtp.contains("unsupported STQ kernel rate_n"),
            "mtp bad_rate={bad_rate} err={err_mtp}"
        );
        let err_dense = validate_dense_stq_tensor(
            "language_model.model.layers.0.mlp.shared_expert.gate_proj",
            "U16",
            &[160, 40, bad_rate],
            (160 * 40 * bad_rate * 2) as u64,
            "F16",
            &[2560],
            2560 * 2,
            "F16",
            &[640],
            640 * 2,
            Some((2560, 640)),
            true,
        )
        .unwrap_err();
        assert!(
            err_dense.contains("unsupported STQ rate_n"),
            "dense bad_rate={bad_rate} err={err_dense}"
        );
    }
    // Dense K6 kernel must also reject non-96 implemented rate (e.g. 64) when require_k6=true.
    let err_k6 = validate_dense_stq_tensor(
        "language_model.model.layers.0.mlp.shared_expert.gate_proj",
        "U16",
        &[160, 40, 64],
        (160 * 40 * 64 * 2) as u64,
        "F16",
        &[2560],
        2560 * 2,
        "F16",
        &[640],
        640 * 2,
        Some((2560, 640)),
        true,
    )
    .unwrap_err();
    assert!(err_k6.contains("K6 rate_n=96"), "err_k6={err_k6}");

    // 2. Mismatched tile shapes (routed MoE gate/up != [160, 40], down != [40, 160], dense != expected (k, n)).
    let err_gu = build_moe_layer_plan(
        &make_moe_headers(pfx, false, 64, 64, (80, 40), (40, 160)),
        pfx,
        0,
        false,
    )
    .unwrap_err();
    assert!(err_gu.contains("mismatched tile shape"), "err_gu={err_gu}");
    let err_dn = build_moe_layer_plan(
        &make_moe_headers(pfx, true, 64, 64, (160, 40), (160, 40)),
        pfx,
        0,
        true,
    )
    .unwrap_err();
    assert!(err_dn.contains("mismatched tile shape"), "err_dn={err_dn}");
    let err_dense_shape = validate_dense_stq_tensor(
        "language_model.model.layers.0.linear_attn.out_proj",
        "U16",
        &[160, 160, 96],
        (160 * 160 * 96 * 2) as u64,
        "F16",
        &[2560],
        2560 * 2,
        "F16",
        &[2560],
        2560 * 2,
        Some((6144, 2560)),
        true,
    )
    .unwrap_err();
    assert!(
        err_dense_shape.contains("!= expected"),
        "err_dense_shape={err_dense_shape}"
    );
    let err_non_mul8 = validate_dense_stq_tensor(
        "custom.proj",
        "U16",
        &[10, 16, 96],
        (10 * 16 * 96 * 2) as u64,
        "F16",
        &[160],
        160 * 2,
        "F16",
        &[256],
        256 * 2,
        None,
        false,
    )
    .unwrap_err();
    assert!(
        err_non_mul8.contains("multiples of 8"),
        "err_non_mul8={err_non_mul8}"
    );

    // 3. Truncated / mismatched safetensors payload byte lengths (both dense & routed MoE).
    let err_dense_trunc = validate_dense_stq_tensor(
        "language_model.model.layers.0.mlp.shared_expert.gate_proj",
        "U16",
        &[160, 40, 96],
        (160 * 40 * 96 * 2 - 2) as u64,
        "F16",
        &[2560],
        2560 * 2,
        "F16",
        &[640],
        640 * 2,
        Some((2560, 640)),
        true,
    )
    .unwrap_err();
    assert!(
        err_dense_trunc.contains("payload byte length"),
        "err_dense_trunc={err_dense_trunc}"
    );

    let mut trunc_moe = make_moe_headers(pfx, false, 64, 64, (160, 40), (40, 160));
    trunc_moe
        .get_mut(&format!("{pfx}down_proj.g0.trellis"))
        .unwrap()
        .bytes -= 16;
    let err_moe_trunc = build_moe_layer_plan(&trunc_moe, pfx, 0, false).unwrap_err();
    assert!(
        err_moe_trunc.contains("payload byte length"),
        "err_moe_trunc={err_moe_trunc}"
    );

    let mut trunc_suh = make_moe_headers(pfx, true, 64, 64, (160, 40), (40, 160));
    trunc_suh
        .get_mut(&format!("{pfx}gate_proj.suh"))
        .unwrap()
        .bytes -= 2;
    let err_suh_trunc = build_moe_layer_plan(&trunc_suh, pfx, 0, true).unwrap_err();
    assert!(
        err_suh_trunc.contains("payload byte length"),
        "err_suh_trunc={err_suh_trunc}"
    );

    // 4. Truncated real .safetensors file on disk (inside workspace target/ref_audit, cleaned up immediately).
    let scratch = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!("stq_bad_hdr_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let hdr = serde_json::json!({
        "t.trellis": { "dtype": "U16", "shape": [8, 8, 96], "data_offsets": [0, 12288] }
    });
    let hb = serde_json::to_vec(&hdr).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hb);
    raw.extend_from_slice(&[0u8; 100]); // truncated payload (< 12288 B)
    std::fs::write(scratch.join("bad.safetensors"), &raw).unwrap();
    let err_file =
        scan_safetensors_header_files(&scratch, vec!["bad.safetensors".into()]).unwrap_err();
    let _ = std::fs::remove_dir_all(&scratch);
    assert!(
        err_file.contains("truncated payload"),
        "err_file={err_file}"
    );
}

#[test]
#[ignore = "requires ERALLM_TEST_ASSETS native v1 checkpoint"]
fn stq_reference_rounding_contract_bounds() {
    let sushi_dir = crate::test_assets::sushi_stq_4bpw();
    let arm3b_dir = crate::test_assets::arm3b_stq();
    assert!(
        Path::new(&sushi_dir).is_dir() && Path::new(&arm3b_dir).is_dir(),
        "missing ERALLM_TEST_ASSETS checkpoint dirs: {sushi_dir}, {arm3b_dir}"
    );
    let sushi = StqModelSchema::from_dir(Path::new(&crate::test_assets::sushi_stq_4bpw())).unwrap();
    let arm3b = StqModelSchema::from_dir(Path::new(&crate::test_assets::arm3b_stq())).unwrap();

    let check_delta =
        |label: &str, tr: &[u16], suh: &[u16], svh: &[u16], it: usize, ot: usize, rn: usize| {
            let in_dim = it * 16;
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0)
                .collect();
            let y_f64 = project_f64(&x, tr, suh, svh, it, ot, rn, false);
            let y_r16 = project_f64(&x, tr, suh, svh, it, ot, rn, true);
            let y_kref = project_f64_kernel_ref(&x, tr, suh, svh, it, ot, rn);

            let rel = |a: &[f64], b: &[f64]| -> f64 {
                let mut me = 0.0f64;
                let mut mx = 1e-12f64;
                for (&va, &vb) in a.iter().zip(b) {
                    assert!(
                        va.is_finite() && vb.is_finite(),
                        "{label}: non-finite ref value"
                    );
                    me = me.max((va - vb).abs());
                    mx = mx.max(vb.abs());
                }
                me / mx
            };
            let d_kref_vs_f64 = rel(&y_kref, &y_f64);
            let d_r16_vs_f64 = rel(&y_r16, &y_f64);
            let d_r16_vs_kref = rel(&y_r16, &y_kref);
            // Metal kernel contract (FP16 x_prep only, FP32 H128/scaling) stays tightly within FP16 input quant noise of f64.
            assert!(
                d_kref_vs_f64 < 2e-3,
                "{label}: kernel_ref vs f64 delta too large: {d_kref_vs_f64:.3e}"
            );
            // stqref.py round16=true has additional FP16 inner/output rounding: strictly bounded and visibly distinct from f64.
            assert!(
                d_r16_vs_f64 < 5e-3,
                "{label}: round16 vs f64 delta too large: {d_r16_vs_f64:.3e}"
            );
            assert!(
                d_r16_vs_kref > 0.0 && d_r16_vs_kref < 5e-3,
                "{label}: round16 vs kernel_ref delta={d_r16_vs_kref:.3e}"
            );
        };

    let l0_sh = &sushi.dense_trunk["language_model.model.layers.0.mlp.shared_expert.gate_proj"];
    let (tr, suh, svh) = l0_sh.read_full_u16(&sushi.dir);
    check_delta(
        "sushi L0 shared gate_proj",
        &tr,
        &suh,
        &svh,
        l0_sh.in_tiles,
        l0_sh.out_tiles,
        l0_sh.rate_n,
    );

    let (tr, suh, svh, it, ot, rn) = arm3b.layers[10].read_expert_u16(&arm3b.dir, "gate_proj", 0);
    check_delta("arm3b L10 e0 gate_proj", &tr, &suh, &svh, it, ot, rn);
}

#[test]
fn stq_qwen4_35b_trap3_index_qk_vs_sh_inter_and_35b_moe_plan() {
    let cfg35 = crate::model_cfg::ModelCfg::qwen4_35b();
    let cfg125 = crate::model_cfg::ModelCfg::qwen38_125b();

    // Trap #3: index_qk_proj MUST stay (2048, 640) on 35B even though sh_inter=512!
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
            &cfg35
        ),
        Some((2048, 640))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
            &cfg125
        ),
        Some((2560, 640))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.0.mlp.shared_expert.gate_proj",
            &cfg35
        ),
        Some((2048, 512))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.0.mlp.shared_expert.up_proj",
            &cfg35
        ),
        Some((2048, 512))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.0.mlp.shared_expert.down_proj",
            &cfg35
        ),
        Some((512, 2048))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.0.linear_attn.in_proj_qkv",
            &cfg35
        ),
        Some((2048, 8192))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg(
            "language_model.model.layers.0.linear_attn.in_proj_z",
            &cfg35
        ),
        Some((2048, 4096))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.model.layers.0.linear_attn.out_proj", &cfg35),
        Some((4096, 2048))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.model.layers.3.self_attn.q_proj", &cfg35),
        Some((2048, 8192))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.model.layers.3.self_attn.k_proj", &cfg35),
        Some((2048, 512))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.model.layers.3.self_attn.v_proj", &cfg35),
        Some((2048, 512))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.model.layers.3.self_attn.o_proj", &cfg35),
        Some((4096, 2048))
    );
    assert_eq!(
        expected_dense_stq_kn_cfg("language_model.lm_head", &cfg35),
        Some((2048, 248_320))
    );

    // Synthetic 35B MoE plan: NE=256, d=2048 (128 tiles), inter=512 (32 tiles), 2 ragged groups (g0: 192@n48, g1: 64@n64).
    let mk_ht = |dtype: &str, shape: Vec<usize>, bytes: usize| HeaderTensor {
        file: "s35.safetensors".to_string(),
        dtype: dtype.to_string(),
        shape,
        abs_off: 64,
        bytes: bytes as u64,
    };
    let pfx = "language_model.model.layers.0.mlp.switch_mlp.";
    let mut hdrs: HashMap<String, HeaderTensor> = HashMap::new();
    for (proj, it, ot) in [
        ("gate_proj", 128usize, 32usize),
        ("up_proj", 128, 32),
        ("down_proj", 32, 128),
    ] {
        for (g, cnt, rn) in [(0usize, 192usize, 48usize), (1, 64, 64)] {
            let b = format!("{pfx}{proj}.g{g}");
            hdrs.insert(
                format!("{b}.trellis"),
                mk_ht("U16", vec![cnt, it, ot, rn], cnt * it * ot * rn * 2),
            );
            hdrs.insert(
                format!("{b}.suh"),
                mk_ht("F16", vec![cnt, it * 16], cnt * it * 16 * 2),
            );
            hdrs.insert(
                format!("{b}.svh"),
                mk_ht("F16", vec![cnt, ot * 16], cnt * ot * 16 * 2),
            );
        }
    }
    let plan = build_moe_layer_plan_cfg(&hdrs, pfx, 0, false, &cfg35).expect("35B MoE plan");
    assert_eq!(plan.num_experts, 256);
    assert_eq!(plan.em_g.len(), 256);
    assert_eq!(plan.em_d.len(), 256);
    assert_eq!(plan.em_g[0].rate_n, 48);
    assert_eq!(plan.em_g[191].rate_n, 48);
    assert_eq!(plan.em_g[192].rate_n, 64);
    assert_eq!(plan.em_g[255].rate_n, 64);
}
