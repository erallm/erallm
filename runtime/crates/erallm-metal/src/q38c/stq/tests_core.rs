use super::*;

#[test]
fn stq_trellis_w15_digest_and_mutation_guard() {
    assert_eq!(
        codebook_digest(&TRELLIS_W15, TRELLIS_W15_N_LO),
        TRELLIS_W15_DIGEST
    );
    assert_trellis_w15_digest();
    // Legacy 21-row slice n=24..64 matches sushi's pinned superseded digest "2ac2594d".
    assert_eq!(codebook_digest(&TRELLIS_W15[4..25], 24), "2ac2594d");

    // Mutating any row (e.g. TRELLIS-w16 substitution or 1-bit flip) must fail digest check.
    let mut mutated = TRELLIS_W15;
    mutated[24].0 ^= 1; // n=64
    let err = verify_trellis_w15_table(&mutated, TRELLIS_W15_DIGEST).unwrap_err();
    assert!(err.contains("digest mismatch"), "unexpected err: {err}");
}

#[test]
#[should_panic(expected = "digest mismatch")]
fn stq_mutated_table_panics() {
    let mut bad = TRELLIS_W15;
    bad[0].1 ^= 0x10;
    verify_trellis_w15_table(&bad, TRELLIS_W15_DIGEST).unwrap();
}

#[test]
fn stq_f16_exact_roundtrip_and_h128_identity() {
    for bits in 0u32..65536 {
        let h = bits as u16;
        let exp = (h >> 10) & 0x1F;
        let frac = h & 0x03FF;
        if exp == 31 && frac != 0 {
            assert!(f16_to_f32(h).is_nan());
            continue;
        }
        let f = f16_to_f32(h);
        assert_eq!(f32_to_f16(f), h, "f16 roundtrip failed at 0x{h:04x}");
    }
    // Check H128 is symmetric orthogonal (H^2 = I) and matches explicit (-1)^popcount(r&c)/sqrt(128).
    let x: Vec<f64> = (0..256).map(|i| ((i as f64) * 0.137).sin()).collect();
    let hx = h128_f64(&x);
    let hhx = h128_f64(&hx);
    for (a, b) in x.iter().zip(&hhx) {
        assert!((a - b).abs() < 1e-13, "H^2 != I: {a} vs {b}");
    }
    let scale = 1.0 / 128.0f64.sqrt();
    for r in 0..128 {
        let expected: f64 = (0..128)
            .map(|c| {
                let sgn = if ((r & c) as u32).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                sgn * scale * x[c]
            })
            .sum();
        assert!(
            (hx[r] - expected).abs() < 1e-13,
            "row {r}: {} vs {expected}",
            hx[r]
        );
    }
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let hxf = h128_f32(&xf);
    for (a, b) in hx.iter().zip(&hxf) {
        assert!(((*a as f32) - *b).abs() < 1e-5);
    }
}

#[test]
fn stq_rope_config_yarn_vs_default_and_msl_compat() {
    let sushi_cfg: serde_json::Value = serde_json::json!({
        "text_config": {
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "original_max_position_embeddings": 262144,
                "factor": 4.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0
            }
        }
    });
    let arm3b_cfg: serde_json::Value = serde_json::json!({
        "text_config": {
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }
    });

    let ry = RopeConfig::from_topology_json(&sushi_cfg);
    let rd = RopeConfig::from_topology_json(&arm3b_cfg);

    assert!(ry.is_yarn());
    assert!(!rd.is_yarn());
    assert_eq!(ry.ramp_bounds(), Some((14, 22)));
    assert!(
        (ry.mscale() - 1.138629436111989).abs() < 1e-12,
        "mscale={}",
        ry.mscale()
    );
    assert_eq!(rd.mscale(), 1.0);

    let inv_y = ry.inv_freq();
    let inv_d = rd.inv_freq();
    assert_eq!(inv_y.len(), 32);
    assert_eq!(inv_d.len(), 32);
    for j in 0..=14 {
        assert!((inv_y[j] - inv_d[j]).abs() < 1e-15, "extrap dim {j}");
    }
    for j in 22..32 {
        assert!((inv_y[j] - inv_d[j] / 4.0).abs() < 1e-15, "interp dim {j}");
    }

    // Default RoPE MSL must remain bit-identical to pre-PR-0 output.
    let msl_old = crate::attn::attn_msl(24, 2, 256, 64, 1e7, 1e-6, 4096);
    let msl_def = crate::attn::attn_msl_rope(24, 2, 256, 64, &rd, 1e-6, 4096);
    assert_eq!(msl_old, msl_def, "Default RoPE attn MSL changed");

    let qsa_old = crate::qsa::qsa_msl(4096);
    let qsa_def = crate::qsa::qsa_msl_rope(4096, &rd);
    assert_eq!(qsa_old, qsa_def, "Default RoPE QSA MSL changed");

    // YaRN MSL must embed ROPE_MSCALE and YaRN inv_freq.
    let msl_yarn = crate::attn::attn_msl_rope(24, 2, 256, 64, &ry, 1e-6, 4096);
    let qsa_yarn = crate::qsa::qsa_msl_rope(4096, &ry);
    assert!(msl_yarn.contains("ROPE_MSCALE"));
    assert!(msl_yarn.contains("cos(a) * ROPE_MSCALE"));
    assert!(qsa_yarn.contains("cos(a) * ROPE_MSCALE"));
    assert_ne!(msl_yarn, msl_def);
}

#[test]
#[ignore = "requires ERALLM_TEST_ASSETS native v1 checkpoint"]
fn stq_schema_sushi_stq_4bpw() {
    let dir = crate::test_assets::sushi_stq_4bpw();
    assert!(
        Path::new(&dir).is_dir(),
        "missing ERALLM_TEST_ASSETS checkpoint dir: {dir}"
    );
    let s = StqModelSchema::from_dir(Path::new(&crate::test_assets::sushi_stq_4bpw()))
        .expect("sushi schema");
    assert_eq!(s.num_layers, 48);
    assert!(s.rope.is_yarn());
    assert_eq!(s.rope.ramp_bounds(), Some((14, 22)));
    assert_eq!(s.dense_trunk.len(), 312);
    assert!(s.dense_trunk.values().all(|m| m.rate_n == 96));
    assert_eq!(s.index_qk_proj.len(), 12);
    for (_, ix) in &s.index_qk_proj {
        assert_eq!((ix.k, ix.n, ix.rate_n), (2560, 640, 96));
    }
    let lm = s.lm_head.as_ref().expect("lm_head");
    assert_eq!(
        (lm.k, lm.n, lm.in_tiles, lm.out_tiles, lm.rate_n),
        (2560, 248_320, 160, 15_520, 96)
    );

    // 48 layers, all 2-group, symmetric gu == dn rates.
    let hist = s.group_count_hist();
    assert_eq!(hist.get(&2), Some(&48));
    assert_eq!(hist.len(), 1);
    for l in &s.layers {
        assert!(!l.has_asymmetric_rates());
        assert!(l.pool_bytes_gu > 0 && l.pool_bytes_dn > 0);
    }

    // MTP ungrouped K4 experts.
    let mtp = s.mtp_moe.as_ref().expect("mtp_moe");
    assert!(mtp.is_mtp);
    assert_eq!((mtp.num_groups_g, mtp.num_groups_d), (1, 1));
    assert!(mtp.em_g.iter().all(|e| e.rate_n == 64));
    assert!(mtp.em_d.iter().all(|e| e.rate_n == 64));

    // Affine gs overrides: 72 in_proj_{a,b} + 7 MTP dense = 79 at gs=128; 206 at gs=64.
    let n128 = s
        .affine_tensors
        .values()
        .filter(|m| m.gs == 128 && m.bits == 8)
        .count();
    let n64 = s
        .affine_tensors
        .values()
        .filter(|m| m.gs == 64 && m.bits == 8)
        .count();
    assert_eq!(n128, 79);
    assert_eq!(n64, 206);
    assert_eq!(
        s.affine_tensors["language_model.model.layers.0.linear_attn.in_proj_a"].k,
        2560
    );
    assert_eq!(
        s.affine_tensors["language_model.mtp.layers.0.self_attn.q_proj"].gs,
        128
    );
    assert_eq!(
        s.affine_tensors["language_model.mtp.layers.0.mlp.shared_expert.down_proj"].k,
        640
    );

    // Native v1 Q4PLES1 header (`aux_containers.ple`).
    assert!(s.q4ples1.is_some());
}

#[test]
#[ignore = "requires ERALLM_TEST_ASSETS native v1 checkpoint"]
fn stq_schema_arm3b_ragged_asymmetric() {
    let dir = crate::test_assets::arm3b_stq();
    assert!(
        Path::new(&dir).is_dir(),
        "missing ERALLM_TEST_ASSETS checkpoint dir: {dir}"
    );
    let s = StqModelSchema::from_dir(Path::new(&crate::test_assets::arm3b_stq()))
        .expect("arm3b schema");
    assert_eq!(s.num_layers, 48);
    assert!(!s.rope.is_yarn());
    assert_eq!(s.rope.mscale(), 1.0);
    assert_eq!(s.dense_trunk.len(), 312);
    assert_eq!(s.index_qk_proj.len(), 12);
    assert!(s.lm_head.is_some());
    assert!(s.mtp_moe.is_some());

    // Exact ragged group distribution across 48 layers: {2:1, 3:2, 4:40, 5:5}.
    let hist = s.group_count_hist();
    assert_eq!(hist.get(&2), Some(&1));
    assert_eq!(hist.get(&3), Some(&2));
    assert_eq!(hist.get(&4), Some(&40));
    assert_eq!(hist.get(&5), Some(&5));
    assert_eq!(hist.len(), 4);

    // L10 asymmetric gu != dn check: g0 (7 experts): gu=80, dn=96; g2 (116 experts): gu=64, dn=80.
    let l10 = &s.layers[10];
    assert!(l10.has_asymmetric_rates());
    assert_eq!((l10.num_groups_g, l10.num_groups_d), (4, 4));
    for e in 0..7 {
        assert_eq!(
            (
                l10.em_g[e].group_idx,
                l10.em_g[e].rate_n,
                l10.em_d[e].rate_n
            ),
            (0, 80, 96)
        );
    }
    for e in 7..10 {
        assert_eq!(
            (
                l10.em_g[e].group_idx,
                l10.em_g[e].rate_n,
                l10.em_d[e].rate_n
            ),
            (1, 80, 80)
        );
    }
    for e in 10..126 {
        assert_eq!(
            (
                l10.em_g[e].group_idx,
                l10.em_g[e].rate_n,
                l10.em_d[e].rate_n
            ),
            (2, 64, 80)
        );
    }
    for e in 126..512 {
        assert_eq!(
            (
                l10.em_g[e].group_idx,
                l10.em_g[e].rate_n,
                l10.em_d[e].rate_n
            ),
            (3, 64, 64)
        );
    }
}

#[test]
#[ignore = "requires ERALLM_TEST_ASSETS native v1 checkpoint"]
fn stq_real_shard_slices_decode_and_project_consistency() {
    let sushi_dir = crate::test_assets::sushi_stq_4bpw();
    let arm3b_dir = crate::test_assets::arm3b_stq();
    assert!(
        Path::new(&sushi_dir).is_dir() && Path::new(&arm3b_dir).is_dir(),
        "missing ERALLM_TEST_ASSETS checkpoint dirs: {sushi_dir}, {arm3b_dir}"
    );
    let sushi = StqModelSchema::from_dir(Path::new(&crate::test_assets::sushi_stq_4bpw())).unwrap();
    let arm3b = StqModelSchema::from_dir(Path::new(&crate::test_assets::arm3b_stq())).unwrap();

    let check_slice =
        |label: &str, tr: &[u16], suh: &[u16], svh: &[u16], it: usize, ot: usize, rate_n: usize| {
            let in_dim = it * 16;
            let out_dim = ot * 16;
            let w64 = dense_decode_f64(tr, suh, svh, it, ot, rate_n);
            let w32 = dense_decode_f32(tr, suh, svh, it, ot, rate_n);
            assert_eq!(w64.len(), in_dim * out_dim);
            let mut max_w_diff = 0.0f64;
            let mut norm_w = 0.0f64;
            for (&a, &b) in w64.iter().zip(&w32) {
                assert!(a.is_finite(), "{label}: non-finite decoded weight");
                max_w_diff = max_w_diff.max((a - b as f64).abs());
                norm_w = norm_w.max(a.abs());
            }
            assert!(norm_w > 1e-4, "{label}: zero weight slice");
            assert!(
                max_w_diff / norm_w < 1e-5,
                "{label}: f32 vs f64 rel {}",
                max_w_diff / norm_w
            );

            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0)
                .collect();
            let y_proj = project_f64(&x, tr, suh, svh, it, ot, rate_n, false);
            let mut y_mat = vec![0.0f64; out_dim];
            for i in 0..in_dim {
                let xi = x[i] as f64;
                let row = &w64[i * out_dim..(i + 1) * out_dim];
                for o in 0..out_dim {
                    y_mat[o] += xi * row[o];
                }
            }
            let max_err = y_proj
                .iter()
                .zip(&y_mat)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let y_max = y_mat.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
            assert!(
                max_err / y_max < 1e-12,
                "{label}: project_f64 vs x@W rel {}",
                max_err / y_max
            );
        };

    // 1. L0 shared_expert.gate_proj (K6 n=96) on sushi_stq_4bpw
    let l0_sh = &sushi.dense_trunk["language_model.model.layers.0.mlp.shared_expert.gate_proj"];
    let (tr, suh, svh) = l0_sh.read_full_u16(&sushi.dir);
    check_slice(
        "sushi L0 shared gate_proj",
        &tr,
        &suh,
        &svh,
        l0_sh.in_tiles,
        l0_sh.out_tiles,
        l0_sh.rate_n,
    );

    // 2. L10 arm3b asymmetric expert e=0 (g0: gate n=80, down n=96)
    let (tr, suh, svh, it, ot, rn) = arm3b.layers[10].read_expert_u16(&arm3b.dir, "gate_proj", 0);
    assert_eq!(rn, 80);
    check_slice("arm3b L10 e0 gate n=80", &tr, &suh, &svh, it, ot, rn);
    let (tr, suh, svh, it, ot, rn) = arm3b.layers[10].read_expert_u16(&arm3b.dir, "down_proj", 0);
    assert_eq!(rn, 96);
    check_slice("arm3b L10 e0 down n=96", &tr, &suh, &svh, it, ot, rn);

    // 3. L47 sushi shared_expert.down_proj (K6 n=96)
    let l47_sh = &sushi.dense_trunk["language_model.model.layers.47.mlp.shared_expert.down_proj"];
    let (tr, suh, svh) = l47_sh.read_full_u16(&sushi.dir);
    check_slice(
        "sushi L47 shared down_proj",
        &tr,
        &suh,
        &svh,
        l47_sh.in_tiles,
        l47_sh.out_tiles,
        l47_sh.rate_n,
    );

    // 4. lm_head 128-row output block (ot 0..8, K6 n=96)
    let lm = sushi.lm_head.as_ref().unwrap();
    let (tr, suh, svh) = lm.read_out_block_u16(&sushi.dir, 0, 8);
    check_slice(
        "sushi lm_head blk0",
        &tr,
        &suh,
        &svh,
        lm.in_tiles,
        8,
        lm.rate_n,
    );

    // 5. mtp-0 K4 expert e=0 (n=64)
    let mtp = sushi.mtp_moe.as_ref().unwrap();
    let (tr, suh, svh, it, ot, rn) = mtp.read_expert_u16(&sushi.dir, "gate_proj", 0);
    assert_eq!(rn, 64);
    check_slice("sushi mtp-0 e0 gate n=64", &tr, &suh, &svh, it, ot, rn);
}

#[test]
fn stq_affine_gs_inference() {
    // 8-bit g64: K=2560 -> wc=640, ng=40
    assert_eq!(
        crate::st::infer_affine_gs_bits(640, 40, Some(64)),
        Some((64, 8))
    );
    // 4-bit g64: K=2560 -> wc=320, ng=40
    assert_eq!(
        crate::st::infer_affine_gs_bits(320, 40, Some(64)),
        Some((64, 4))
    );
    // 8-bit g128 (in_proj_a/b, MTP q/k/v/gate/up/index_qk): K=2560 -> wc=640, ng=20
    assert_eq!(
        crate::st::infer_affine_gs_bits(640, 20, Some(128)),
        Some((128, 8))
    );
    assert_eq!(
        crate::st::infer_affine_gs_bits(640, 20, None),
        Some((128, 8))
    );
    assert_eq!(
        crate::st::infer_affine_gs_bits(640, 20, Some(64)),
        Some((128, 8))
    );
    // 8-bit g128 (MTP shared_expert.down_proj): K=640 -> wc=160, ng=5
    assert_eq!(
        crate::st::infer_affine_gs_bits(160, 5, Some(128)),
        Some((128, 8))
    );
    assert_eq!(
        crate::st::infer_affine_gs_bits(160, 5, None),
        Some((128, 8))
    );
}

#[test]
fn stq_host_primitives_pin_perm_half_edges_and_hash_decode() {
    // 1. TENSOR_CORE_PERM is a bijection matching the 16x16 tensor-core coordinate formula.
    let mut seen = [false; 256];
    for th in 0..32usize {
        let (r0, c0) = ((th % 4) * 2, th / 4);
        let coords = [
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        ];
        for (j, (r, c)) in coords.into_iter().enumerate() {
            let v = TENSOR_CORE_PERM[th * 8 + j] as usize;
            assert_eq!(v, r * 16 + c);
            seen[v] = true;
        }
    }
    assert!(seen.into_iter().all(|x| x));

    // 2. Signed zero, NaN payloads, round-to-nearest-even ties (normal + subnormal), overflow, underflow.
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
    assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    assert_eq!(f32_to_f16(0.0f32), 0x0000);
    assert_eq!(f32_to_f16(-0.0f32), 0x8000);
    for nan_h in [0x7C01u16, 0x7E00, 0x7FFF, 0xFC01, 0xFE55, 0xFFFF] {
        let sign = ((nan_h as u32) & 0x8000) << 16;
        let frac = (nan_h & 0x03FF) as u32;
        assert_eq!(
            f16_to_f32(nan_h).to_bits(),
            sign | 0x7FC0_0000 | (frac << 13)
        );
        assert_eq!(f32_to_f16(f16_to_f32(nan_h)), nan_h | 0x0200);
    }
    // Normal RNE ties: 1.0 + 0.5 ULP -> even (0x3C00), 1.0 + 1.5 ULP -> even (0x3C02).
    assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
    // Subnormal RNE ties: 0.5 * 2^-24 -> +0.0 (even 0), 1.5 * 2^-24 -> 2 * 2^-24 (even 2).
    assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
    assert_eq!(f32_to_f16(3.0 * 2.0f32.powi(-25)), 0x0002);
    assert_eq!(f32_to_f16(-2.0f32.powi(-30)), 0x8000);
    assert_eq!(f32_to_f16(65536.0f32), 0x7C00);
    assert_eq!(f32_to_f16(-65536.0f32), 0xFC00);
    assert_eq!(bf16_to_f32(0x3F80), 1.0f32);
    assert_eq!(bf16_to_f32(0xBF80), -1.0f32);

    // 3. Pair lookup boundaries, length diagnostic, and 15-bit codeword masking.
    assert_eq!(trellis_w15_pair(14), None);
    assert_eq!(trellis_w15_pair(17), None);
    assert_eq!(trellis_w15_pair(130), None);
    let (mult, mask) = trellis_w15_pair(64).expect("n=64 pair");
    assert_eq!(
        decode_hash_mask_w15(0x1234, mult, mask),
        decode_hash_mask_w15(0x9234, mult, mask)
    );
    assert_eq!(
        verify_trellis_w15_table(&TRELLIS_W15[..56], TRELLIS_W15_DIGEST).unwrap_err(),
        "trellis-w15 table length 56 != 57"
    );
}

#[test]
fn stq_rope_bit_exact_with_runtime_and_preserves_precedence() {
    let cases = [
        RopeConfig::Default {
            theta: 1e7,
            rot_dim: 64,
        },
        RopeConfig::Yarn {
            theta: 1e7,
            rot_dim: 64,
            factor: 4.0,
            original_max_position_embeddings: 262_144,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.138_629_436_111_989,
        },
        RopeConfig::Yarn {
            theta: 1e7,
            rot_dim: 64,
            factor: 1.0,
            original_max_position_embeddings: 262_144,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
        },
    ];
    for cfg in &cases {
        let rt = match *cfg {
            RopeConfig::Default { theta, rot_dim } => {
                erallm_runtime::RopeConfig::Default { theta, rot_dim }
            }
            RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            } => erallm_runtime::RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            },
        };
        assert_eq!(cfg.rot_dim(), rt.rot_dim());
        assert_eq!(cfg.theta().to_bits(), rt.theta().to_bits());
        assert_eq!(cfg.mscale().to_bits(), rt.mscale().to_bits());
        assert_eq!(cfg.is_yarn(), rt.is_yarn());
        assert_eq!(cfg.ramp_bounds(), rt.ramp_bounds());
        let lhs: Vec<u64> = cfg.inv_freq().into_iter().map(f64::to_bits).collect();
        let rhs: Vec<u64> = rt.inv_freq().into_iter().map(f64::to_bits).collect();
        assert_eq!(lhs, rhs);
    }

    // Preserve nested `rope_parameters.partial_rotary_factor` precedence over outer field.
    let nested_wins = serde_json::json!({
        "text_config": {
            "head_dim": 256,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": 0.25
            }
        }
    });
    assert_eq!(RopeConfig::from_topology_json(&nested_wins).rot_dim(), 64);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic]
fn stq_rope_zero_half_dim_yarn_preserves_legacy_underflow() {
    let cfg = RopeConfig::Yarn {
        theta: 1e7,
        rot_dim: 0,
        factor: 4.0,
        original_max_position_embeddings: 262_144,
        beta_fast: 32.0,
        beta_slow: 1.0,
        mscale: 1.138_629_436_111_989,
    };
    let _ = cfg.ramp_bounds();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic]
fn stq_rope_zero_half_dim_nan_factor_preserves_legacy_underflow() {
    let cfg = RopeConfig::Yarn {
        theta: 1e7,
        rot_dim: 0,
        factor: f64::NAN,
        original_max_position_embeddings: 262_144,
        beta_fast: 32.0,
        beta_slow: 1.0,
        mscale: 1.138_629_436_111_989,
    };
    let _ = cfg.ramp_bounds();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic]
fn stq_rope_zero_half_dim_nan_factor_inv_freq_preserves_legacy_underflow() {
    let cfg = RopeConfig::Yarn {
        theta: 1e7,
        rot_dim: 0,
        factor: f64::NAN,
        original_max_position_embeddings: 262_144,
        beta_fast: 32.0,
        beta_slow: 1.0,
        mscale: 1.138_629_436_111_989,
    };
    let _ = cfg.inv_freq();
}
