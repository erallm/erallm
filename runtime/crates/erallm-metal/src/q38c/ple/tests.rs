use super::*;

fn golden_table_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden_q4ples1")
        .join("q4ples1_4p0625.bin")
}

fn synthetic_ngram(vocab_size: usize) -> Ngram {
    Ngram::open_table(
        &golden_table_path(),
        [31, 131, 1313],
        [4; 16],
        std::array::from_fn(|j| 4 * j as i64),
        248_044,
        128,
        vocab_size,
    )
}

#[test]
fn ple_rejects_invalid_and_u32_max_tokens() {
    assert_eq!(validate_token(0, VOCAB_SIZE, "test").unwrap(), 0);
    assert_eq!(
        validate_token((VOCAB_SIZE - 1) as u32, VOCAB_SIZE, "test").unwrap(),
        (VOCAB_SIZE - 1) as u32
    );
    let e1 = validate_token(VOCAB_SIZE as u32, VOCAB_SIZE, "test").unwrap_err();
    assert!(e1.contains("non-finite"), "err={e1}");
    let e2 = validate_token(u32::MAX, VOCAB_SIZE, "test").unwrap_err();
    assert!(
        e2.contains("0xffffffff") && e2.contains("non-finite"),
        "err={e2}"
    );

    let ng = synthetic_ngram(VOCAB_SIZE);
    assert!(ng.try_rows(42, Some(7), Some(99)).is_ok());
    assert!(ng
        .try_rows(u32::MAX, Some(7), Some(99))
        .unwrap_err()
        .contains("invalid token id"));
    assert!(ng
        .try_rows(VOCAB_SIZE as u32, None, None)
        .unwrap_err()
        .contains("invalid token id"));
    assert!(ng
        .try_rows(42, Some(u32::MAX), None)
        .unwrap_err()
        .contains("invalid token id"));
    assert!(ng
        .try_rows(42, Some(7), Some(VOCAB_SIZE as u32))
        .unwrap_err()
        .contains("invalid token id"));

    let msl = ple_msl(2560, 4, 1e-6, 1024);
    assert!(
        msl.contains("if (t >= PV)"),
        "k_embed missing vocab bounds guard"
    );
    assert!(
        msl.contains("out[oi] = (g_ok && fi < n) ? fi : 0xFFFFFFFFu;"),
        "k_argmax missing finite sentinel"
    );
}

#[test]
#[should_panic(expected = "invalid token id")]
fn ple_rows_panics_on_u32_max() {
    let ng = synthetic_ngram(VOCAB_SIZE);
    let _ = ng.rows(u32::MAX, None, None);
}

#[test]
fn ple_staging_buffer_sizing() {
    assert_eq!(SLOT, 1600);
    assert_eq!(SLOT_BF16, 5120);
    assert_eq!(slot_4bit_for(128), 1280);
    assert_eq!(slot_bf16_for(128), 4096);
    let ng = synthetic_ngram(VOCAB_SIZE);
    assert_eq!(ng.slot_bytes(), SLOT_TRELLIS_IDS);
    let rows = ng.rows(760, Some(3712), Some(314));
    let (mut d0, mut d1) = (vec![0u8; SLOT_TRELLIS_IDS], vec![0u8; SLOT_TRELLIS_IDS]);
    ng.gather(&rows, &mut d0);
    ng.gather(&rows, &mut d1);
    assert_eq!(d0, d1);
    for (h, &r) in rows.iter().enumerate() {
        assert_eq!(d0[4 * h..4 * (h + 1)], (r as u32).to_le_bytes());
    }
}

#[test]
fn ple_manifest_path_rejects_legacy_layout() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!("ple_legacy_layout_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    let err = manifest_ple_path(&dir).unwrap_err();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(err.contains("config.json"), "err={err}");
}

#[test]
#[should_panic(expected = "slot_bytes")]
fn ple_trellis_gather_rejects_short_dst() {
    let ng = synthetic_ngram(VOCAB_SIZE);
    let rows = ng.rows(760, None, None);
    let mut too_small = vec![0u8; SLOT_TRELLIS_IDS - 1];
    ng.gather(&rows, &mut too_small);
}

#[test]
fn q4ples1_fp8_and_q4ples1_split_plane_roundtrip() {
    // 1. Verify exact IEEE CRC32 & OCP FP8 E4M3FN spot values (0, subnormal, normal, max 448, NaN->0).
    assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(fp8_e4m3fn_to_f32(0x00), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x07), 7.0 / 512.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x08), 1.0 / 64.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
    assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
    assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x7F), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(0xFF), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1.5)), 1.5);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-448.0)), -448.0);

    // 2. Test 2.06 / 3.06 / 4.06 bpp synthetic packed rows (head_dim=128) against independent
    //    tail-biting shift-register reference + Valin unit-norm + BF16 rounding + FP8 E4M3FN mean.
    let head_dim = 128usize;
    // (96, 96, 6.0625): Recipe B Q4PLES1 code_bits=768 (6 fresh bits per element).
    let tiers: [(usize, usize, f64); 4] = [
        (32, 32, 2.0625),
        (48, 48, 3.0625),
        (64, 64, 4.0625),
        (96, 96, 6.0625),
    ];
    for (code_bytes, nw, expect_bpp) in tiers {
        let (mult, mask) = crate::stq::trellis_w15_pair(nw).expect("trellis pair");
        let bpe = (code_bytes * 8) / head_dim;
        assert_eq!(bpe * head_dim, code_bytes * 8);
        let fresh_mask = (1u32 << bpe) - 1;
        let fresh_bits: Vec<u32> = (0..head_dim)
            .map(|d| ((d * 17 + nw * 5 + 3) as u32) & fresh_mask)
            .collect();
        let q_scale = 173u8;
        let codes = pack_q4ples1_codes(&fresh_bits, code_bytes, head_dim);
        assert_eq!(codes.len(), code_bytes);

        let lo = -3.2f32;
        let step = 0.025f32;
        let mu_scale = 0.15f32 / 448.0f32;
        let mu_fp8: Vec<u8> = (0..head_dim)
            .map(|d| f32_to_fp8_e4m3fn(((d as f32) - 64.0) * 3.0))
            .collect();
        let flags = Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F;

        // Independent tail-biting shift-register oracle with exact BF16 nearest-even rounding.
        let mut state = 0u32;
        for d in (head_dim - 16)..head_dim {
            state = ((state << bpe) | fresh_bits[d]) & 0x7FFF;
        }
        let mut oracle_q = vec![0.0f64; head_dim];
        let mut n2 = 0.0f64;
        for d in 0..head_dim {
            state = ((state << bpe) | fresh_bits[d]) & 0x7FFF;
            let v =
                crate::stq::f16_to_f32(crate::stq::decode_hash_mask_w15(state as u16, mult, mask))
                    as f64;
            oracle_q[d] = v;
            n2 += v * v;
        }
        let norm = n2.sqrt().max(1e-12);
        let alpha_q = (lo + step * (q_scale as f32)).exp() as f64;
        let oracle: Vec<f32> = (0..head_dim)
            .map(|d| {
                let mu = (fp8_e4m3fn_to_f32(mu_fp8[d]) as f64) * (mu_scale as f64);
                rbf_f32((mu + alpha_q * (oracle_q[d] / norm)) as f32)
            })
            .collect();

        let got = decode_q4ples1_row_f32(
            &codes, q_scale, head_dim, mult, mask, lo, step, &mu_fp8, mu_scale, flags, 1.0,
        );
        assert_eq!(got.len(), head_dim);
        for d in 0..head_dim {
            assert_eq!(
                got[d].to_bits(),
                oracle[d].to_bits(),
                "code_bytes={code_bytes} d={d} bit mismatch"
            );
        }

        // 3. Round-trip serialize + parse Q4PLES1\0 split-plane container in memory + CRC32 / digest checks.
        let hdr = Q4Ples1Header {
            path: PathBuf::from("synthetic.q4ples1"),
            version: Q4PLES1_VERSION,
            num_heads: 16,
            head_dim,
            window_l: Q4PLES1_WINDOW_L,
            code_bits: code_bytes * 8,
            code_bytes,
            scale_bits: Q4PLES1_SCALE_BITS,
            flags,
            total_rows: 2,
            codes_offset: Q4Ples1Header::codes_base_offset(head_dim),
            scales_offset: Q4Ples1Header::codes_base_offset(head_dim) + 2 * code_bytes,
            trellis_digest: Q4PLES1_DIGEST_U32,
            weight_scale: 1.0,
            meta_crc32: 0,
            head_mult_mask: [(mult, mask); 16],
            head_mean_fp8: (0..16).flat_map(|_| mu_fp8.iter().copied()).collect(),
            head_mean_scale: [mu_scale; 16],
            head_scale_lo_step: [(lo, step); 16],
        };
        assert_eq!(hdr.codes_offset, 2432);
        assert!((hdr.nominal_bpp() - expect_bpp).abs() < 1e-9);
        let mut codes_plane = Vec::with_capacity(2 * code_bytes);
        codes_plane.extend_from_slice(&codes);
        codes_plane.extend_from_slice(&codes);
        let scales_plane = vec![q_scale, q_scale];
        let blob = hdr
            .serialize_split_planes(&codes_plane, &scales_plane)
            .expect("serialize Q4PLES1");
        let parsed = Q4Ples1Header::parse_bytes(
            PathBuf::from("synthetic.q4ples1"),
            &blob,
            blob.len() as u64,
        )
        .expect("parse Q4PLES1");
        assert_eq!(parsed.head_mult_mask, hdr.head_mult_mask);
        assert_eq!(parsed.head_mean_fp8, hdr.head_mean_fp8);
        assert_eq!(parsed.head_mean_scale, hdr.head_mean_scale);
        assert_eq!(parsed.head_scale_lo_step, hdr.head_scale_lo_step);
        assert_eq!(parsed.codes_offset, 2432);

        // Corrupt metadata byte -> CRC32 must fail.
        let mut bad_crc = blob.clone();
        bad_crc[100] ^= 0x01;
        assert!(Q4Ples1Header::parse_bytes(
            PathBuf::from("bad_crc"),
            &bad_crc,
            bad_crc.len() as u64
        )
        .unwrap_err()
        .contains("CRC32"));
        // Corrupt digest -> trellis_digest check must fail.
        let mut bad_dig = blob.clone();
        bad_dig[48] ^= 0x01;
        assert!(Q4Ples1Header::parse_bytes(
            PathBuf::from("bad_dig"),
            &bad_dig,
            bad_dig.len() as u64
        )
        .unwrap_err()
        .contains("trellis_digest"));
    }

    // 4. Verify head_dim & legacy backend guards (Items 6 & 7).
    assert!(validate_ple_head_dim(128, 128, "Q4PLES1", Path::new("a.bin")).is_ok());
    assert!(
        validate_ple_head_dim(160, 128, "Q4PLES1", Path::new("a.bin"))
            .unwrap_err()
            .contains("!= config ple_head_dim 128")
    );
    assert!(validate_ple_head_dim(128, 160, "BF16", Path::new("b.bin"))
        .unwrap_err()
        .contains("!= config ple_head_dim 160"));
}

#[test]
fn q4ples1_python_golden_0ulp_exact_all_four_rates() {
    // Cross-language golden fixtures generated by importing `q4_35b_ple_compress.py`
    // (`pack_ple_bin_header` + `decode_spec1_rows`) for 2.0625, 3.0625, 4.0625, and 5.5625 bpp.
    let gdir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden_q4ples1");
    let cases: [(&str, usize, bool); 4] = [
        ("2p0625", 32, true),
        ("3p0625", 48, true),
        ("4p0625", 64, true),
        ("5p5625", 88, false),
    ];
    for (tag, expect_cb, expect_unif) in cases {
        let bin_path = gdir.join(format!("q4ples1_{tag}.bin"));
        let exp_path = gdir.join(format!("q4ples1_{tag}_expected_bf16.bin"));
        assert!(
            Q4Ples1Header::is_q4ples1_file(&bin_path),
            "{tag}: not Q4PLES1"
        );

        let tbl = Q4Ples1Table::open(&bin_path).unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(tbl.header.version, 1);
        assert_eq!(tbl.header.num_heads, 16);
        assert_eq!(tbl.header.head_dim, 128);
        assert_eq!(tbl.header.code_bytes, expect_cb);
        assert_eq!(tbl.header.code_bits, expect_cb * 8);
        assert_eq!(tbl.header.codes_offset, 2432);
        assert_eq!(tbl.header.trellis_digest, Q4PLES1_DIGEST_U32);
        assert_eq!(
            (tbl.header.flags & Q4PLES1_FLAG_UNIFORM_F) != 0,
            expect_unif
        );
        assert_eq!(tbl.header.total_rows, 64);

        let exp_raw =
            std::fs::read(&exp_path).unwrap_or_else(|e| panic!("read {}: {e}", exp_path.display()));
        assert_eq!(exp_raw.len(), 64 * 128 * 2);
        let exp_u16: Vec<u16> = exp_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let mut gpu_sim_max_ulp = 0u32;
        let mut gpu_sim_exact = 0usize;
        for h in 0..16usize {
            for local_r in 0..4usize {
                let row = h * 4 + local_r;
                let got_f32 = tbl.decode_row_f32(h, row);
                let got_u16 = tbl.decode_row_bf16_u16(h, row);
                let want = &exp_u16[row * 128..(row + 1) * 128];
                // 0-ULP bitwise exact BF16 equality vs Python `decode_spec1_rows`!
                for d in 0..128 {
                    assert_eq!(
                        got_u16[d], want[d],
                        "tag={tag} h={h} row={row} d={d}: got 0x{:04x} != want 0x{:04x}",
                        got_u16[d], want[d]
                    );
                    assert_eq!(
                        got_f32[d].to_bits(),
                        (want[d] as u32) << 16,
                        "tag={tag} h={h} row={row} d={d}: f32 BF16 bit mismatch"
                    );
                }
                // Also check pure-f32 GPU mirror (`k_ple_spec1_unif`): <= 1 ULP on rare f32/f64 half-ULP ties.
                let (mult, mask) = tbl.header.head_mult_mask[h];
                let (lo, step) = tbl.header.head_scale_lo_step[h];
                let mu_fp8 = &tbl.header.head_mean_fp8[h * 128..(h + 1) * 128];
                let mu_sc = tbl.header.head_mean_scale[h];
                let sim = decode_q4ples1_row_f32_gpu_sim(
                    tbl.row_codes_slice(row),
                    tbl.row_scale_u8(row),
                    128,
                    mult,
                    mask,
                    lo,
                    step,
                    mu_fp8,
                    mu_sc,
                    tbl.header.flags,
                    1.0,
                );
                for d in 0..128 {
                    let su = (sim[d].to_bits() >> 16) as u16;
                    let ulp = su.abs_diff(want[d]) as u32;
                    if ulp == 0 {
                        gpu_sim_exact += 1;
                    }
                    gpu_sim_max_ulp = gpu_sim_max_ulp.max(ulp);
                }
            }
        }
        assert!(
            gpu_sim_max_ulp <= 1,
            "tag={tag}: pure-f32 GPU mirror max_ulp={gpu_sim_max_ulp} > 1"
        );
        assert!(
            gpu_sim_exact >= 64 * 128 - 4,
            "tag={tag}: pure-f32 GPU mirror exact={gpu_sim_exact}/8192"
        );

        // Check page-aligned zero-copy views for both codes shards and scales plane.
        let cviews = tbl.code_shard_views();
        assert_eq!(cviews.len(), 1);
        assert_eq!(cviews[0].page_offset, 0);
        assert_eq!(cviews[0].delta, 2432);
        assert_eq!(cviews[0].page_len % Q4PLES1_PAGE_ALIGN, 0);
        let sview = tbl.scale_plane_view();
        assert_eq!(sview.page_offset % Q4PLES1_PAGE_ALIGN, 0);
        assert_eq!(sview.page_len % Q4PLES1_PAGE_ALIGN, 0);
        assert_eq!(sview.page_offset + sview.delta, tbl.header.scales_offset);
    }

    // Verify full 35B scale sharding geometry (160,003,584 rows) fits in <= 8 page-aligned <3.6 GB shards
    // (including Recipe B 6-bit 96B = 5 shards and 8-bit 128B = 6 shards).
    let total_rows_35b = 160_003_584usize;
    for (cb, expect_shards) in [
        (32usize, 2usize),
        (48, 3),
        (64, 3),
        (88, 4),
        (96, 5),
        (128, 6),
    ] {
        let (sr, ns) = plan_code_shards(total_rows_35b, cb).expect("plan_code_shards 35B");
        assert_eq!(ns, expect_shards, "cb={cb}");
        assert_eq!(
            sr % Q4PLES1_PAGE_ALIGN,
            0,
            "cb={cb}: shard_rows not page-aligned"
        );
        assert!(sr * cb <= Q4PLES1_MAX_SHARD_BYTES);
        for s in 0..ns {
            let r0 = s * sr;
            let r1 = ((s + 1) * sr).min(total_rows_35b);
            let v = PleMmapView::from_range(2432 + r0 * cb, (r1 - r0) * cb);
            assert_eq!(v.page_offset % Q4PLES1_PAGE_ALIGN, 0);
            assert_eq!(v.page_len % Q4PLES1_PAGE_ALIGN, 0);
            assert_eq!(
                v.delta, 2432,
                "cb={cb} shard {s}: delta must stay 64B-aligned 2432"
            );
            assert!(
                (v.page_len as u64) < (1u64 << 32),
                "cb={cb} shard {s}: page_len >= 4 GiB"
            );
        }
        let sv = PleMmapView::from_range(2432 + total_rows_35b * cb, total_rows_35b);
        assert_eq!(sv.page_offset % Q4PLES1_PAGE_ALIGN, 0);
        assert_eq!(sv.page_len % Q4PLES1_PAGE_ALIGN, 0);
        assert!(sv.delta < Q4PLES1_PAGE_ALIGN);
        assert!(
            (sv.page_len as u64) < 200_000_000,
            "scales plane should be ~160 MB"
        );
    }
    // Zero rows, exact 3.6 GB, one row over 3.6 GB, 8/9 shards, and Metal legacy error strings.
    assert_eq!(plan_code_shards(0, 64).unwrap(), (1, 1));
    let exact_rows = Q4PLES1_MAX_SHARD_BYTES / 64;
    assert_eq!(plan_code_shards(exact_rows, 64).unwrap(), (exact_rows, 1));
    let (sr_over, ns_over) = plan_code_shards(exact_rows + 1, 64).unwrap();
    assert_eq!(ns_over, 2);
    assert_eq!(sr_over % Q4PLES1_PAGE_ALIGN, 0);

    let (sr_8b, _) = plan_code_shards(total_rows_35b, 128).unwrap();
    assert_eq!(plan_code_shards(sr_8b * 8, 128).unwrap(), (sr_8b, 8));
    let nine_rows = sr_8b * 8 + 1;
    assert_eq!(
        plan_code_shards(nine_rows, 128).unwrap_err(),
        format!(
            "Q4PLES1 requires 9 shards (> max {Q4PLES1_MAX_SHARDS}) for total_rows={nine_rows}, code_bytes=128"
        )
    );
    assert_eq!(
        plan_code_shards(1 << 20, usize::MAX).unwrap_err(),
        "plan_code_shards: total codes bytes overflow"
    );
    assert_eq!(
        plan_code_shards(2, Q4PLES1_MAX_SHARD_BYTES).unwrap_err(),
        format!("code_bytes={Q4PLES1_MAX_SHARD_BYTES} too large for page-aligned shard")
    );
    // Row counts exceeding u32::MAX must fail closed before shader u32 indexing.
    let over_u32 = (u32::MAX as usize) + 1;
    assert_eq!(
        plan_code_shards(over_u32, 3).unwrap_err(),
        format!(
            "Q4PLES1 total_rows={over_u32} exceeds 32-bit shader row index limit {}",
            u32::MAX
        )
    );
}

/// Recipe B: Q4PLES1 6-bpp (code_bits=768 for 35B head_dim=128; code_bits=960 for 125B head_dim=160)
/// through the production 8-shard GPU kernel `k_ple_spec1_unif_8s` exercising ALL 8 shards (0..=7,
/// including shards 6-7), verified bit-exact against both the GPU FP32 mirror and legacy `k_ple_spec1_unif`,
/// and 0-ULP exact against the CPU BF16 decoder.
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn q4ples1_code_bits_768_gpu_kernel_matches_cpu_decoder() {
    use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let nh = 16usize;
    let flags = Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F;
    let mm: Vec<(u32, u32)> = (0..nh)
        .map(|h| crate::stq::trellis_w15_pair(64 + 2 * h).expect("trellis pair"))
        .collect();
    let ls: Vec<(f32, f32)> = (0..nh).map(|h| (-3.2 + 0.05 * h as f32, 0.025)).collect();
    let mu_sc: Vec<f32> = (0..nh).map(|h| (0.1 + 0.01 * h as f32) / 448.0).collect();
    let scales: Vec<u8> = (0..nh).map(|h| (100 + 9 * h) as u8).collect();
    let wscale = 0.5f32;
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib_8s = dev
        .new_library_with_source(&crate::eng::bf16d::bf16d_msl(), &opts)
        .unwrap_or_else(|e| panic!("bf16d MSL: {e}"));
    let ps_8s = dev
        .new_compute_pipeline_state_with_function(
            &lib_8s
                .get_function(crate::eng::bf16d::K_PLE_SPEC1_UNIF_8S, None)
                .unwrap(),
        )
        .unwrap();
    let lib_4s_35b = dev
        .new_library_with_source(
            &crate::stq_kern::stq_msl_for(&crate::model_cfg::ModelCfg::qwen4_35b()),
            &opts,
        )
        .unwrap_or_else(|e| panic!("STQ 35B MSL: {e}"));
    let ps_4s_35b = dev
        .new_compute_pipeline_state_with_function(
            &lib_4s_35b.get_function("k_ple_spec1_unif", None).unwrap(),
        )
        .unwrap();
    let lib_4s_125b = dev
        .new_library_with_source(
            &crate::stq_kern::stq_msl_for(&crate::model_cfg::ModelCfg::qwen38_125b()),
            &opts,
        )
        .unwrap_or_else(|e| panic!("STQ 125B MSL: {e}"));
    let ps_4s_125b = dev
        .new_compute_pipeline_state_with_function(
            &lib_4s_125b.get_function("k_ple_spec1_unif", None).unwrap(),
        )
        .unwrap();
    let sh = MTLResourceOptions::StorageModeShared;
    let b =
        |p: *const std::ffi::c_void, n: usize| dev.new_buffer_with_data(p, n.max(16) as u64, sh);
    let rows: Vec<u32> = (0..nh as u32).collect();
    let rows_b = b(rows.as_ptr() as _, 4 * nh);
    let mm_flat: Vec<u32> = mm.iter().flat_map(|&(m, k)| [m, k]).collect();
    let mm_b = b(mm_flat.as_ptr() as _, 4 * mm_flat.len());
    let ls_flat: Vec<f32> = ls.iter().flat_map(|&(l, s)| [l, s]).collect();
    let ls_b = b(ls_flat.as_ptr() as _, 4 * ls_flat.len());
    let scales_b = b(scales.as_ptr() as _, scales.len());
    let musc_b = b(mu_sc.as_ptr() as _, 4 * nh);
    let ctl = [0u32; 4];
    let ctl_b = b(ctl.as_ptr() as _, 16);
    let q = dev.new_command_queue();

    // Test both 35B (head_dim=128, code_bytes=96) and 125B (head_dim=160, code_bytes=120) with
    // shard_rows = 2 so all 8 shards (0..=7, including shards 6 and 7) carry live distinct rows.
    for (head_dim, code_bytes) in [(128usize, 96usize), (160usize, 120usize)] {
        let bpe = code_bytes * 8 / head_dim;
        assert_eq!(bpe, 6);
        let mu_fp8: Vec<u8> = (0..nh * head_dim)
            .map(|i| {
                f32_to_fp8_e4m3fn(
                    ((i % head_dim) as f32 - 64.0) * (1.0 + (i / head_dim) as f32 * 0.1),
                )
            })
            .collect();
        let mut codes = Vec::with_capacity(nh * code_bytes);
        for h in 0..nh {
            let fresh: Vec<u32> = (0..head_dim)
                .map(|d| ((d * 29 + h * 7 + 5) as u32 ^ (d as u32 >> 2)) & ((1 << bpe) - 1))
                .collect();
            codes.extend(pack_q4ples1_codes(&fresh, code_bytes, head_dim));
        }
        let shard_rows = 2usize; // 16 rows / 2 = 8 active shards (0..=7)
        let shard_bufs: Vec<_> = (0..8)
            .map(|s| {
                let slice = &codes[s * shard_rows * code_bytes..(s + 1) * shard_rows * code_bytes];
                b(slice.as_ptr() as _, slice.len())
            })
            .collect();
        let mu_b = b(mu_fp8.as_ptr() as _, mu_fp8.len());
        let emb_init = vec![f32::NAN; nh * head_dim];
        let emb_b = b(emb_init.as_ptr() as _, 4 * emb_init.len());
        let cfg0 = [code_bytes as u32, shard_rows as u32, 1, 0];
        let cfg1 = [flags, nh as u32, wscale.to_bits(), head_dim as u32];
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(&ps_8s);
        for (i, sb) in shard_bufs[..4].iter().enumerate() {
            e.set_buffer(i as u64, Some(sb), 0);
        }
        e.set_buffer(4, Some(&scales_b), 0);
        e.set_buffer(5, Some(&rows_b), 0);
        e.set_buffer(6, Some(&mm_b), 0);
        e.set_buffer(7, Some(&ls_b), 0);
        e.set_buffer(8, Some(&mu_b), 0);
        e.set_buffer(9, Some(&musc_b), 0);
        e.set_buffer(10, Some(&emb_b), 0);
        e.set_buffer(11, Some(&ctl_b), 0);
        e.set_bytes(12, 16, cfg0.as_ptr() as *const _);
        e.set_bytes(13, 16, cfg1.as_ptr() as *const _);
        for (i, sb) in shard_bufs[4..].iter().enumerate() {
            e.set_buffer((14 + i) as u64, Some(sb), 0);
        }
        e.dispatch_thread_groups(MTLSize::new(nh as u64, 1, 1), MTLSize::new(32, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got =
            unsafe { std::slice::from_raw_parts(emb_b.contents() as *const f32, nh * head_dim) };

        // Verify bit-exact parity against legacy 4-shard `k_ple_spec1_unif` for BOTH 35B (128) and 125B (160).
        {
            let ps_4s = if head_dim == 128 {
                &ps_4s_35b
            } else {
                &ps_4s_125b
            };
            let codes_b = b(codes.as_ptr() as _, codes.len());
            let emb4_b = b(emb_init.as_ptr() as _, 4 * emb_init.len());
            let cfg0_4 = [code_bytes as u32, nh as u32, 1, 0];
            let cfg1_4 = [flags, nh as u32, wscale.to_bits(), 0];
            let cb4 = q.new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            e4.set_compute_pipeline_state(ps_4s);
            for i in 0..4 {
                e4.set_buffer(i, Some(&codes_b), 0);
            }
            e4.set_buffer(4, Some(&scales_b), 0);
            e4.set_buffer(5, Some(&rows_b), 0);
            e4.set_buffer(6, Some(&mm_b), 0);
            e4.set_buffer(7, Some(&ls_b), 0);
            e4.set_buffer(8, Some(&mu_b), 0);
            e4.set_buffer(9, Some(&musc_b), 0);
            e4.set_buffer(10, Some(&emb4_b), 0);
            e4.set_buffer(11, Some(&ctl_b), 0);
            e4.set_bytes(12, 16, cfg0_4.as_ptr() as *const _);
            e4.set_bytes(13, 16, cfg1_4.as_ptr() as *const _);
            e4.dispatch_thread_groups(MTLSize::new(nh as u64, 1, 1), MTLSize::new(32, 1, 1));
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            let got4 = unsafe {
                std::slice::from_raw_parts(emb4_b.contents() as *const f32, nh * head_dim)
            };
            for idx in 0..nh * head_dim {
                assert_eq!(
                    got[idx].to_bits(),
                    got4[idx].to_bits(),
                    "hd={head_dim} 8-shard vs 4-shard mismatch at idx={idx}"
                );
            }
        }

        for h in 0..nh {
            let row_codes = &codes[h * code_bytes..(h + 1) * code_bytes];
            let mu = &mu_fp8[h * head_dim..(h + 1) * head_dim];
            let (m, k) = mm[h];
            let (lo, st) = ls[h];
            let cpu = decode_q4ples1_row_f32(
                row_codes, scales[h], head_dim, m, k, lo, st, mu, mu_sc[h], flags, wscale,
            );
            let sim = decode_q4ples1_row_f32_gpu_sim(
                row_codes, scales[h], head_dim, m, k, lo, st, mu, mu_sc[h], flags, wscale,
            );
            for d in 0..head_dim {
                let g = got[h * head_dim + d];
                assert!(g.is_finite(), "hd={head_dim} h={h} d={d}: GPU wrote {g}");
                assert_eq!(
                    g.to_bits(),
                    sim[d].to_bits(),
                    "hd={head_dim} h={h} d={d}: GPU {g} vs f32 mirror {}",
                    sim[d]
                );
                assert_eq!(
                    (g / wscale).to_bits() >> 16,
                    (cpu[d] / wscale).to_bits() >> 16,
                    "hd={head_dim} h={h} d={d}: GPU {g} vs CPU BF16 {}",
                    cpu[d]
                );
            }
        }
    }
}

#[test]
fn q4ples1_runtime_code_bytes_gate_3_to_4096_metal() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!("metal_ple_cb_gate_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let head_dim = 128usize;
    let codes_off = Q4Ples1Header::codes_base_offset(head_dim);
    let flags = Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F;
    for (cb, expect_ok) in [(2usize, false), (3, true), (4096, true), (4097, false)] {
        let p = dir.join(format!("ple_cb_{cb}.bin"));
        let hdr = Q4Ples1Header {
            path: p.clone(),
            version: Q4PLES1_VERSION,
            num_heads: 16,
            head_dim,
            window_l: Q4PLES1_WINDOW_L,
            code_bits: cb * 8,
            code_bytes: cb,
            scale_bits: Q4PLES1_SCALE_BITS,
            flags,
            total_rows: 1,
            codes_offset: codes_off,
            scales_offset: codes_off + cb,
            trellis_digest: Q4PLES1_DIGEST_U32,
            weight_scale: 1.0,
            meta_crc32: 0,
            head_mult_mask: [crate::stq::TRELLIS_W15[0]; 16],
            head_mean_fp8: vec![0u8; 16 * head_dim],
            head_mean_scale: [0.01; 16],
            head_scale_lo_step: [(-3.0, 0.02); 16],
        };
        let blob = hdr
            .serialize_split_planes(&vec![0x5Au8; cb], &[64])
            .unwrap();
        assert_eq!(
            Q4Ples1Header::parse_bytes(PathBuf::from("mem.bin"), &blob, blob.len() as u64).is_ok(),
            expect_ok,
            "parse_bytes cb={cb}"
        );
        assert_eq!(
            Q4Ples1Header::parse_mmap(PathBuf::from("mem.bin"), &blob).is_ok(),
            expect_ok,
            "parse_mmap cb={cb}"
        );
        std::fs::write(&p, &blob).unwrap();
        assert_eq!(Q4Ples1Table::open(&p).is_ok(), expect_ok, "open cb={cb}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
