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
    let tiers: [(usize, usize, f64); 3] = [(32, 32, 2.0625), (48, 48, 3.0625), (64, 64, 4.0625)];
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

    // Verify full 35B scale sharding geometry (160,003,584 rows) fits in <= 4 page-aligned <3.6 GB shards.
    let total_rows_35b = 160_003_584usize;
    for (cb, expect_shards) in [(32usize, 2usize), (48, 3), (64, 3), (88, 4)] {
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
}
