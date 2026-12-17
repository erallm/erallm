//! Unit tests for `open_ple_guards` (0-GPU, zero Metal GPU dependencies).

use super::*;

#[test]
fn r11_r12_m1_loaded_ple_metadata_reconciliation_rejects_swapped_layer_and_row_count() {
    let mut offs = [0i64; 16];
    for (j, slot) in offs.iter_mut().enumerate() {
        *slot = (j as i64) * 10;
    }
    let expected = VerifiedPleMetadata {
        mult: [1, 3, 7],
        sizes: [10; 16],
        offs,
        eos: 100,
        ple_hdim: 128,
        vocab: 1024,
        table_rows: 160,
    };
    let max_rows = validate_loaded_ple_runtime(
        &expected,
        &expected.mult,
        &expected.sizes,
        &expected.offs,
        100,
        128,
        1024,
        Some(160),
    )
    .unwrap();
    assert_eq!(max_rows[0], 9);
    assert_eq!(max_rows[15], 159);

    // R12-M1: Changed TRELLIS row count (161 != 160) rejected even when intervals still fit.
    assert!(validate_loaded_ple_runtime(
        &expected,
        &expected.mult,
        &expected.sizes,
        &expected.offs,
        100,
        128,
        1024,
        Some(161),
    )
    .is_err());

    // Swapped config.json selecting a different layer's offsets/sizes/multipliers MUST fail.
    let mut swapped_offs = offs;
    swapped_offs[0] = 5;
    assert!(validate_loaded_ple_runtime(
        &expected,
        &expected.mult,
        &expected.sizes,
        &swapped_offs,
        100,
        128,
        1024,
        Some(160),
    )
    .is_err());

    // Out-of-bounds loaded row interval MUST fail even if other fields match.
    assert!(validate_loaded_ple_runtime(
        &expected,
        &expected.mult,
        &expected.sizes,
        &expected.offs,
        100,
        128,
        1024,
        Some(159),
    )
    .is_err());

    // Swapped multipliers or EOS MUST fail.
    assert!(validate_loaded_ple_runtime(
        &expected,
        &[2, 3, 7],
        &expected.sizes,
        &expected.offs,
        100,
        128,
        1024,
        Some(160),
    )
    .is_err());
    assert!(validate_loaded_ple_runtime(
        &expected,
        &expected.mult,
        &expected.sizes,
        &expected.offs,
        101,
        128,
        1024,
        Some(160),
    )
    .is_err());
}

#[cfg(target_os = "macos")]
#[test]
fn r12_r13_live_ngram_bounds_probe_isolated_bf16_and_rejects_legacy() {
    // R13-m1: Re-exec in a clean subprocess with all PLE override env vars removed so ambient
    // ERALLM_Q4PLES1 / Q38_Q4PLES1 / Q38_NGL / Q38_PLE_SLACKTIER cannot divert the fixture.
    if std::env::var_os("ERALLM_PLE_PROBE_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "backend::open_ple_guards::tests::r12_r13_live_ngram_bounds_probe_isolated_bf16_and_rejects_legacy",
                "--nocapture",
            ])
            .env("ERALLM_PLE_PROBE_CHILD", "1")
            .env_remove("ERALLM_Q4PLES1")
            .env_remove("Q38_Q4PLES1")
            .env_remove("Q38_NGL")
            .env_remove("Q38_PLE_SLACKTIER")
            .output()
            .expect("spawn isolated PLE probe test child");
        assert!(
            out.status.success(),
            "isolated PLE probe child failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    // Native v1 Q4PLES1 live backing (64-row golden table): in-range probes pass, an
    // expected table larger than the live table fails BEFORE any GPU gather.
    let mut offs = [0i64; 16];
    let mut max_rows = [0i64; 16];
    for j in 0..16 {
        offs[j] = (j as i64) * 4;
        max_rows[j] = offs[j] + 3;
    }
    let table = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden_q4ples1")
        .join("q4ples1_4p0625.bin");
    let ng = crate::ple::Ngram::open_table(&table, [1, 3, 7], [4; 16], offs, 100, 128, 1024);
    assert!(probe_loaded_ngram_bounds(&ng, &offs, &max_rows, 64).is_ok());
    assert!(probe_loaded_ngram_bounds(&ng, &offs, &max_rows, 65).is_err());
}

#[cfg(target_os = "macos")]
#[test]
fn r14_b1_trellis_table_open_parses_single_mmap_and_rejects_truncated_planes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!("r14_trellis_open_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let p = root.join("ple_table.bin");

    let head_dim = 128usize;
    let total_rows = 16usize;
    let code_bytes = 64usize; // 4.0625 bpp (`f = 4`, `128 * 4 / 8 = 64`)
    let codes_offset = crate::ple::Q4Ples1Header::codes_base_offset(head_dim);
    let scales_offset = codes_offset + total_rows * code_bytes;
    let hdr = crate::ple::Q4Ples1Header {
        path: p.clone(),
        version: crate::ple::Q4PLES1_VERSION,
        num_heads: 16,
        head_dim,
        window_l: crate::ple::Q4PLES1_WINDOW_L,
        code_bits: code_bytes * 8,
        code_bytes,
        scale_bits: crate::ple::Q4PLES1_SCALE_BITS,
        flags: crate::ple::Q4PLES1_FLAG_MEAN_FP8
            | crate::ple::Q4PLES1_FLAG_VALIN_UNIT_NORM
            | crate::ple::Q4PLES1_FLAG_UNIFORM_F,
        total_rows,
        codes_offset,
        scales_offset,
        weight_scale: 1.0,
        trellis_digest: crate::ple::Q4PLES1_DIGEST_U32,
        meta_crc32: 0,
        head_mult_mask: [crate::stq::TRELLIS_W15[0]; 16],
        head_mean_fp8: vec![0u8; 16 * head_dim],
        head_mean_scale: [1.0f32; 16],
        head_scale_lo_step: [(0.0f32, 0.01f32); 16],
    };
    let blob = hdr
        .serialize_split_planes(&vec![0u8; total_rows * code_bytes], &vec![0u8; total_rows])
        .unwrap();
    std::fs::write(&p, &blob).unwrap();

    // Valid Q4PLES1 opens cleanly from single mmap with all shard/scale views in-bounds.
    let tbl = crate::ple::Q4Ples1Table::open(&p).expect("valid Q4PLES1");
    assert_eq!(tbl.header.total_rows, total_rows);
    assert!(tbl.scale_plane_view().page_offset <= tbl.mmap.len());

    // Truncate by 1 byte -> single-fd `parse_mmap` MUST reject before any Metal view wrap.
    std::fs::write(&p, &blob[..blob.len() - 1]).unwrap();
    assert!(crate::ple::Q4Ples1Table::open(&p).is_err());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn validate_ple_row_coverage_preserves_boundaries_and_overflow_guards() {
    let offs: [i64; 16] = std::array::from_fn(|i| i as i64);
    assert!(validate_ple_row_coverage(&[1; 16], &offs, 16, "Q4PLES1").is_ok());
    let over = validate_ple_row_coverage(&[17; 16], &[0; 16], 16, "Q4PLES1").unwrap_err();
    assert!(
        over.to_string()
            .contains("PLE Q4PLES1: head 0 reachable rows [0..17) exceed table_rows=16"),
        "{over}"
    );
    assert!(validate_ple_row_coverage(&[1; 16], &[16; 16], 16, "Q4PLES1").is_err());
    assert!(validate_ple_row_coverage(&[1; 16], &[-1; 16], 16, "Q4PLES1").is_err());
    let mut big = [0i64; 16];
    big[4] = i64::MAX;
    assert!(validate_ple_row_coverage(&[2; 16], &big, 16, "Q4PLES1").is_err());
    assert!(validate_ple_row_coverage(&[i64::MAX; 16], &big, usize::MAX, "Q4PLES1").is_err());
    #[cfg(target_pointer_width = "64")]
    assert!(validate_ple_row_coverage(&[1; 16], &big, (i64::MAX as usize) + 1, "Q4PLES1").is_ok());
    assert!(validate_ple_row_coverage(
        &erallm_assets::DEFAULT_PLE_HEAD_SIZES,
        &erallm_assets::DEFAULT_PLE_HEAD_OFFSETS,
        16,
        "Q4PLES1"
    )
    .is_err());
}
