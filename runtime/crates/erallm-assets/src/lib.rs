//! L1 shared host-RAM asset layer for EraLLM **Backends**: zero-copy Safetensors shard mapping
//! driven by the native **Manifest** ([`safetensors`]), `Q4PLES1` PLE tables ([`ple`]), host
//! embedding / PLE engines ([`host_assets`]), `trellis-w15` helpers ([`trellis`]), draft-head
//! container headers ([`frt1`]), and shared probit routing options ([`probit`]).
//!
//! Depends only on L0 `erallm-format`; errors are [`erallm_format::FormatError`].
//! `unsafe` is denied crate-wide except the [`mmap`] module (`memmap2::Mmap::map`,
//! `posix_fadvise`) and the `pub unsafe fn` mmap constructors that forward its `# Safety`
//! contract to callers: `SafetensorsStore::open_files` / `open_manifest` ([`safetensors`]),
//! `Q4Ples1Table::open` / `open_lazy` ([`ple`]), and `PleHostEngine::open` / `open_lazy`
//! ([`host_assets`]).
#![deny(unsafe_code)]

pub mod frt1;
pub mod host_assets;
pub mod mmap;
pub mod ple;
pub mod probit;
pub mod reconcile;
#[cfg(test)]
mod reconcile_tests;
pub mod safetensors;
pub mod trellis;

pub use frt1::{
    chk_aff8_lm, chk_stq_lm, decode_frt1_header, decode_s1v1_header, decode_s1v2_header,
    encode_frt1_header, encode_s1v1_header, encode_s1v2_header, fwht128, sign128, FRT1_GROUP_SIZE,
    FRT1_HEADER_V1_BYTES, FRT1_HEADER_V2_BYTES, FRT1_MAGIC_V1, FRT1_MAGIC_V2,
};
pub use host_assets::{
    build_trellis_w15_unit_lut, EmbedHostTable, PleHostEngine, PleSequenceHasher,
    DEFAULT_PLE_HEAD_OFFSETS, DEFAULT_PLE_HEAD_SIZES, DEFAULT_PLE_MULTS,
};
pub use mmap::{advise_dontneed, MmapFile};
pub use ple::{
    decode_q4ples1_row_bf16_u16, f32_to_bf16_u16, f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, ieee_crc32,
    plan_code_shards, validate_ple_row_intervals, validate_runtime_q4ples1_code_bytes, PleMmapView,
    PleTokenHasher, Q4Ples1Header, Q4Ples1Table, Q4PLES1_FLAG_MEAN_FP8, Q4PLES1_FLAG_UNIFORM_F,
    Q4PLES1_FLAG_VALIN_UNIT_NORM, Q4PLES1_MAGIC, Q4PLES1_RUNTIME_MAX_CODE_BYTES,
    Q4PLES1_RUNTIME_MIN_CODE_BYTES, Q4PLES1_VERSION, Q4PLES1_WINDOW_L,
};
pub use probit::{ProbitCfg, ProbitDispatchStats, ProbitMode, ProbitRequest, ProbitSigma};
pub use safetensors::{
    checked_tensor_range, infer_affine_gs_bits, manifest_shard_names, safetensors_dtype_elem_bytes,
    SafetensorsStore, TensorDescriptor,
};
pub use trellis::{
    bf16_to_f32, codebook_digest, decode_hash_mask_w15, f16_to_f32, f32_to_f16, trellis_w15_pair,
    verify_config_codebook, verify_trellis_w15_table, StqExpertMeta, StqTensorDescriptor,
    TENSOR_CORE_PERM, TRELLIS_W15, TRELLIS_W15_DIGEST, TRELLIS_W15_DIGEST_U32, WINDOW,
};

#[cfg(test)]
#[allow(unsafe_code)] // test-owned scratch files are never modified while mapped
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::{Path, PathBuf};

    fn open_dir(dir: &Path) -> erallm_format::Result<SafetensorsStore> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        // SAFETY: test-owned scratch shards stay unmodified while mapped.
        unsafe { SafetensorsStore::open_files(dir, files) }
    }

    fn test_scratch_dir(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit")
            .join(format!("{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, data) in tensors {
            hdr.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + data.len()]
                }),
            );
            offset += data.len();
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut blob = Vec::with_capacity(8 + hb.len() + offset);
        blob.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        blob.extend_from_slice(&hb);
        for &(_, _, _, data) in tensors {
            blob.extend_from_slice(data);
        }
        std::fs::write(path, &blob).unwrap();
    }

    #[test]
    fn safetensors_store_roundtrip_and_bounds_checks() {
        assert_eq!(checked_tensor_range(1024, 16, 0, 100).unwrap(), (24, 124));
        assert!(checked_tensor_range(4, 0, 0, 0).is_err());
        assert!(checked_tensor_range(1024, 16, 64, 32).is_err());
        assert!(checked_tensor_range(1024, 16, 0, 1001).is_err());

        assert_eq!(infer_affine_gs_bits(640, 40, Some(64)), Some((64, 8)));
        assert_eq!(infer_affine_gs_bits(640, 20, Some(128)), Some((128, 8)));

        let dir = test_scratch_dir("format_st_test");
        write_test_safetensors(
            &dir.join("model-00001.safetensors"),
            &[("w", "U16", &[4], &[1, 2, 3, 4, 5, 6, 7, 8])],
        );

        let store = open_dir(&dir).expect("open safetensors");
        assert_eq!(store.len(), 1);
        assert_eq!(store.tensor_bytes("w").unwrap(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        store.advise_dontneed_shard(0).expect("fadvise dontneed");
        store.release_uploaded();
        let reopened = open_dir(&dir).expect("reopen after upload");
        assert_eq!(
            reopened.tensor_bytes("w").unwrap(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trellis_w15_digest_and_descriptors() {
        assert_eq!(
            codebook_digest(&TRELLIS_W15, trellis::TRELLIS_W15_N_LO),
            TRELLIS_W15_DIGEST
        );
        assert!(verify_trellis_w15_table(&TRELLIS_W15, TRELLIS_W15_DIGEST).is_ok());

        let good = json!({
            "format": "stq", "codebook": "trellis", "window": 15,
            "codebook_table": "trellis-w15", "codebook_digest": "37f72431"
        });
        assert!(verify_config_codebook(&good).is_ok());
        let bad = json!({
            "format": "stq", "codebook": "trellis", "window": 16,
            "codebook_table": "trellis-w16", "codebook_digest": "753ffa03"
        });
        assert!(verify_config_codebook(&bad).is_err());

        let desc = StqTensorDescriptor::new("lm_head", 2048, 248_320, 96).unwrap();
        assert_eq!((desc.in_tiles, desc.out_tiles), (128, 15_520));
        assert!(desc.effective_bpw() > 6.0 && desc.effective_bpw() < 6.05);
        assert!(StqTensorDescriptor::new("bad", 200, 256, 96).is_err());
    }

    #[test]
    fn q4ples1_roundtrip_and_deterministic_ple_token_hasher() {
        assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1.5)), 1.5);

        let head_dim = 128usize;
        let code_bytes = 64usize;
        let (mult, mask) = trellis_w15_pair(64).unwrap();
        let hdr = Q4Ples1Header {
            path: PathBuf::from("mem.q4ples1"),
            version: Q4PLES1_VERSION,
            num_heads: 16,
            head_dim,
            window_l: Q4PLES1_WINDOW_L,
            code_bits: code_bytes * 8,
            code_bytes,
            scale_bits: ple::Q4PLES1_SCALE_BITS,
            flags: Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F,
            total_rows: 2,
            codes_offset: Q4Ples1Header::codes_base_offset(head_dim),
            scales_offset: Q4Ples1Header::codes_base_offset(head_dim) + 2 * code_bytes,
            trellis_digest: TRELLIS_W15_DIGEST_U32,
            weight_scale: 1.0,
            meta_crc32: 0,
            head_mult_mask: [(mult, mask); 16],
            head_mean_fp8: vec![0x38; 16 * head_dim],
            head_mean_scale: [0.01; 16],
            head_scale_lo_step: [(-3.0, 0.02); 16],
        };
        let codes = vec![0x5Au8; 2 * code_bytes];
        let scales = vec![120u8, 140u8];
        let blob = hdr
            .serialize_split_planes(&codes, &scales)
            .expect("serialize");
        let parsed =
            Q4Ples1Header::parse_bytes(PathBuf::from("mem.q4ples1"), &blob, blob.len() as u64)
                .expect("parse");
        assert_eq!(parsed.codes_offset, 2432);
        assert_eq!(parsed.head_mult_mask, hdr.head_mult_mask);
        assert!((parsed.nominal_bpp() - 4.0625).abs() < 1e-9);

        let decoded = decode_q4ples1_row_bf16_u16(
            &codes[..code_bytes],
            120,
            head_dim,
            mult,
            mask,
            -3.0,
            0.02,
            &hdr.head_mean_fp8[..head_dim],
            0.01,
            hdr.flags,
        )
        .expect("decode row");
        assert_eq!(decoded.len(), head_dim);

        let hasher = PleTokenHasher::new([31, 131, 1313], [1000; 16], [0; 16], 248_044, 248_320)
            .expect("hasher");
        let r1 = hasher.hash_rows(760, Some(3712), Some(314)).unwrap();
        let r2 = hasher.hash_rows(760, Some(3712), Some(314)).unwrap();
        assert_eq!(r1, r2);
        assert!(r1.iter().all(|&v| (0..1000).contains(&v)));
        assert!(hasher.hash_rows(u32::MAX, None, None).is_err());
    }

    const PLE_GOLDEN: &[(u32, [i64; 16])] = &[
        (
            5,
            [
                4_616_835,
                15_333_894,
                26_176_495,
                39_516_527,
                45_177_433,
                56_690_577,
                69_769_714,
                72_708_383,
                86_541_683,
                93_859_977,
                105_230_173,
                112_158_805,
                129_023_389,
                132_360_036,
                140_551_015,
                150_200_405,
            ],
        ),
        (
            17,
            [
                5_107_810,
                16_232_145,
                20_688_743,
                39_033_938,
                47_381_244,
                59_420_126,
                67_965_102,
                78_357_723,
                85_898_640,
                99_018_940,
                107_008_610,
                115_881_805,
                126_616_634,
                131_130_524,
                142_421_775,
                157_773_847,
            ],
        ),
        (
            42,
            [
                9_295_574,
                17_665_829,
                21_029_531,
                38_558_330,
                46_092_048,
                51_373_944,
                65_326_166,
                78_156_690,
                81_117_001,
                91_096_054,
                101_035_941,
                111_017_130,
                124_326_214,
                130_963_638,
                144_213_066,
                154_136_521,
            ],
        ),
        (
            248_044,
            [
                4_515_668,
                18_206_337,
                28_228_624,
                32_699_594,
                45_274_113,
                53_467_878,
                67_572_125,
                71_238_122,
                81_743_353,
                90_523_921,
                102_266_651,
                117_981_618,
                128_853_491,
                130_526_825,
                146_907_139,
                151_772_476,
            ],
        ),
        (
            99,
            [
                4_225_167,
                12_575_615,
                28_426_307,
                38_005_338,
                49_890_802,
                50_983_398,
                68_158_078,
                76_857_766,
                82_316_627,
                92_165_467,
                101_136_702,
                110_602_306,
                124_185_180,
                138_424_101,
                143_531_311,
                158_516_302,
            ],
        ),
        (
            248_044,
            [
                1_368_425,
                15_270_807,
                27_400_883,
                30_961_327,
                42_632_736,
                51_837_740,
                60_108_655,
                73_904_942,
                82_699_716,
                94_777_208,
                104_090_479,
                111_555_455,
                120_826_105,
                137_031_717,
                146_696_378,
                154_610_809,
            ],
        ),
    ];

    #[test]
    fn ple_sequence_hasher_matches_cpp_golden_vectors_192_of_192() {
        let mut hasher = PleSequenceHasher::default_qwen4().expect("default_qwen4");
        let seq: Vec<u32> = PLE_GOLDEN.iter().map(|(tok, _)| *tok).collect();
        let got = hasher.step_sequence(&seq).expect("step_sequence");
        for (idx, (_, expected)) in PLE_GOLDEN.iter().enumerate() {
            assert_eq!(got[idx], *expected, "mismatch at seq index {idx}");
        }
    }

    #[test]
    fn ple_host_engine_32k_lut_0ulp_parity_35b_and_125b() {
        let dir = test_scratch_dir("format_ple_engine");
        let (mult, mask) = trellis_w15_pair(64).unwrap();
        let unit_lut = build_trellis_w15_unit_lut(mult, mask).expect("unit lut");

        for (head_dim, code_bytes) in [(128usize, 64usize), (160usize, 80usize)] {
            let total_rows = 64usize;
            let mut mu_fp8 = vec![0u8; 16 * head_dim];
            for (i, b) in mu_fp8.iter_mut().enumerate() {
                let v = ((i * 37 + 13) & 0x7E) as u8;
                *b = v;
            }
            let hdr = Q4Ples1Header {
                path: dir.join(format!("ple_{head_dim}.bin")),
                version: Q4PLES1_VERSION,
                num_heads: 16,
                head_dim,
                window_l: Q4PLES1_WINDOW_L,
                code_bits: code_bytes * 8,
                code_bytes,
                scale_bits: ple::Q4PLES1_SCALE_BITS,
                flags: Q4PLES1_FLAG_MEAN_FP8
                    | Q4PLES1_FLAG_VALIN_UNIT_NORM
                    | Q4PLES1_FLAG_UNIFORM_F,
                total_rows,
                codes_offset: Q4Ples1Header::codes_base_offset(head_dim),
                scales_offset: Q4Ples1Header::codes_base_offset(head_dim) + total_rows * code_bytes,
                trellis_digest: TRELLIS_W15_DIGEST_U32,
                weight_scale: 1.0,
                meta_crc32: 0,
                head_mult_mask: [(mult, mask); 16],
                head_mean_fp8: mu_fp8.clone(),
                head_mean_scale: [0.05; 16],
                head_scale_lo_step: [(-3.5, 0.02); 16],
            };
            let mut codes = vec![0u8; total_rows * code_bytes];
            for (i, b) in codes.iter_mut().enumerate() {
                *b = ((i * 73 + 19) & 0xFF) as u8;
            }
            let scales: Vec<u8> = (0..total_rows)
                .map(|r| ((r * 17 + 5) & 0xFF) as u8)
                .collect();
            let blob = hdr.serialize_split_planes(&codes, &scales).unwrap();
            std::fs::write(&hdr.path, &blob).unwrap();

            // SAFETY: test-owned scratch table stays unmodified while mapped.
            let engine = unsafe { PleHostEngine::open(&hdr.path) }.expect("open engine");
            assert_eq!(engine.unique_lut_count(), 1);
            assert_eq!(engine.embed_dim(), 16 * head_dim);

            // Build 48 tokens (triggers rayon parallel batch path >= 32) and verify 0-ULP vs single + bit ref.
            let batch_rows: Vec<[i64; 16]> = (0..48usize)
                .map(|t| std::array::from_fn(|h| ((t * 7 + h * 3) % total_rows) as i64))
                .collect();
            let batch_bf16 = engine.decode_batch_bf16(&batch_rows).expect("batch bf16");
            let mut single_bf16 = vec![0u16; 16 * head_dim];
            for (t, rows16) in batch_rows.iter().enumerate() {
                engine
                    .decode_token_bf16_into(rows16, &mut single_bf16)
                    .expect("single token");
                assert_eq!(
                    &batch_bf16[t * 16 * head_dim..(t + 1) * 16 * head_dim],
                    single_bf16.as_slice()
                );
            }

            // Independent bit-level reference check matching q4ples1_cpu.cpp test 4.
            let row0 = batch_rows[0][0] as usize;
            let src = &codes[row0 * code_bytes..(row0 + 1) * code_bytes];
            let code_bits = (code_bytes * 8) as isize;
            let get_bit = |idx: isize| -> u32 {
                let b = idx.rem_euclid(code_bits) as usize;
                ((u32::from(src[b / 8])) >> (7 - (b % 8))) & 1
            };
            let mut q = vec![0.0f64; head_dim];
            let mut nsq = 0.0f64;
            for (d, q_slot) in q.iter_mut().enumerate().take(head_dim) {
                let end_bit = (((d + 1) * (code_bytes * 8)) / head_dim) as isize;
                let mut st = 0u32;
                for k in 0..15isize {
                    st = (st << 1) | get_bit(end_bit - 15 + k);
                }
                *q_slot = f64::from(unit_lut[st as usize]);
                nsq += *q_slot * *q_slot;
            }
            let denom = nsq.sqrt().max(1e-12);
            let alpha = f64::from((-3.5f32 + f32::from(scales[row0]) * 0.02f32).exp());
            for d in 0..head_dim {
                let mu = f64::from(fp8_e4m3fn_to_f32(mu_fp8[d]) * 0.05f32);
                let rec = (mu + alpha * (q[d] / denom)) as f32;
                assert_eq!(batch_bf16[d], f32_to_bf16_u16(rec));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_host_engine_decodes_head_dim_288_without_panic() {
        let dir = test_scratch_dir("format_ple_hd288");
        let (mult, mask) = trellis_w15_pair(64).unwrap();
        let head_dim = 288usize;
        // Exercise both code_bytes <= 256 (144) and code_bytes > 256 (288) dynamic scratch paths.
        for code_bytes in [144usize, 288usize] {
            let total_rows = 8usize;
            let mu_fp8: Vec<u8> = (0..16 * head_dim)
                .map(|i| ((i * 29 + 7) & 0x7E) as u8)
                .collect();
            let hdr = Q4Ples1Header {
                path: dir.join(format!("ple_hd288_cb{code_bytes}.bin")),
                version: Q4PLES1_VERSION,
                num_heads: 16,
                head_dim,
                window_l: Q4PLES1_WINDOW_L,
                code_bits: code_bytes * 8,
                code_bytes,
                scale_bits: ple::Q4PLES1_SCALE_BITS,
                flags: Q4PLES1_FLAG_MEAN_FP8
                    | Q4PLES1_FLAG_VALIN_UNIT_NORM
                    | Q4PLES1_FLAG_UNIFORM_F,
                total_rows,
                codes_offset: Q4Ples1Header::codes_base_offset(head_dim),
                scales_offset: Q4Ples1Header::codes_base_offset(head_dim) + total_rows * code_bytes,
                trellis_digest: TRELLIS_W15_DIGEST_U32,
                weight_scale: 1.0,
                meta_crc32: 0,
                head_mult_mask: [(mult, mask); 16],
                head_mean_fp8: mu_fp8.clone(),
                head_mean_scale: [0.04; 16],
                head_scale_lo_step: [(-3.2, 0.025); 16],
            };
            let codes: Vec<u8> = (0..total_rows * code_bytes)
                .map(|i| ((i * 53 + 11) & 0xFF) as u8)
                .collect();
            let scales: Vec<u8> = (0..total_rows)
                .map(|r| ((r * 23 + 9) & 0xFF) as u8)
                .collect();
            let blob = hdr.serialize_split_planes(&codes, &scales).unwrap();
            std::fs::write(&hdr.path, &blob).unwrap();

            // SAFETY: test-owned scratch table stays unmodified while mapped.
            let engine =
                unsafe { PleHostEngine::open_lazy(&hdr.path) }.expect("open hd=288 engine");
            engine.warm_pages();
            assert_eq!(engine.embed_dim(), 16 * head_dim);
            let rows16: [i64; 16] = std::array::from_fn(|h| (h % total_rows) as i64);
            let mut got = vec![0u16; 16 * head_dim];
            engine
                .decode_token_bf16_into(&rows16, &mut got)
                .expect("decode hd=288 without panic");

            for h in 0..16usize {
                let row = rows16[h] as usize;
                let expected = decode_q4ples1_row_bf16_u16(
                    &codes[row * code_bytes..(row + 1) * code_bytes],
                    scales[row],
                    head_dim,
                    mult,
                    mask,
                    -3.2,
                    0.025,
                    &mu_fp8[h * head_dim..(h + 1) * head_dim],
                    0.04,
                    hdr.flags,
                )
                .expect("ref decode hd=288");
                assert_eq!(&got[h * head_dim..(h + 1) * head_dim], expected.as_slice());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_rejects_negative_offsets_shape_overflow_and_byte_mismatch() {
        let dir = test_scratch_dir("format_st_adversarial");
        let write_raw_hdr = |name: &str, hdr_json: &str, payload: &[u8]| -> PathBuf {
            let sub = dir.join(name);
            std::fs::create_dir_all(&sub).unwrap();
            let hb = hdr_json.as_bytes();
            let mut blob = Vec::with_capacity(8 + hb.len() + payload.len());
            blob.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            blob.extend_from_slice(hb);
            blob.extend_from_slice(payload);
            std::fs::write(sub.join("bad.safetensors"), &blob).unwrap();
            sub
        };

        // 1. Negative start offset
        let neg_off = write_raw_hdr(
            "neg_off",
            r#"{"w":{"dtype":"U16","shape":[2],"data_offsets":[-4,0]}}"#,
            &[0u8; 8],
        );
        assert!(open_dir(&neg_off).is_err());

        // 2. Inverted data_offsets [8, 4]
        let inv_off = write_raw_hdr(
            "inv_off",
            r#"{"w":{"dtype":"U16","shape":[2],"data_offsets":[8,4]}}"#,
            &[0u8; 16],
        );
        assert!(open_dir(&inv_off).is_err());

        // 3. Out-of-bounds end offset > file_len - data_off
        let oob_off = write_raw_hdr(
            "oob_off",
            r#"{"w":{"dtype":"U16","shape":[4],"data_offsets":[0,8]}}"#,
            &[0u8; 4],
        );
        assert!(open_dir(&oob_off).is_err());

        // 4. Negative shape dimension
        let neg_dim = write_raw_hdr(
            "neg_dim",
            r#"{"w":{"dtype":"U16","shape":[-1,4],"data_offsets":[0,8]}}"#,
            &[0u8; 8],
        );
        assert!(open_dir(&neg_dim).is_err());

        // 5. Shape multiplication overflow (usize::MAX * 2)
        let ovf_dim = write_raw_hdr(
            "ovf_dim",
            r#"{"w":{"dtype":"U16","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#,
            &[0u8; 8],
        );
        assert!(open_dir(&ovf_dim).is_err());

        // 6. Shape * elem_bytes mismatch against data_offsets span
        let mismatch = write_raw_hdr(
            "mismatch",
            r#"{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,4]}}"#,
            &[0u8; 8],
        );
        assert!(open_dir(&mismatch).is_err());

        // 7. Duplicate tensor key across shards must fail closed instead of silently overwriting.
        let dup_dir = dir.join("dup_shards");
        std::fs::create_dir_all(&dup_dir).unwrap();
        write_test_safetensors(
            &dup_dir.join("a.safetensors"),
            &[("w", "BF16", &[2], &[0u8; 4])],
        );
        write_test_safetensors(
            &dup_dir.join("b.safetensors"),
            &[("w", "BF16", &[2], &[1u8; 4])],
        );
        let dup_err = open_dir(&dup_dir).expect_err("duplicate tensor across shards must fail");
        assert!(
            dup_err.to_string().contains("duplicate tensor"),
            "{dup_err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn q4ples1_open_lazy_validates_mapped_length_and_embed_checks_affine_dtypes() {
        let dir = test_scratch_dir("assets_ple_embed_checks");

        // 1. Q4Ples1Table::open_lazy validates header bounds against the single mapped buffer.
        let head_dim = 128usize;
        let code_bytes = 32usize;
        let total_rows = 4usize;
        let codes_off = Q4Ples1Header::codes_base_offset(head_dim);
        let hdr = Q4Ples1Header {
            path: dir.join("ple_trunc.bin"),
            version: Q4PLES1_VERSION,
            num_heads: 16,
            head_dim,
            window_l: Q4PLES1_WINDOW_L,
            code_bits: code_bytes * 8,
            code_bytes,
            scale_bits: 8,
            flags: Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F,
            total_rows,
            codes_offset: codes_off,
            scales_offset: codes_off + total_rows * code_bytes,
            trellis_digest: TRELLIS_W15_DIGEST_U32,
            weight_scale: 1.0,
            meta_crc32: 0,
            head_mult_mask: [TRELLIS_W15[0]; 16],
            head_mean_fp8: vec![0u8; 16 * head_dim],
            head_mean_scale: [0.05; 16],
            head_scale_lo_step: [(-3.0, 0.02); 16],
        };
        let blob = hdr
            .serialize_split_planes(&vec![0u8; total_rows * code_bytes], &vec![0u8; total_rows])
            .unwrap();
        std::fs::write(&hdr.path, &blob[..blob.len() - 1]).unwrap();
        // SAFETY: test-owned scratch file stays unmodified while mapped.
        let trunc_err = unsafe { Q4Ples1Table::open_lazy(&hdr.path) }
            .expect_err("truncated Q4PLES1 table must fail on open_lazy");
        assert!(
            trunc_err.to_string().contains("exceeds file length"),
            "{trunc_err}"
        );

        // 2. EmbedHostTable::from_store enforces U32 weight + BF16 scales/biases dtypes.
        let w_bytes = vec![0u8; 2 * 4 * 4]; // [2, 4] U32/F32 = 32 bytes (4-bit gs=32 => d=32, ng=1)
        let sb_bytes = vec![0u8; 2 * 2]; // [2, 1] BF16/F16 = 4 bytes
        for (tag, w_dt, s_dt, b_dt, expect_ok) in [
            ("valid", "U32", "BF16", "BF16", true),
            ("bad_w", "F32", "BF16", "BF16", false),
            ("bad_s", "U32", "F16", "BF16", false),
            ("bad_b", "U32", "BF16", "F16", false),
        ] {
            let sub = dir.join(tag);
            std::fs::create_dir_all(&sub).unwrap();
            write_test_safetensors(
                &sub.join("embed.safetensors"),
                &[
                    ("emb.weight", w_dt, &[2, 4], &w_bytes),
                    ("emb.scales", s_dt, &[2, 1], &sb_bytes),
                    ("emb.biases", b_dt, &[2, 1], &sb_bytes),
                ],
            );
            let store = open_dir(&sub).unwrap();
            let res = EmbedHostTable::from_store(&store, "emb", Some(32));
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "case {tag} ({w_dt}/{s_dt}/{b_dt}): {res:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checked_arithmetic_rejects_overflow_in_assets_constructors() {
        let bf16_err = EmbedHostTable::from_bf16_rows(Vec::new(), usize::MAX, 2)
            .expect_err("BF16 shape overflow must fail closed");
        assert!(bf16_err.to_string().contains("overflow"), "{bf16_err}");

        let aff_err =
            EmbedHostTable::from_affine(Vec::new(), Vec::new(), Vec::new(), usize::MAX, 32, 4, 32)
                .expect_err("affine shape overflow must fail closed");
        assert!(aff_err.to_string().contains("overflow"), "{aff_err}");

        let table = EmbedHostTable::from_bf16_rows(vec![0u16; 8], 2, 4).unwrap();
        let mut out = [0.0f32; 4];
        let hc_err = table
            .lookup_one_hc_f32(0, usize::MAX, &mut out)
            .expect_err("lookup_one_hc_f32 overflow must fail closed");
        assert!(hc_err.to_string().contains("overflow"), "{hc_err}");

        let huge_mul128 = (usize::MAX / 128) * 128;
        let stq_err = StqTensorDescriptor::new("huge", huge_mul128, huge_mul128, 64)
            .expect_err("StqTensorDescriptor byte length overflow must fail closed");
        assert!(stq_err.to_string().contains("overflow"), "{stq_err}");

        let mut hdr = Q4Ples1Header {
            path: PathBuf::new(),
            version: 1,
            num_heads: 16,
            head_dim: usize::MAX,
            window_l: 15,
            code_bits: 4,
            code_bytes: 0,
            scale_bits: 8,
            flags: 0,
            total_rows: 0,
            codes_offset: 0,
            scales_offset: 0,
            trellis_digest: 0,
            weight_scale: 1.0,
            meta_crc32: 0,
            head_mult_mask: [(0, 0); 16],
            head_mean_fp8: Vec::new(),
            head_mean_scale: [0.0; 16],
            head_scale_lo_step: [(0.0, 0.0); 16],
        };
        let ple_err = hdr
            .serialize_split_planes(&[], &[])
            .expect_err("Q4PLES1 head_mean_fp8 size overflow must fail closed");
        assert!(ple_err.to_string().contains("overflow"), "{ple_err}");

        hdr.head_dim = 128;
        hdr.head_mean_fp8 = vec![0u8; 16 * 128];
        hdr.total_rows = usize::MAX;
        hdr.code_bytes = 2;
        let ple_codes_err = hdr
            .serialize_split_planes(&[], &[])
            .expect_err("Q4PLES1 codes size overflow must fail closed");
        assert!(
            ple_codes_err.to_string().contains("overflow"),
            "{ple_codes_err}"
        );
    }

    #[test]
    fn plan_code_shards_supports_6bit_5_shard_ple_and_rejects_over_limit() {
        // Recipe B Qwen4-35B u_6p10_f6 PLE: 160,003,086 rows x 96 code_bytes (~15.36 GB -> 5 shards).
        let (shard_rows, num_shards) =
            plan_code_shards(160_003_086, 96).expect("6-bit 35B PLE must plan within max shards");
        assert_eq!(num_shards, 5);
        assert_eq!(shard_rows % ple::Q4PLES1_PAGE_ALIGN, 0);
        assert!(shard_rows * 96 <= ple::Q4PLES1_MAX_SHARD_BYTES);
        assert!(shard_rows * num_shards >= 160_003_086);

        // 8-bit 35B PLE: 160,003,086 rows x 128 code_bytes (~20.48 GB -> 6 shards).
        let (_, num_shards_8b) =
            plan_code_shards(160_003_086, 128).expect("8-bit 35B PLE must plan within max shards");
        assert_eq!(num_shards_8b, 6);

        // Exceeding 8 shards (>28.8 GB) must still fail closed.
        let err = plan_code_shards(320_000_000, 128)
            .expect_err("tables requiring > Q4PLES1_MAX_SHARDS must fail closed");
        assert!(err.to_string().contains("requires"), "{err}");

        // Row counts exceeding u32::MAX must fail closed before 32-bit shader indexing.
        let row_err = plan_code_shards((u32::MAX as usize) + 1, 3)
            .expect_err("total_rows > u32::MAX must fail closed");
        assert!(row_err.to_string().contains("32-bit"), "{row_err}");
    }

    #[test]
    fn q4ples1_rejects_zero_scale_step() {
        let vec_ple = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../format/vectors/minimal_checkpoint/ple_table.bin");
        let mut raw = std::fs::read(&vec_ple).expect("read vector ple");
        assert!(Q4Ples1Header::parse_bytes(vec_ple.clone(), &raw, raw.len() as u64).is_ok());
        let step_off = 64 + 16 * (8 + 128) + 16 * 4 + 4;
        raw[step_off..step_off + 4].copy_from_slice(&0.0f32.to_le_bytes());
        let crc = erallm_format::crc32_ieee(&raw[64..2432]);
        raw[56..60].copy_from_slice(&crc.to_le_bytes());
        let err = Q4Ples1Header::parse_bytes(vec_ple, &raw, raw.len() as u64)
            .expect_err("step == 0.0 must fail closed");
        assert!(err.to_string().contains("invalid scale params"), "{err}");
    }
}
