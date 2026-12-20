use super::{
    checked_embed_bits, checked_tensor_range, emb_bits, try_resolve, validate_tensor_payload_len,
    EmbBitsTestGuard, Store, TInfo, EMB, EMB_BASE, EMB_BITS,
};
use erallm_runtime::fixtures::{
    cleanup, qwen4_checkpoint, qwen4_embed_checkpoint, read_manifest, scratch_dir, write_manifest,
    write_safetensors, EMBED_SHARD,
};
use erallm_runtime::CheckpointConfig;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

fn write_raw_safetensors(path: &Path, header_json: &str, payload_len: usize) {
    let hb = header_json.as_bytes();
    let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hb);
    raw.resize(raw.len() + payload_len, 0u8);
    std::fs::write(path, raw).expect("write raw safetensors");
}

fn declared_raw_bf16_checkpoint(name: &str, shape: &[usize]) -> (PathBuf, PathBuf) {
    let dir = qwen4_checkpoint(name);
    let _ = std::fs::remove_file(dir.join("weights_00001.bin"));
    let mut manifest = read_manifest(&dir);
    manifest["tensors"] = serde_json::json!({
        "layers.0.norm": {
            "codec": "raw",
            "dtype": "BF16",
            "shape": shape,
            "shard": EMBED_SHARD
        }
    });
    write_manifest(&dir, &manifest);
    let shard = dir.join(EMBED_SHARD);
    (dir, shard)
}

#[test]
fn validate_tensor_payload_len_checks_dtype_overflow_and_exact_span() {
    assert!(validate_tensor_payload_len("BF16", &[2], 4).is_ok());
    assert!(validate_tensor_payload_len("U8", &[], 1).is_ok());
    assert!(validate_tensor_payload_len("F32", &[0, 4], 0).is_ok());

    let short = validate_tensor_payload_len("BF16", &[2], 2).unwrap_err();
    assert!(short.contains("byte len 2 != expected 4"), "{short}");
    let overlong = validate_tensor_payload_len("BF16", &[2], 6).unwrap_err();
    assert!(overlong.contains("byte len 6 != expected 4"), "{overlong}");
    let elem_ovf = validate_tensor_payload_len("U8", &[1usize << 40, 1usize << 40], 0).unwrap_err();
    assert!(elem_ovf.contains("element count overflow"), "{elem_ovf}");
    let byte_ovf = validate_tensor_payload_len("BF16", &[(usize::MAX / 2) + 1], 0).unwrap_err();
    assert!(byte_ovf.contains("byte size overflow"), "{byte_ovf}");
    let unk = validate_tensor_payload_len("CUSTOM_Q3", &[2], 4).unwrap_err();
    assert!(unk.contains("unsupported dtype 'CUSTOM_Q3'"), "{unk}");
}

#[test]
fn declared_store_enforces_exact_payload_len_while_filtered_overlay_opts_out() {
    let (dir, shard) = declared_raw_bf16_checkpoint("metal_st_payload_len", &[2]);

    // 1. Valid exact payload span passes both try_open and try_open_checkpoint.
    write_raw_safetensors(
        &shard,
        r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#,
        4,
    );
    let ckpt = Arc::new(CheckpointConfig::open(&dir).expect("open valid manifest"));
    let st_open = Store::try_open(&dir).expect("exact span passes try_open");
    assert_eq!(st_open.bytes("layers.0.norm").len(), 4);
    let st_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .expect("exact span passes try_open_checkpoint");
    assert_eq!(st_ckpt.bytes("layers.0.norm").len(), 4);
    drop((st_open, st_ckpt));

    // 2. Short-but-in-bounds span ([0, 2] for BF16 [2], needs 4 B) is rejected by declared openers.
    let short_hdr = r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,2]}}"#;
    write_raw_safetensors(&shard, short_hdr, 8);
    let err_open = Store::try_open(&dir).err().expect("short span rejected");
    assert!(err_open.contains("byte len 2 != expected 4"), "{err_open}");
    let err_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .err()
        .expect("short span rejected by try_open_checkpoint");
    assert!(err_ckpt.contains("byte len 2 != expected 4"), "{err_ckpt}");

    // 3. Overlong-but-in-bounds span ([0, 6] for BF16 [2]) is rejected by declared openers.
    write_raw_safetensors(
        &shard,
        r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,6]}}"#,
        8,
    );
    let err_over = Store::try_open(&dir).err().expect("overlong span rejected");
    assert!(err_over.contains("byte len 6 != expected 4"), "{err_over}");
    let err_over_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .err()
        .expect("overlong span rejected by try_open_checkpoint");
    assert!(
        err_over_ckpt.contains("byte len 6 != expected 4"),
        "{err_over_ckpt}"
    );

    // 4. Shape element-count overflow, byte-size overflow, and unknown dtype fail cleanly (no panic).
    let huge_dim = 1usize << 40;
    write_raw_safetensors(
        &shard,
        &format!(
            r#"{{"layers.0.norm":{{"dtype":"U8","shape":[{huge_dim},{huge_dim}],"data_offsets":[0,0]}}}}"#
        ),
        8,
    );
    let err_ovf = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .err()
        .expect("shape mul overflow rejected");
    assert!(err_ovf.contains("element count overflow"), "{err_ovf}");

    let half_max_plus_1 = (usize::MAX / 2) + 1;
    write_raw_safetensors(
        &shard,
        &format!(
            r#"{{"layers.0.norm":{{"dtype":"BF16","shape":[{half_max_plus_1}],"data_offsets":[0,0]}}}}"#
        ),
        8,
    );
    let err_bovf = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .err()
        .expect("byte size overflow rejected");
    assert!(err_bovf.contains("byte size overflow"), "{err_bovf}");

    let custom_hdr = r#"{"layers.0.norm":{"dtype":"CUSTOM_F4","shape":[2],"data_offsets":[0,4]}}"#;
    write_raw_safetensors(&shard, custom_hdr, 8);
    let err_dtype = Store::try_open(&dir).err().expect("unknown dtype rejected");
    assert!(
        err_dtype.contains("unsupported dtype 'CUSTOM_F4'"),
        "{err_dtype}"
    );

    // 5. Filtered research overlay path (no native v1 manifest) explicitly opts out
    //    (`validate_payload_len = false`), while still enforcing offset-bounds checks.
    let ov_dir = erallm_runtime::fixtures::scratch_dir("metal_st_overlay_len");
    let ov_shard = ov_dir.join("overlay.safetensors");
    write_raw_safetensors(&ov_shard, custom_hdr, 8);
    let filtered_custom = Store::try_open_filtered(&ov_dir, vec![ov_shard.clone()], &|_, _| true)
        .expect("filtered overlay allows custom research dtype");
    assert_eq!(filtered_custom.bytes("layers.0.norm").len(), 4);
    drop(filtered_custom);

    write_raw_safetensors(&ov_shard, short_hdr, 8);
    let filtered_short = Store::try_open_filtered(&ov_dir, vec![ov_shard.clone()], &|_, _| true)
        .expect("filtered overlay opts out of strict payload-length equality");
    assert_eq!(filtered_short.bytes("layers.0.norm").len(), 2);
    drop(filtered_short);

    // Bounds / inverted offsets are still rejected on the filtered path.
    write_raw_safetensors(
        &ov_shard,
        r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[6,2]}}"#,
        8,
    );
    let err_inv = Store::try_open_filtered(&ov_dir, vec![ov_shard], &|_, _| true)
        .err()
        .expect("filtered overlay still rejects inverted offsets");
    assert!(err_inv.contains("inverted data_offsets"), "{err_inv}");

    cleanup(&ov_dir);
    cleanup(&dir);
}

#[test]
fn checked_tensor_range_rejects_wrapping_and_oob_offsets() {
    assert_eq!(checked_tensor_range(1024, 16, 0, 100).unwrap(), (24, 124));
    // Short-but-in-bounds spans remain accepted by checked_tensor_range.
    assert_eq!(checked_tensor_range(1024, 16, 0, 2).unwrap(), (24, 26));
    assert_eq!(
        checked_tensor_range(4, 0, 0, 0).unwrap_err(),
        "file len 4 < 8-byte safetensors header"
    );
    assert_eq!(
        checked_tensor_range(1024, u64::MAX, 0, 0).unwrap_err(),
        format!("header end 8 + {} overflows usize", u64::MAX)
    );
    assert_eq!(
        checked_tensor_range(1024, 2000, 0, 0).unwrap_err(),
        "header end 2008 exceeds file len 1024"
    );
    assert_eq!(
        checked_tensor_range(1024, 16, u64::MAX - 8, u64::MAX).unwrap_err(),
        format!("start offset 24 + {} overflows usize", u64::MAX - 8)
    );
    assert_eq!(
        checked_tensor_range(1024, 16, 0, u64::MAX - 8).unwrap_err(),
        format!("end offset 24 + {} overflows usize", u64::MAX - 8)
    );
    assert_eq!(
        checked_tensor_range(1024, 16, 64, 32).unwrap_err(),
        "inverted data_offsets [64, 32]"
    );
    assert_eq!(
        checked_tensor_range(1024, 16, 0, 1001).unwrap_err(),
        "byte range [24..1025] exceeds file len 1024"
    );
}

#[test]
fn checked_embed_bits_rejects_overflow_div_zero_and_non_exact_ratios() {
    assert_eq!(checked_embed_bits(&[16, 32], &[16, 4]).unwrap(), 4);
    assert_eq!(checked_embed_bits(&[16, 64], &[16, 4]).unwrap(), 8);
    // Overflow in s.shape[1] * 64 (would wrap to 0 and panic on div-by-zero in release).
    assert!(checked_embed_bits(&[1, 8], &[1, 1usize << 58]).is_err());
    // Overflow in w.shape[1] * 32.
    assert!(checked_embed_bits(&[1, usize::MAX], &[1, 1]).is_err());
    // Non-exact ratio (9 * 32 / 64 = 4.5, must not truncate to 4).
    assert!(checked_embed_bits(&[1, 9], &[1, 1]).is_err());
    // Valid for gs=128 (32*32 / 128 = 8) but not gs=64.
    assert!(checked_embed_bits(&[1, 32], &[1, 1]).is_err());
    assert!(checked_embed_bits(&[1], &[1, 1]).is_err());
    assert!(checked_embed_bits(&[1, 8], &[1, 0]).is_err());

    // End-to-end try_resolve fails cleanly without panicking on wrapping scales shape.
    let mut all = HashMap::new();
    all.insert(
        format!("{EMB}weight"),
        vec![TInfo {
            dtype: "U32".into(),
            shape: vec![1, 8],
            file: 0,
            start: 0,
            end: 32,
        }],
    );
    all.insert(
        format!("{EMB}scales"),
        vec![TInfo {
            dtype: "BF16".into(),
            shape: vec![1, 1usize << 58],
            file: 0,
            start: 32,
            end: 34,
        }],
    );
    let err = try_resolve(Path::new("."), &[PathBuf::from("shard.safetensors")], all)
        .expect_err("wrapping scales shape must return Err, not panic");
    assert!(err.contains("embed_tokens"), "{err}");
}

#[test]
fn try_open_checkpoint_detects_emb_bits_without_mutating_global() {
    let _guard = EmbBitsTestGuard::set(8);
    let dir = qwen4_embed_checkpoint("metal_st_emb_bits_no_mutate", 4, 248_320);
    let ckpt = Arc::new(CheckpointConfig::open(&dir).expect("open valid embed checkpoint"));

    let store = Store::try_open_checkpoint(Arc::clone(&ckpt))
        .expect("try_open_checkpoint opens 4-bit embed_tokens");
    assert_eq!(store.emb_bits, Some(4));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(emb_bits(), 8);
    drop(store);

    // Standalone CLI path (`try_open`) keeps publishing `EMB_BITS`.
    let legacy = Store::try_open(&dir).expect("try_open opens 4-bit embed_tokens");
    assert_eq!(legacy.emb_bits, Some(4));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    assert_eq!(emb_bits(), 4);
    drop(legacy);

    cleanup(&dir);
}

#[test]
fn try_open_rejects_raw_embed_triplet_alias_without_mutating_emb_bits() {
    let _guard = EmbBitsTestGuard::set(4);
    let dir = qwen4_checkpoint("metal_st_raw_embed_alias");
    let _ = std::fs::remove_file(dir.join("weights_00001.bin"));

    // Three separate `raw` tensors matching 4-bit g128 (ratio-aliases 8-bit g64):
    // U32 weight [16, 256], BF16 scales/biases [16, 16], with EMB_BASE absent from manifest.
    let w_bytes = vec![0u8; 16 * 256 * 4];
    let sb_bytes = vec![0u8; 16 * 16 * 2];
    let w_key = format!("{EMB}weight");
    let s_key = format!("{EMB}scales");
    let b_key = format!("{EMB}biases");
    let shard = dir.join(EMBED_SHARD);
    write_safetensors(
        &shard,
        &[
            (&w_key, "U32", &[16, 256], &w_bytes),
            (&s_key, "BF16", &[16, 16], &sb_bytes),
            (&b_key, "BF16", &[16, 16], &sb_bytes),
        ],
    );
    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["topology"]["vocab_size"] = serde_json::json!(16);
    manifest["architecture"]["topology"]["ple_eos_token_id"] = serde_json::json!(15);
    manifest["tensors"] = serde_json::json!({
        w_key.clone(): { "codec": "raw", "dtype": "U32", "shape": [16, 256], "shard": EMBED_SHARD },
        s_key.clone(): { "codec": "raw", "dtype": "BF16", "shape": [16, 16], "shard": EMBED_SHARD },
        b_key.clone(): { "codec": "raw", "dtype": "BF16", "shape": [16, 16], "shard": EMBED_SHARD },
    });
    write_manifest(&dir, &manifest);

    // Staged open reconciles the three raw tensors and detects the ratio alias without publishing.
    let staged = Store::try_open_staged(&dir).expect("staged open reconciles raw triplet");
    assert_eq!(staged.emb_bits, Some(8));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    drop(staged);

    // Standalone `try_open` and manifest-backed `try_open_filtered` must fail closed without mutating EMB_BITS.
    let err_open = Store::try_open(&dir)
        .err()
        .expect("try_open must reject raw embed triplet lacking EMB_BASE affine g64");
    assert!(
        err_open.contains("missing affine manifest declaration") && err_open.contains(EMB_BASE),
        "{err_open}"
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    assert_eq!(emb_bits(), 4);

    let err_filt = Store::try_open_filtered(&dir, vec![shard.clone()], &|_, _| true)
        .err()
        .expect("manifest-backed try_open_filtered must also reject missing EMB_BASE");
    assert!(
        err_filt.contains("missing affine manifest declaration") && err_filt.contains(EMB_BASE),
        "{err_filt}"
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

    // Present but malformed `manifest.json` MUST fail closed on both filtered openers instead of
    // silently degrading to non-manifest raw fallback and publishing EMB_BITS.
    std::fs::write(
        dir.join(erallm_runtime::checkpoint::MANIFEST_FILE),
        b"{not valid json",
    )
    .unwrap();
    let err_bad = Store::try_open_filtered(&dir, vec![shard.clone()], &|_, _| true)
        .err()
        .expect("malformed manifest must fail closed in try_open_filtered");
    assert!(err_bad.contains("checkpoint "), "{err_bad}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    let err_bad_staged = Store::try_open_filtered_staged(&dir, vec![shard], &|_, _| true)
        .err()
        .expect("malformed manifest must fail closed in try_open_filtered_staged");
    assert!(err_bad_staged.contains("checkpoint "), "{err_bad_staged}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

    // Raw shard directory WITHOUT a manifest continues to open via `try_open_filtered`.
    let raw_dir = scratch_dir("metal_st_no_manifest_raw_embed");
    let raw_shard = raw_dir.join("embed.safetensors");
    let w8 = vec![0u8; 16 * 512 * 4];
    let sb8 = vec![0u8; 16 * 32 * 2];
    write_safetensors(
        &raw_shard,
        &[
            (&w_key, "U32", &[16, 512], &w8),
            (&s_key, "BF16", &[16, 32], &sb8),
            (&b_key, "BF16", &[16, 32], &sb8),
        ],
    );
    let raw_store = Store::try_open_filtered(&raw_dir, vec![raw_shard], &|_, _| true)
        .expect("non-manifest raw shard dir opens via try_open_filtered");
    assert_eq!(raw_store.emb_bits, Some(8));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    drop(raw_store);

    cleanup(&dir);
    cleanup(&raw_dir);
}
