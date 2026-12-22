//! Positive round-trip and fail-closed contract tests for native `erallm-checkpoint` v1.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

mod common;

use erallm_format::{
    crc32_ieee, hex_encode, open_checkpoint, parse_q4ples1_header, sha256_bytes, trellis_w15_pair,
    validate_manifest, validate_q4ples1_file, ArchitectureSpec, AuxContainerSpec, CodecDeclaration,
    EncodedTensorSpec, Manifest, RaggedGroupSpec, CHECKPOINT_FORMAT_ID, CHECKPOINT_FORMAT_VERSION,
    CODEBOOK_DIGEST_PREFIX, CODEBOOK_DIGEST_SHA256, CODEBOOK_DIGEST_U32, CODEC_AFFINE, CODEC_RAW,
    CODEC_TRELLIS_W15, CONTAINER_Q4PLES1, Q4PLES1_HEADER_BYTES, Q4PLES1_HEAD_DIM, Q4PLES1_MAGIC,
    Q4PLES1_N_HEADS, Q4PLES1_SCALE_BITS, Q4PLES1_VERSION, WINDOW_BITS,
};
use serde_json::json;

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(name: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit/format_rust_tests")
            .join(format!("{name}_{}", std::process::id()));
        if base.exists() {
            let _ = fs::remove_dir_all(&base);
        }
        fs::create_dir_all(&base).expect("create repo-local test dir");
        Self { path: base }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn pack_q4ples1_bytes(code_bits: u16, total_rows: u64, rate_n: usize) -> Vec<u8> {
    let (mult, mask) = trellis_w15_pair(rate_n).expect("valid rate_n");
    let n_heads = usize::from(Q4PLES1_N_HEADS);
    let head_dim = usize::from(Q4PLES1_HEAD_DIM);
    let code_bytes = code_bits / 8;

    let mut meta = Vec::with_capacity(n_heads * (8 + head_dim + 4 + 8));
    for _ in 0..n_heads {
        meta.extend_from_slice(&mult.to_le_bytes());
        meta.extend_from_slice(&mask.to_le_bytes());
    }
    for h in 0..n_heads {
        for j in 0..head_dim {
            meta.push(((h + j) & 0x3f) as u8);
        }
    }
    for h in 0..n_heads {
        let sc: f32 = 0.05 * ((h + 1) as f32);
        meta.extend_from_slice(&sc.to_le_bytes());
    }
    for h in 0..n_heads {
        let lo: f32 = -2.0 + 0.01 * (h as f32);
        let step: f32 = 0.05;
        meta.extend_from_slice(&lo.to_le_bytes());
        meta.extend_from_slice(&step.to_le_bytes());
    }

    let codes_offset = (Q4PLES1_HEADER_BYTES + meta.len()) as u64;
    let scales_offset = codes_offset + total_rows * u64::from(code_bytes);
    let crc = crc32_ieee(&meta);

    let mut out = Vec::with_capacity((scales_offset + total_rows) as usize);
    out.extend_from_slice(Q4PLES1_MAGIC);
    out.extend_from_slice(&Q4PLES1_VERSION.to_le_bytes());
    out.extend_from_slice(&Q4PLES1_N_HEADS.to_le_bytes());
    out.extend_from_slice(&Q4PLES1_HEAD_DIM.to_le_bytes());
    out.extend_from_slice(&(WINDOW_BITS as u16).to_le_bytes());
    out.extend_from_slice(&code_bits.to_le_bytes());
    out.extend_from_slice(&code_bytes.to_le_bytes());
    out.extend_from_slice(&Q4PLES1_SCALE_BITS.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&total_rows.to_le_bytes());
    out.extend_from_slice(&codes_offset.to_le_bytes());
    out.extend_from_slice(&scales_offset.to_le_bytes());
    out.extend_from_slice(&CODEBOOK_DIGEST_U32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(out.len(), Q4PLES1_HEADER_BYTES);
    out.extend_from_slice(&meta);
    for i in 0..(total_rows as usize * usize::from(code_bytes)) {
        out.push(((i * 31 + 7) & 0xff) as u8);
    }
    for r in 0..(total_rows as usize) {
        out.push(((r * 13 + 3) & 0xff) as u8);
    }
    out
}

fn sample_topology() -> BTreeMap<String, serde_json::Value> {
    BTreeMap::from([
        ("vocab_size".to_string(), json!(1024)),
        (
            "layer_types".to_string(),
            json!(["linear_attention", "full_attention"]),
        ),
        ("num_experts".to_string(), json!(4)),
        ("num_experts_per_tok".to_string(), json!(2)),
        ("moe_intermediate_size".to_string(), json!(128)),
        ("shared_expert_intermediate_size".to_string(), json!(128)),
        ("head_dim".to_string(), json!(128)),
        ("num_attention_heads".to_string(), json!(2)),
        ("num_key_value_heads".to_string(), json!(1)),
        ("ple_eos_token_id".to_string(), json!(1023)),
        ("ple_layer_ids".to_string(), json!([2])),
        ("rms_norm_eps".to_string(), json!(1e-6)),
    ])
}

fn sample_codecs() -> BTreeMap<String, CodecDeclaration> {
    let mut trellis = CodecDeclaration::default();
    trellis.codebook_digest = Some(CODEBOOK_DIGEST_SHA256.to_string());
    trellis.digest_prefix = Some(CODEBOOK_DIGEST_PREFIX.to_string());
    BTreeMap::from([
        (CODEC_TRELLIS_W15.to_string(), trellis),
        (CODEC_AFFINE.to_string(), CodecDeclaration::default()),
        (CODEC_RAW.to_string(), CodecDeclaration::default()),
    ])
}

fn raw_tensor(shape: Vec<usize>, shard: &str, dtype: &str) -> EncodedTensorSpec {
    let mut v = EncodedTensorSpec::default();
    v.codec = CODEC_RAW.to_string();
    v.shape = shape;
    v.shard = Some(shard.to_string());
    v.dtype = Some(dtype.to_string());
    v
}

fn affine_tensor(shape: Vec<usize>, shard: &str, bits: u8, group_size: usize) -> EncodedTensorSpec {
    let mut v = EncodedTensorSpec::default();
    v.codec = CODEC_AFFINE.to_string();
    v.shape = shape;
    v.shard = Some(shard.to_string());
    v.bits = Some(bits);
    v.group_size = Some(group_size);
    v
}

fn ragged_tensor(shape: Vec<usize>, groups: Vec<RaggedGroupSpec>) -> EncodedTensorSpec {
    let mut v = EncodedTensorSpec::default();
    v.codec = CODEC_TRELLIS_W15.to_string();
    v.shape = shape;
    v.groups = Some(groups);
    v
}

fn rgroup(group_id: usize, count: usize, rate_n: usize, shard: &str) -> RaggedGroupSpec {
    let mut v = RaggedGroupSpec::default();
    v.group_id = group_id;
    v.count = count;
    v.rate_n = rate_n;
    v.shard = shard.to_string();
    v
}

fn sample_tensors() -> BTreeMap<String, EncodedTensorSpec> {
    let gu_groups = vec![
        rgroup(0, 2, 48, "shard_00001.bin"),
        rgroup(1, 2, 64, "shard_00002.bin"),
    ];
    let dn_groups = vec![
        rgroup(0, 1, 32, "shard_00001.bin"),
        rgroup(1, 2, 48, "shard_00002.bin"),
        rgroup(2, 1, 64, "shard_00002.bin"),
    ];
    BTreeMap::from([
        (
            "layers.0.input_layernorm".to_string(),
            raw_tensor(vec![256], "shard_00001.bin", "BF16"),
        ),
        (
            "layers.0.linear_attn.conv1d".to_string(),
            raw_tensor(vec![256, 4, 1], "shard_00001.bin", "BF16"),
        ),
        ("layers.0.mlp.shared_expert.gate_proj".to_string(), {
            let mut v = EncodedTensorSpec::default();
            v.codec = CODEC_TRELLIS_W15.to_string();
            v.rate_n = Some(64);
            v.shape = vec![128, 256];
            v.shard = Some("shard_00001.bin".to_string());
            v
        }),
        (
            "layers.0.mlp.switch_mlp.gate_proj".to_string(),
            ragged_tensor(vec![4, 128, 256], gu_groups.clone()),
        ),
        (
            "layers.0.mlp.switch_mlp.up_proj".to_string(),
            ragged_tensor(vec![4, 128, 256], gu_groups),
        ),
        (
            "layers.0.mlp.switch_mlp.down_proj".to_string(),
            ragged_tensor(vec![4, 256, 128], dn_groups),
        ),
        (
            "lm_head".to_string(),
            affine_tensor(vec![1024, 256], "shard_00001.bin", 8, 64),
        ),
        (
            "mtp.0.proj".to_string(),
            affine_tensor(vec![256, 256], "shard_00002.bin", 4, 128),
        ),
        (
            "layers.0.ple.routing_indices".to_string(),
            raw_tensor(vec![16, 4], "shard_00002.bin", "I64"),
        ),
    ])
}

fn write_full_moe_checkpoint(dir: &Path) -> Manifest {
    let ple_bytes = pack_q4ples1_bytes(256, 16, 64);
    let ple_sha = hex_encode(&sha256_bytes(&ple_bytes));
    fs::write(dir.join("ple_table.bin"), &ple_bytes).expect("write ple_table.bin");

    let aux_containers = BTreeMap::from([("ple".to_string(), {
        let mut v = AuxContainerSpec::default();
        v.container = CONTAINER_Q4PLES1.to_string();
        v.version = u32::from(Q4PLES1_VERSION);
        v.file = "ple_table.bin".to_string();
        v.codec = CODEC_TRELLIS_W15.to_string();
        v.codebook_digest = CODEBOOK_DIGEST_SHA256.to_string();
        v.code_bits = 256;
        v.scale_bits = Q4PLES1_SCALE_BITS;
        v.total_rows = 16;
        v.n_heads = Q4PLES1_N_HEADS;
        v.head_dim = Q4PLES1_HEAD_DIM;
        v.sha256 = Some(ple_sha);
        v
    })]);

    let manifest = {
        let mut v = Manifest::default();
        v.format = CHECKPOINT_FORMAT_ID.to_string();
        v.format_version = CHECKPOINT_FORMAT_VERSION;
        v.architecture = {
            let mut v = ArchitectureSpec::default();
            v.id = "qwen4_moe".to_string();
            v.num_layers = 2;
            v.hidden_size = 256;
            v.topology = sample_topology();
            v
        };
        v.codecs = sample_codecs();
        v.tensors = sample_tensors();
        v.eos_token_ids = vec![248046, 248044];
        v.aux_containers = aux_containers;
        v
    };
    common::write_manifest_safetensors_shards(dir, &manifest);
    let json_text = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    assert!(!json_text
        .to_ascii_lowercase()
        .contains(concat!("spec", "1")));
    fs::write(dir.join("manifest.json"), json_text).expect("write manifest.json");
    manifest
}

#[test]
fn full_moe_affine_raw_q4ples1_roundtrip_passes() {
    let td = TestDir::new("roundtrip");
    let expected = write_full_moe_checkpoint(td.path());
    let loaded = open_checkpoint(td.path()).expect("valid full MoE checkpoint");
    assert_eq!(loaded, expected);

    // Also allow optional sha256 omitted and empty aux_containers.
    let mut no_sha = loaded.clone();
    no_sha.aux_containers.get_mut("ple").expect("ple").sha256 = None;
    validate_manifest(&no_sha, td.path()).expect("aux without sha256 passes");

    let mut empty_aux = loaded;
    empty_aux.aux_containers.clear();
    // Non-empty `ple_layer_ids` requires `aux_containers.ple`.
    assert!(validate_manifest(&empty_aux, td.path()).is_err());
    empty_aux.architecture.topology.remove("ple_layer_ids");
    validate_manifest(&empty_aux, td.path()).expect("empty aux_containers passes without PLE");
}

#[test]
fn rejects_missing_native_v1_required_fields() {
    let td = TestDir::new("missing_fields");
    let _ = write_full_moe_checkpoint(td.path());

    // Missing architecture.topology must fail closed.
    let mut val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(td.path().join("manifest.json")).expect("read"))
            .expect("json");
    val["architecture"]
        .as_object_mut()
        .expect("arch")
        .remove("topology");
    fs::write(
        td.path().join("manifest.json"),
        serde_json::to_string(&val).expect("ser"),
    )
    .expect("write");
    assert!(open_checkpoint(td.path()).is_err());

    // Missing top-level aux_containers must fail closed.
    let _ = write_full_moe_checkpoint(td.path());
    let mut val2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(td.path().join("manifest.json")).expect("read"))
            .expect("json");
    val2.as_object_mut().expect("root").remove("aux_containers");
    fs::write(
        td.path().join("manifest.json"),
        serde_json::to_string(&val2).expect("ser"),
    )
    .expect("write");
    assert!(open_checkpoint(td.path()).is_err());
}

#[test]
fn rejects_codec_and_dense_trellis_violations() {
    let td = TestDir::new("codec_dense_bad");
    let base = write_full_moe_checkpoint(td.path());

    let mut bad = base.clone();
    bad.codecs
        .get_mut(CODEC_TRELLIS_W15)
        .expect("trellis")
        .codebook_digest = None;
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.codecs
        .get_mut(CODEC_AFFINE)
        .expect("affine")
        .codebook_digest = Some(CODEBOOK_DIGEST_SHA256.to_string());
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.codecs.insert("unknown-codec".to_string(), {
        let mut v = CodecDeclaration::default();
        v.codebook_digest = None;
        v.digest_prefix = None;
        v
    });
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.shared_expert.gate_proj")
        .expect("dense")
        .rate_n = Some(63);
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.shared_expert.gate_proj")
        .expect("dense")
        .shape = vec![128, 250];
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base;
    bad.tensors
        .get_mut("layers.0.mlp.shared_expert.gate_proj")
        .expect("dense")
        .rate_n = None;
    assert!(validate_manifest(&bad, td.path()).is_err());
}

#[test]
fn rejects_ragged_moe_violations() {
    let td = TestDir::new("ragged_bad");
    let base = write_full_moe_checkpoint(td.path());

    // Non-contiguous group_id
    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.switch_mlp.down_proj")
        .expect("dn")
        .groups
        .as_mut()
        .expect("g")[1]
        .group_id = 5;
    assert!(validate_manifest(&bad, td.path()).is_err());

    // Sum of counts != num_experts
    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.switch_mlp.down_proj")
        .expect("dn")
        .groups
        .as_mut()
        .expect("g")[0]
        .count = 2;
    assert!(validate_manifest(&bad, td.path()).is_err());

    // G > 32
    let mut bad = base.clone();
    bad.architecture
        .topology
        .insert("num_experts".to_string(), json!(33));
    let many_groups: Vec<RaggedGroupSpec> = (0..33)
        .map(|i| {
            let mut v = RaggedGroupSpec::default();
            v.group_id = i;
            v.count = 1;
            v.rate_n = 32;
            v.shard = "shard_00001.bin".to_string();
            v
        })
        .collect();
    let dn = bad
        .tensors
        .get_mut("layers.0.mlp.switch_mlp.down_proj")
        .expect("dn");
    dn.shape = vec![33, 256, 128];
    dn.groups = Some(many_groups);
    assert!(validate_manifest(&bad, td.path()).is_err());

    // gate_proj vs up_proj group split mismatch
    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.switch_mlp.up_proj")
        .expect("up")
        .groups
        .as_mut()
        .expect("g")[0]
        .rate_n = 32;
    assert!(validate_manifest(&bad, td.path()).is_err());

    // Top-level shard or rate_n alongside groups forbidden
    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.mlp.switch_mlp.down_proj")
        .expect("dn")
        .shard = Some("shard_00001.bin".to_string());
    assert!(validate_manifest(&bad, td.path()).is_err());

    // Unpaired gate_proj without up_proj
    let mut bad = base;
    bad.tensors.remove("layers.0.mlp.switch_mlp.up_proj");
    assert!(validate_manifest(&bad, td.path()).is_err());
}

#[test]
fn rejects_affine_and_raw_violations() {
    let td = TestDir::new("affine_raw_bad");
    let base = write_full_moe_checkpoint(td.path());

    let mut bad = base.clone();
    bad.tensors.get_mut("lm_head").expect("lm").bits = Some(6);
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors.get_mut("lm_head").expect("lm").group_size = Some(16);
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors.get_mut("lm_head").expect("lm").shape = vec![1024, 100];
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors
        .get_mut("layers.0.input_layernorm")
        .expect("norm")
        .dtype = Some("FP8".to_string());
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base;
    bad.tensors
        .get_mut("layers.0.input_layernorm")
        .expect("norm")
        .shape = vec![];
    assert!(validate_manifest(&bad, td.path()).is_err());
}

#[test]
fn rejects_q4ples1_and_path_safety_violations() {
    let td = TestDir::new("q4ples1_bad");
    let base = write_full_moe_checkpoint(td.path());

    // Path traversal on aux file and tensor shard
    let mut bad = base.clone();
    bad.aux_containers.get_mut("ple").expect("ple").file = "../ple_table.bin".to_string();
    assert!(validate_manifest(&bad, td.path()).is_err());

    let mut bad = base.clone();
    bad.tensors.get_mut("lm_head").expect("lm").shard = Some("../shard_00001.bin".to_string());
    assert!(validate_manifest(&bad, td.path()).is_err());

    // Bad magic
    let orig = fs::read(td.path().join("ple_table.bin")).expect("read ple");
    let mut bad_magic = orig.clone();
    bad_magic[0..8].copy_from_slice(b"BADMAGIC");
    fs::write(td.path().join("ple_table.bin"), &bad_magic).expect("write");
    assert!(validate_manifest(&base, td.path()).is_err());

    // Wrong digest_u32
    let mut bad_dig = orig.clone();
    bad_dig[48..52].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    fs::write(td.path().join("ple_table.bin"), &bad_dig).expect("write");
    assert!(validate_manifest(&base, td.path()).is_err());

    // Wrong codes_offset
    let mut bad_off = orig.clone();
    bad_off[32..40].copy_from_slice(&128u64.to_le_bytes());
    fs::write(td.path().join("ple_table.bin"), &bad_off).expect("write");
    assert!(validate_manifest(&base, td.path()).is_err());

    // Corrupt metadata CRC32 (flip 1 bit in metadata)
    let mut bad_crc = orig.clone();
    bad_crc[Q4PLES1_HEADER_BYTES] ^= 0x01;
    fs::write(td.path().join("ple_table.bin"), &bad_crc).expect("write");
    assert!(validate_manifest(&base, td.path()).is_err());

    // SHA-256 mismatch with valid binary
    fs::write(td.path().join("ple_table.bin"), &orig).expect("restore");
    #[cfg_attr(not(unix), allow(clippy::redundant_clone))]
    let mut bad_sha = base.clone();
    bad_sha.aux_containers.get_mut("ple").expect("ple").sha256 = Some("0".repeat(64));
    assert!(validate_manifest(&bad_sha, td.path()).is_err());

    // Symlink rejection on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link = td.path().join("ple_link.bin");
        symlink(td.path().join("ple_table.bin"), &link).expect("create symlink");
        let mut sym = base;
        sym.aux_containers.get_mut("ple").expect("ple").file = "ple_link.bin".to_string();
        assert!(validate_manifest(&sym, td.path()).is_err());
    }
}

#[test]
fn rejects_non_object_and_explicit_null_codec_declarations() {
    let td = TestDir::new("codec_json_strict");
    let _ = write_full_moe_checkpoint(td.path());
    let orig = fs::read_to_string(td.path().join("manifest.json")).expect("read");

    let cases = [
        ("raw", json!([])),
        ("raw", json!({"codebook_digest": null})),
        ("affine", json!({"digest_prefix": null})),
        (
            "trellis-w15",
            json!({"codebook_digest": null, "digest_prefix": CODEBOOK_DIGEST_PREFIX}),
        ),
    ];
    for (codec_key, replacement) in cases {
        let mut val: serde_json::Value = serde_json::from_str(&orig).expect("json");
        val["codecs"][codec_key] = replacement;
        fs::write(
            td.path().join("manifest.json"),
            serde_json::to_string(&val).expect("ser"),
        )
        .expect("write");
        assert!(
            open_checkpoint(td.path()).is_err(),
            "expected error for codecs.{codec_key}"
        );
    }
}

#[test]
fn rejects_q4ples1_reserved_words_and_direct_validate_spec_errors() {
    let td = TestDir::new("q4_direct_reserved");
    let base = write_full_moe_checkpoint(td.path());
    let ple_path = td.path().join("ple_table.bin");
    let ple_spec = base.aux_containers.get("ple").expect("ple").clone();
    let orig = fs::read(&ple_path).expect("read ple");

    // Baseline direct call passes.
    validate_q4ples1_file(&ple_path, &ple_spec).expect("valid direct q4ples1");

    // Non-zero reserved1 (byte 52) and reserved2 (byte 60) must fail closed.
    for offset in [52usize, 60usize] {
        let mut bad_res = orig.clone();
        bad_res[offset..offset + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_q4ples1_header(&bad_res).is_err());
        fs::write(&ple_path, &bad_res).expect("write");
        assert!(validate_q4ples1_file(&ple_path, &ple_spec).is_err());
    }
    fs::write(&ple_path, &orig).expect("restore");

    // Direct call must enforce container, codec, and codebook_digest.
    let mut bad_container = ple_spec.clone();
    bad_container.container = "OTHER".to_string();
    assert!(validate_q4ples1_file(&ple_path, &bad_container).is_err());

    let mut bad_codec = ple_spec.clone();
    bad_codec.codec = CODEC_RAW.to_string();
    assert!(validate_q4ples1_file(&ple_path, &bad_codec).is_err());

    let mut bad_digest = ple_spec;
    bad_digest.codebook_digest = "0".repeat(64);
    assert!(validate_q4ples1_file(&ple_path, &bad_digest).is_err());
}

#[test]
fn rejects_q4ples1_boundary_corruption() {
    let td = TestDir::new("q4_boundary");
    let base = write_full_moe_checkpoint(td.path());
    let ple_path = td.path().join("ple_table.bin");
    let ple_spec = base.aux_containers.get("ple").expect("ple").clone();
    let orig = fs::read(&ple_path).expect("read ple");
    let assert_err = |res: erallm_format::Result<_>, needle: &str| {
        let msg = res.expect_err("expected Q4PLES1 rejection").to_string();
        assert!(msg.contains(needle), "expected `{needle}` in `{msg}`");
    };

    // 1. Truncated header (< Q4PLES1_HEADER_BYTES).
    for trunc_len in [0usize, Q4PLES1_HEADER_BYTES - 1] {
        assert_err(
            parse_q4ples1_header(&orig[..trunc_len]),
            "truncated Q4PLES1 header",
        );
        fs::write(&ple_path, &orig[..trunc_len]).expect("write trunc hdr");
        assert_err(
            validate_q4ples1_file(&ple_path, &ple_spec),
            "truncated Q4PLES1 file",
        );
    }

    // 2. Unsupported header version field (both 0 and version+1) + manifest version.
    for bad_ver in [0u16, Q4PLES1_VERSION + 1] {
        let mut buf = orig.clone();
        buf[8..10].copy_from_slice(&bad_ver.to_le_bytes());
        assert_err(parse_q4ples1_header(&buf), "version");
        fs::write(&ple_path, &buf).expect("write bad ver");
        assert_err(validate_q4ples1_file(&ple_path, &ple_spec), "version");
    }
    fs::write(&ple_path, &orig).expect("restore");
    let mut bad_ver_spec = ple_spec.clone();
    bad_ver_spec.version = u32::from(Q4PLES1_VERSION) + 1;
    assert_err(validate_q4ples1_file(&ple_path, &bad_ver_spec), "version");

    // 3. Non-multiple-of-8 (and zero) code_bits in header and manifest descriptor.
    for bad_cb in [0u16, 255u16] {
        let mut buf = orig.clone();
        buf[16..18].copy_from_slice(&bad_cb.to_le_bytes());
        assert_err(parse_q4ples1_header(&buf), "code_bits");
        fs::write(&ple_path, &buf).expect("write bad cb");
        assert_err(validate_q4ples1_file(&ple_path, &ple_spec), "code_bits");
        let mut bad_cb_spec = ple_spec.clone();
        bad_cb_spec.code_bits = bad_cb;
        assert_err(validate_q4ples1_file(&ple_path, &bad_cb_spec), "code_bits");
    }

    // 4. Truncated payload and total_rows mismatch (header vs manifest vs file length).
    for trunc_len in [Q4PLES1_HEADER_BYTES + 16, orig.len() - 1] {
        fs::write(&ple_path, &orig[..trunc_len]).expect("write trunc payload");
        assert_err(validate_q4ples1_file(&ple_path, &ple_spec), "file size");
    }
    let mut bad_rows = orig.clone();
    bad_rows[24..32].copy_from_slice(&(ple_spec.total_rows + 1).to_le_bytes());
    fs::write(&ple_path, &bad_rows).expect("write bad rows");
    assert_err(validate_q4ples1_file(&ple_path, &ple_spec), "total_rows");
    fs::write(&ple_path, &orig).expect("restore");
    let mut bad_rows_spec = ple_spec.clone();
    bad_rows_spec.total_rows += 1;
    assert_err(
        validate_q4ples1_file(&ple_path, &bad_rows_spec),
        "total_rows",
    );
    // 5. Matched u64::MAX header/descriptor overflow must fail closed.
    let mut ovf = orig;
    ovf[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&ple_path, &ovf).expect("write ovf");
    let mut ovf_spec = ple_spec;
    ovf_spec.total_rows = u64::MAX;
    assert_err(validate_q4ples1_file(&ple_path, &ovf_spec), "overflow");
}

#[test]
fn rejects_trailing_and_double_slash_paths() {
    let td = TestDir::new("trailing_slash");
    let base = write_full_moe_checkpoint(td.path());

    for bad_path in ["ple_table.bin/", "ple_table.bin\\", "sub//ple_table.bin"] {
        let mut bad = base.clone();
        bad.aux_containers.get_mut("ple").expect("ple").file = bad_path.to_string();
        assert!(
            validate_manifest(&bad, td.path()).is_err(),
            "expected rejection for aux path `{bad_path}`"
        );
    }
    let mut bad_shard = base;
    bad_shard.tensors.get_mut("lm_head").expect("lm").shard = Some("shard_00001.bin/".to_string());
    assert!(validate_manifest(&bad_shard, td.path()).is_err());
}

#[test]
fn rejects_duplicate_json_keys_at_any_depth() {
    let td = TestDir::new("dup_json_keys");
    let _ = write_full_moe_checkpoint(td.path());
    let orig = fs::read_to_string(td.path().join("manifest.json")).expect("read");

    let cases: [(&str, &str, &str); 5] = [
        (
            "duplicate codec entry raw",
            "\"raw\": {}",
            "\"raw\": {\"codebook_digest\": \"bad\"}, \"raw\": {}",
        ),
        (
            "duplicate unknown key inside codec",
            "\"raw\": {}",
            "\"raw\": {\"x\": 1, \"x\": 2}",
        ),
        (
            "escaped duplicate codec key",
            "\"raw\": {}",
            "\"raw\": {}, \"\\u0072aw\": {}",
        ),
        (
            "duplicate key in topology",
            "\"num_experts\": 4,",
            "\"num_experts\": 4, \"num_experts\": 8,",
        ),
        (
            "duplicate key in tensors",
            "\"lm_head\": {",
            "\"lm_head\": {\"codec\": \"raw\", \"shape\": [1], \"shard\": \"shard_00001.bin\", \"dtype\": \"BF16\"}, \"lm_head\": {",
        ),
    ];

    for (label, needle, replacement) in cases {
        assert!(orig.contains(needle), "missing needle for {label}");
        let mutated = orig.replacen(needle, replacement, 1);
        fs::write(td.path().join("manifest.json"), &mutated).expect("write");
        let err = open_checkpoint(td.path())
            .expect_err(&format!("expected duplicate-key failure for {label}"));
        assert!(
            err.to_string().contains("duplicate JSON key"),
            "{label}: unexpected error `{err}`"
        );
    }

    // Direct CodecDeclaration deserialization also rejects duplicate unknown keys.
    assert!(serde_json::from_str::<CodecDeclaration>(r#"{"x": 1, "x": 2}"#).is_err());
    assert!(serde_json::from_str::<CodecDeclaration>(r#"{"x": {"a": 1, "a": 2}}"#).is_err());
    // Single unique unknown key is tolerated identically to Python.
    let single_unknown = orig.replacen("\"raw\": {}", "\"raw\": {\"x\": 1}", 1);
    fs::write(td.path().join("manifest.json"), single_unknown).expect("write");
    open_checkpoint(td.path()).expect("unique unknown key in codec matches Python");
}

#[cfg(unix)]
#[test]
fn open_checkpoint_rejects_symlinked_manifest() {
    use std::os::unix::fs::symlink;
    let td = TestDir::new("manifest_symlink");
    write_full_moe_checkpoint(td.path());
    let real = td.path().join("real_manifest.json");
    fs::rename(td.path().join("manifest.json"), &real).expect("move manifest");
    symlink(&real, td.path().join("manifest.json")).expect("symlink manifest");
    let msg = open_checkpoint(td.path())
        .expect_err("symlinked manifest")
        .to_string();
    assert!(msg.contains("regular file"), "{msg}");

    // A dangling symlink is rejected the same way, not reported as a missing file.
    fs::remove_file(&real).expect("remove target");
    let msg = open_checkpoint(td.path())
        .expect_err("dangling manifest symlink")
        .to_string();
    assert!(msg.contains("regular file"), "{msg}");
}

#[test]
fn open_checkpoint_rejects_inner_and_trailing_curdir_segments() {
    let td = TestDir::new("curdir_segments");
    write_full_moe_checkpoint(td.path());
    let sub = td.path().join("sub");
    fs::create_dir_all(&sub).expect("create sub");
    fs::copy(td.path().join("shard_00001.bin"), sub.join("shard.bin")).expect("copy shard");
    let orig = fs::read_to_string(td.path().join("manifest.json")).expect("read manifest");

    for bad in ["sub/./shard.bin", "shard_00001.bin/.", "./shard_00001.bin"] {
        let mutated = orig.replacen(
            "\"shard\": \"shard_00001.bin\"",
            &format!("\"shard\": \"{bad}\""),
            1,
        );
        fs::write(td.path().join("manifest.json"), &mutated).expect("write manifest");
        let msg = open_checkpoint(td.path())
            .expect_err(&format!("expected curdir rejection for `{bad}`"))
            .to_string();
        assert!(msg.contains("safe relative filename"), "{bad}: {msg}");
    }
}
