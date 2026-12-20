//! R2 regression tests: unconditional Safetensors validation regardless of shard extension
//! and aux-container-before-safetensors validation order.

use std::fs;
use std::path::{Path, PathBuf};

use erallm_format::{open_checkpoint, CODEBOOK_DIGEST_PREFIX, CODEBOOK_DIGEST_SHA256};
use serde_json::{json, Map, Value};

const AFFINE_HDR: &str = r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]},"x.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[32,36]},"x.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[36,40]}}"#;
const RAW_HDR: &str = r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}"#;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let dst = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit/format_r2_tests")
            .join(format!("{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dst);
        fs::create_dir_all(&dst).expect("create r2 scratch dir");
        Self(dst)
    }

    fn from_minimal(tag: &str) -> Self {
        let d = Self::new(tag);
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../vectors/minimal_checkpoint");
        for entry in fs::read_dir(src).expect("read minimal_checkpoint") {
            let p = entry.expect("entry").path();
            if p.is_file() {
                fs::copy(&p, d.0.join(p.file_name().expect("file_name"))).expect("copy");
            }
        }
        d
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_raw_safetensors(path: &Path, hdr_json: &str, data_len: usize) {
    let mut hb = hdr_json.as_bytes().to_vec();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(&hb);
    raw.resize(raw.len() + data_len, 0u8);
    fs::write(path, raw).expect("write raw st");
}

fn write_base_manifest(dir: &Path, tensors: Value, topology: Value, aux_containers: Value) {
    let manifest = json!({
        "format": "erallm-checkpoint",
        "format_version": 1,
        "architecture": {
            "id": "qwen4_moe",
            "num_layers": 2,
            "hidden_size": 128,
            "topology": topology
        },
        "codecs": {
            "trellis-w15": {
                "codebook_digest": CODEBOOK_DIGEST_SHA256,
                "digest_prefix": CODEBOOK_DIGEST_PREFIX
            },
            "affine": {},
            "raw": {}
        },
        "tensors": tensors,
        "eos_token_ids": [248046],
        "aux_containers": aux_containers
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("ser manifest"),
    )
    .expect("write manifest");
}

#[test]
fn r2_rejects_cross_shard_duplicate_key_for_any_extension() {
    for (tag, affine_shard, raw_shard) in [
        ("raw_bin", "affine.safetensors", "raw.bin"),
        ("raw_upper", "affine.safetensors", "raw.SAFETENSORS"),
        ("both_bin", "affine.bin", "raw.bin"),
    ] {
        let d = ScratchDir::new(&format!("dup_{tag}"));
        write_raw_safetensors(&d.path().join("affine.safetensors"), AFFINE_HDR, 40);
        write_raw_safetensors(&d.path().join("raw.safetensors"), RAW_HDR, 32);
        if affine_shard != "affine.safetensors" {
            fs::rename(
                d.path().join("affine.safetensors"),
                d.path().join(affine_shard),
            )
            .expect("rename affine");
        }
        if raw_shard != "raw.safetensors" {
            fs::rename(d.path().join("raw.safetensors"), d.path().join(raw_shard))
                .expect("rename raw");
        }
        write_base_manifest(
            d.path(),
            json!({
                "x": {"codec": "affine", "bits": 4, "group_size": 32, "shape": [2, 32], "shard": affine_shard},
                "x.weight": {"codec": "raw", "dtype": "U32", "shape": [2, 4], "shard": raw_shard}
            }),
            json!({"vocab_size": 1024, "rms_norm_eps": 1e-6}),
            json!({}),
        );
        let msg = open_checkpoint(d.path())
            .expect_err(&format!("{tag}: expected cross-shard duplicate error"))
            .to_string();
        assert!(
            msg.contains("duplicate tensor key")
                && msg.contains("x.weight")
                && msg.contains(affine_shard)
                && msg.contains(raw_shard),
            "{tag}: unexpected error `{msg}`"
        );
    }
}

#[test]
fn r2_rejects_non_safetensors_dummy_shards_and_validates_non_safetensors_extensions() {
    for (tag, shard_name, payload) in [
        ("short_bin", "raw.bin", b"NOT_ST".as_slice()),
        (
            "long_bin",
            "raw.bin",
            b"NOT_A_VALID_SAFETENSORS_HEADER".as_slice(),
        ),
        ("short_upper", "raw.SAFETENSORS", b"NOT_ST".as_slice()),
    ] {
        let d = ScratchDir::new(&format!("dummy_{tag}"));
        fs::write(d.path().join(shard_name), payload).expect("write dummy");
        write_base_manifest(
            d.path(),
            json!({
                "layers.0.norm": {"codec": "raw", "dtype": "BF16", "shape": [4], "shard": shard_name}
            }),
            json!({"vocab_size": 1024}),
            json!({}),
        );
        let msg = open_checkpoint(d.path())
            .expect_err(&format!("{tag}: dummy shard must fail closed"))
            .to_string();
        assert!(msg.contains("safetensors shard"), "{tag}: {msg}");
    }

    // Non-`.safetensors` shards enforce full dtype, legacy __metadata__, and extra-key checks.
    for (tag, shard_name) in [("bin", "weights.bin"), ("upper", "weights.SAFETENSORS")] {
        let d = ScratchDir::new(&format!("trellis_{tag}"));
        write_base_manifest(
            d.path(),
            json!({
                "layers.0.proj": {"codec": "trellis-w15", "rate_n": 64, "shape": [128, 128], "shard": shard_name}
            }),
            json!({"vocab_size": 1024}),
            json!({}),
        );

        let write_trellis = |suh_dt: &str, meta_codec: &str, extra: bool| {
            let mut hdr = Map::new();
            hdr.insert("__metadata__".into(), json!({"codec": meta_codec}));
            let mut off = 0usize;
            for (k, dt, shape, nbytes) in [
                (
                    "layers.0.proj.trellis",
                    "U16",
                    vec![8usize, 8, 64],
                    8192usize,
                ),
                ("layers.0.proj.suh", suh_dt, vec![128], 256),
                ("layers.0.proj.svh", "F16", vec![128], 256),
            ] {
                hdr.insert(
                    k.to_string(),
                    json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}),
                );
                off += nbytes;
            }
            if extra {
                hdr.insert(
                    "stray.tensor".to_string(),
                    json!({"dtype": "BF16", "shape": [1], "data_offsets": [off, off + 2]}),
                );
                off += 2;
            }
            let s = serde_json::to_string(&Value::Object(hdr)).expect("ser");
            write_raw_safetensors(&d.path().join(shard_name), &s, off);
        };

        write_trellis("F16", "trellis-w15", false);
        open_checkpoint(d.path()).expect("valid non-.safetensors trellis shard");

        write_trellis("BF16", "trellis-w15", false);
        let msg = open_checkpoint(d.path()).expect_err("BF16 suh").to_string();
        assert!(msg.contains("expected F16"), "{tag}: {msg}");

        write_trellis("F16", concat!("spec", "1"), false);
        let msg = open_checkpoint(d.path())
            .expect_err("legacy meta")
            .to_string();
        assert!(msg.contains("legacy"), "{tag}: {msg}");

        write_trellis("F16", "trellis-w15", true);
        let msg = open_checkpoint(d.path())
            .expect_err("extra key")
            .to_string();
        assert!(msg.contains("not declared by the manifest"), "{tag}: {msg}");
    }
}

#[test]
fn r2_aux_container_validation_runs_before_safetensors_shards() {
    // 1. Missing aux_containers.ple with non-empty ple_layer_ids fails before shard parsing.
    let d1 = ScratchDir::new("order_missing_ple");
    fs::write(d1.path().join("raw.bin"), b"NOT_ST").expect("write dummy");
    write_base_manifest(
        d1.path(),
        json!({
            "layers.0.norm": {"codec": "raw", "dtype": "BF16", "shape": [4], "shard": "raw.bin"}
        }),
        json!({"vocab_size": 1024, "ple_layer_ids": [1], "ple_eos_token_id": 1023}),
        json!({}),
    );
    let msg1 = open_checkpoint(d1.path())
        .expect_err("aux error must precede safetensors error")
        .to_string();
    assert!(msg1.contains("aux_containers.ple"), "{msg1}");

    // 2. Corrupt Q4PLES1 magic fails before Safetensors parsing on a dummy shard.
    let d2 = ScratchDir::from_minimal("order_corrupt_ple");
    fs::write(d2.path().join("weights_00001.bin"), b"NOT_ST").expect("corrupt shard");
    let ple_path = d2.path().join("ple_table.bin");
    let mut ple = fs::read(&ple_path).expect("read ple");
    ple[0..8].copy_from_slice(b"BADMAGIC");
    fs::write(&ple_path, &ple).expect("corrupt ple");
    let msg2 = open_checkpoint(d2.path())
        .expect_err("Q4PLES1 magic error must precede safetensors error")
        .to_string();
    assert!(msg2.contains("Q4PLES1"), "{msg2}");
}
