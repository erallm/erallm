//! Native v1 **Checkpoint** fixtures for 0-GPU tests (feature `test-support`).
//!
//! Every fixture is derived from the checked-in `format/vectors/minimal_checkpoint` conformance
//! vector and written under the ignored repo-local `target/ref_audit/runtime_fixtures/` tree.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::checkpoint::MANIFEST_FILE;

/// Repository root (three levels above this crate's manifest directory).
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Checked-in `minimal_checkpoint` conformance vector (`synthetic_moe_v1`).
pub fn minimal_checkpoint_dir() -> PathBuf {
    repo_root().join("format/vectors/minimal_checkpoint")
}

/// Fresh, empty scratch directory `target/ref_audit/runtime_fixtures/<name>_<pid>`.
pub fn scratch_dir(name: &str) -> PathBuf {
    let dir = repo_root()
        .join("target/ref_audit/runtime_fixtures")
        .join(format!("{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create fixture scratch dir");
    dir
}

/// Copy every regular file of `src` into `dst` (non-recursive).
pub fn copy_files(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create fixture dst");
    for entry in fs::read_dir(src).expect("read fixture src") {
        let path = entry.expect("fixture entry").path();
        if path.is_file() {
            let name = path.file_name().expect("fixture file name");
            fs::copy(&path, dst.join(name)).expect("copy fixture file");
        }
    }
}

/// Parse `<dir>/manifest.json`.
pub fn read_manifest(dir: &Path) -> Value {
    serde_json::from_slice(&fs::read(dir.join(MANIFEST_FILE)).expect("read manifest"))
        .expect("parse manifest")
}

/// Pretty-print `manifest` into `<dir>/manifest.json`.
pub fn write_manifest(dir: &Path, manifest: &Value) {
    let bytes = serde_json::to_vec_pretty(manifest).expect("serialize manifest");
    fs::write(dir.join(MANIFEST_FILE), bytes).expect("write manifest");
}

/// Copy of `minimal_checkpoint` in a fresh scratch directory.
pub fn minimal_checkpoint(name: &str) -> PathBuf {
    let dir = scratch_dir(name);
    copy_files(&minimal_checkpoint_dir(), &dir);
    dir
}

/// Synthetic `qwen4_moe` topology (40 layers, `hidden_size = 2048`, 16 x 128 PLE heads) that
/// reuses the minimal vector's shards and `Q4PLES1` table.
pub fn qwen4_architecture() -> Value {
    json!({
        "id": "qwen4_moe",
        "num_layers": 40,
        "hidden_size": 2048,
        "topology": {
            "head_dim": 256,
            "moe_intermediate_size": 512,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_key_value_heads": 2,
            "ple_eos_token_id": 248044,
            "ple_layer_ids": [1],
            "rms_norm_eps": 1e-6,
            "shared_expert_intermediate_size": 512,
            "vocab_size": 248320
        }
    })
}

/// `minimal_checkpoint` rewritten to the synthetic Qwen4 topology from [`qwen4_architecture`].
pub fn qwen4_checkpoint(name: &str) -> PathBuf {
    let dir = minimal_checkpoint(name);
    let mut manifest = read_manifest(&dir);
    manifest["architecture"] = qwen4_architecture();
    write_manifest(&dir, &manifest);
    dir
}

/// Best-effort removal of a fixture directory.
pub fn cleanup(dir: &Path) {
    let _ = fs::remove_dir_all(dir);
}

/// One Safetensors tensor for [`write_safetensors`]: `(name, dtype, shape, little-endian bytes)`.
pub type SafetensorsEntry<'a> = (&'a str, &'a str, &'a [usize], &'a [u8]);

/// Write a minimal Safetensors file with tensors laid out back to back in `entries` order.
pub fn write_safetensors(path: &Path, entries: &[SafetensorsEntry<'_>]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in entries {
        header.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
        );
        offset += bytes.len();
    }
    let hb = serde_json::to_vec(&Value::Object(header)).expect("serialize safetensors header");
    let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(&hb);
    for (_, _, _, bytes) in entries {
        raw.extend_from_slice(bytes);
    }
    fs::write(path, raw).expect("write safetensors");
}

/// Shard file name used by [`qwen4_embed_checkpoint`].
pub const EMBED_SHARD: &str = "model-00001-of-00001.safetensors";

/// Synthetic Qwen4 **Checkpoint** whose only **Encoded Tensor** is an affine-4b
/// `language_model.model.embed_tokens` (`rows x 2048`, every nibble row `0..=7`, scale `0.25`,
/// bias `-1.0`); `vocab_size` in the topology is set to `vocab`.
pub fn qwen4_embed_checkpoint(name: &str, rows: usize, vocab: usize) -> PathBuf {
    const HIDDEN: usize = 2048;
    const GROUP: usize = 64;
    let dir = qwen4_checkpoint(name);
    let _ = fs::remove_file(dir.join("weights_00001.bin"));
    let bf16 = |x: f32| ((x.to_bits() + 0x7FFF + ((x.to_bits() >> 16) & 1)) >> 16) as u16;
    let words = rows * HIDDEN / 8;
    let groups = rows * HIDDEN / GROUP;
    let w: Vec<u8> = std::iter::repeat_n(0x7654_3210u32, words)
        .flat_map(u32::to_le_bytes)
        .collect();
    let sc: Vec<u8> = std::iter::repeat_n(bf16(0.25), groups)
        .flat_map(u16::to_le_bytes)
        .collect();
    let bi: Vec<u8> = std::iter::repeat_n(bf16(-1.0), groups)
        .flat_map(u16::to_le_bytes)
        .collect();
    let base = "language_model.model.embed_tokens";
    write_safetensors(
        &dir.join(EMBED_SHARD),
        &[
            (&format!("{base}.weight"), "U32", &[rows, HIDDEN / 8], &w),
            (
                &format!("{base}.scales"),
                "BF16",
                &[rows, HIDDEN / GROUP],
                &sc,
            ),
            (
                &format!("{base}.biases"),
                "BF16",
                &[rows, HIDDEN / GROUP],
                &bi,
            ),
        ],
    );
    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["topology"]["vocab_size"] = json!(vocab);
    // Keep the PLE row-hash EOS inside the shrunken vocabulary.
    manifest["architecture"]["topology"]["ple_eos_token_id"] = json!(vocab - 1);
    manifest["tensors"] = json!({
        base: {
            "codec": "affine",
            "bits": 4,
            "group_size": GROUP,
            "shape": [rows, HIDDEN],
            "shard": EMBED_SHARD
        }
    });
    write_manifest(&dir, &manifest);
    dir
}
