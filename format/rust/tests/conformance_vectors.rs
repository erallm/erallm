//! Cross-language conformance test: Rust `erallm-format` verifies `format/vectors/`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Deserialize)]
struct VectorManifest {
    codec: String,
    codebook_digest_sha256: String,
    files: BTreeMap<String, String>,
}

#[test]
fn rust_verifies_python_generated_conformance_vectors() {
    let vectors_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../vectors");
    let raw = fs::read_to_string(vectors_dir.join("MANIFEST.json"))
        .expect("format/vectors/MANIFEST.json must exist");
    let index: VectorManifest = serde_json::from_str(&raw).expect("valid vector MANIFEST.json");

    assert_eq!(index.codec, erallm_format::CODEC_TRELLIS_W15);
    assert_eq!(
        index.codebook_digest_sha256,
        erallm_format::CODEBOOK_DIGEST_SHA256
    );
    assert!(
        !index.files.is_empty(),
        "conformance vectors must not be empty"
    );
    let legacy_tok = concat!("spec", "1");
    assert!(
        !raw.to_ascii_lowercase().contains(legacy_tok),
        "vector MANIFEST.json must contain zero legacy codec identifiers"
    );

    for (rel, expected_sha) in &index.files {
        let bytes = fs::read(vectors_dir.join(rel)).expect("vector file must exist");
        let got = erallm_format::hex_encode(&erallm_format::sha256_bytes(&bytes));
        assert_eq!(&got, expected_sha, "SHA-256 mismatch for {rel}");
    }

    let ckpt_dir = vectors_dir.join("minimal_checkpoint");
    let manifest_txt =
        fs::read_to_string(ckpt_dir.join("manifest.json")).expect("minimal manifest must exist");
    assert!(
        !manifest_txt.to_ascii_lowercase().contains(legacy_tok),
        "manifest.json must contain zero legacy codec identifiers"
    );

    let manifest = erallm_format::open_checkpoint(&ckpt_dir)
        .expect("Rust must validate minimal conformance checkpoint");
    assert_eq!(manifest.architecture.id, "synthetic_moe_v1");
    assert_eq!(
        manifest.architecture.topology.get("num_experts"),
        Some(&serde_json::json!(4))
    );
    assert_eq!(manifest.tensors.len(), 1);
    assert!(manifest.codecs.contains_key(erallm_format::CODEC_AFFINE));
    assert!(manifest.codecs.contains_key(erallm_format::CODEC_RAW));
    let ple = manifest
        .aux_containers
        .get("ple")
        .expect("minimal conformance checkpoint must include ple Q4PLES1 container");
    assert_eq!(ple.container, erallm_format::CONTAINER_Q4PLES1);
    assert_eq!(ple.file, "ple_table.bin");
    assert_eq!(ple.total_rows, 16);
}
