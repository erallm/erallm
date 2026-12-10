//! Two-way Manifest/Safetensors reconciliation tests (0-GPU, synthetic headers).

use std::collections::HashMap;
use std::path::Path;

use erallm_format::Manifest;
use serde_json::json;

use crate::reconcile::{normalize_shard_path, reconcile_headers, shard_key, HeaderEntry};

const S1: &str = "model-00001-of-00002.safetensors";
const S2: &str = "model-00002-of-00002.safetensors";

fn manifest() -> Manifest {
    serde_json::from_value(json!({
        "format": "erallm-checkpoint", "format_version": 1,
        "architecture": {"id": "qwen4_moe", "num_layers": 1, "hidden_size": 32, "topology": {}},
        "codecs": {}, "eos_token_ids": [1], "aux_containers": {},
        "tensors": {
            "dense": {"codec": "trellis-w15", "rate_n": 48, "shape": [64, 32], "shard": S1},
            "moe": {"codec": "trellis-w15", "shape": [3, 64, 32], "groups": [
                {"group_id": 0, "count": 2, "rate_n": 32, "shard": S1},
                {"group_id": 1, "count": 1, "rate_n": 64, "shard": S2}]},
            "single": {"codec": "trellis-w15", "shape": [2, 64, 32], "groups": [
                {"group_id": 0, "count": 2, "rate_n": 32, "shard": S2}]},
            "emb": {"codec": "affine", "bits": 4, "group_size": 16, "shape": [8, 32], "shard": S1},
            "norm": {"codec": "raw", "dtype": "BF16", "shape": [32], "shard": S2}
        }
    }))
    .expect("synthetic manifest")
}

fn h(shard: &str, dtype: &str, shape: &[usize]) -> HeaderEntry {
    HeaderEntry {
        shard: shard.into(),
        dtype: dtype.into(),
        shape: shape.to_vec(),
    }
}

fn headers() -> HashMap<String, HeaderEntry> {
    let mut m = HashMap::new();
    let mut tri = |base: &str, shard: &str, lead: &[usize], rate: usize| {
        let cat = |tail: &[usize]| [lead, tail].concat();
        m.insert(
            format!("{base}.trellis"),
            h(shard, "U16", &cat(&[2, 4, rate])),
        );
        m.insert(format!("{base}.suh"), h(shard, "F16", &cat(&[32])));
        m.insert(format!("{base}.svh"), h(shard, "F16", &cat(&[64])));
    };
    tri("dense", S1, &[], 48);
    tri("moe.g0", S1, &[2], 32);
    tri("moe.g1", S2, &[1], 64);
    tri("single", S2, &[2], 32);
    m.insert("emb.weight".into(), h(S1, "U32", &[8, 4]));
    m.insert("emb.scales".into(), h(S1, "BF16", &[8, 2]));
    m.insert("emb.biases".into(), h(S1, "BF16", &[8, 2]));
    m.insert("norm".into(), h(S2, "BF16", &[32]));
    m
}

fn err(m: &Manifest, hs: &HashMap<String, HeaderEntry>) -> String {
    reconcile_headers(m, hs)
        .expect_err("expected mismatch")
        .to_string()
}

#[test]
fn exact_layout_reconciles_including_bare_single_group() {
    reconcile_headers(&manifest(), &headers()).expect("exact layout");
}

#[test]
fn shard_rate_group_and_unclaimed_mismatches_fail_closed() {
    let m = manifest();
    let mut hs = headers();
    hs.get_mut("dense.trellis").unwrap().shard = S2.into();
    assert!(err(&m, &hs).contains("lives in shard"));

    let mut hs = headers();
    hs.get_mut("moe.g1.trellis").unwrap().shape = vec![1, 2, 4, 48];
    assert!(err(&m, &hs).contains("shape"));

    let mut hs = headers();
    hs.get_mut("norm").unwrap().dtype = "F32".into();
    assert!(err(&m, &hs).contains("dtype"));

    let mut hs = headers();
    hs.remove("moe.g1.svh");
    assert!(err(&m, &hs).contains("moe.g1.svh"));

    let mut hs = headers();
    hs.insert("stray".into(), h(S1, "BF16", &[1]));
    assert!(err(&m, &hs).contains("not declared"));

    let mut bad = manifest();
    bad.tensors.get_mut("moe").unwrap().shape[0] = 4;
    assert!(err(&bad, &headers()).contains("group counts sum"));
}

#[test]
fn shard_paths_are_normalized_relative_never_basename() {
    assert_eq!(
        normalize_shard_path(Path::new("./a/b.safetensors")).unwrap(),
        "a/b.safetensors"
    );
    assert!(normalize_shard_path(Path::new("../x")).is_err());
    assert!(normalize_shard_path(Path::new("/abs/x")).is_err());
    assert!(normalize_shard_path(Path::new("")).is_err());
    let root = Path::new("ckpt");
    assert_eq!(
        shard_key(root, &root.join("sub/s.safetensors")).unwrap(),
        "sub/s.safetensors"
    );
    assert!(shard_key(root, Path::new("elsewhere/s.safetensors")).is_err());

    // Same basename in two directories must not alias.
    let mut m = manifest();
    m.tensors.get_mut("norm").unwrap().shard = Some(format!("b/{S2}"));
    let mut hs = headers();
    hs.get_mut("norm").unwrap().shard = format!("a/{S2}");
    assert!(err(&m, &hs).contains("lives in shard"));
}

#[test]
fn affine_scales_and_biases_must_be_bf16() {
    let m = manifest();
    for key in ["emb.scales", "emb.biases"] {
        for bad in ["F16", "F32", "U32"] {
            let mut hs = headers();
            hs.get_mut(key).unwrap().dtype = bad.into();
            let msg = err(&m, &hs);
            assert!(
                msg.contains(key) && msg.contains("dtype"),
                "{key} {bad}: {msg}"
            );
        }
    }
}

#[test]
fn affine_cols_bits_and_ragged_group_count_overflow_fail_closed() {
    // Huge affine cols divisible by group_size=16 overflows `cols * bits` when unchecked.
    let mut bad_affine = manifest();
    bad_affine.tensors.get_mut("emb").unwrap().shape = vec![8, usize::MAX - 31];
    let msg = err(&bad_affine, &headers());
    assert!(
        msg.contains("overflows usize"),
        "expected overflow contract error, got: {msg}"
    );

    // Ragged group counts whose sum wraps `usize` must return a Contract error, never panic/wrap.
    let mut bad_ragged = manifest();
    let moe = bad_ragged.tensors.get_mut("moe").unwrap();
    let groups = moe.groups.as_mut().unwrap();
    groups[0].count = usize::MAX;
    groups[1].count = 1;
    let msg = err(&bad_ragged, &headers());
    assert!(
        msg.contains("group counts sum overflow"),
        "expected group sum overflow contract error, got: {msg}"
    );
}
