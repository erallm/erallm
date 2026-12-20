//! Native v1 **Checkpoint** contract tests (0-GPU): `minimal_checkpoint`, a synthetic Qwen4
//! topology, and fail-closed rejection of legacy layouts, missing fields, and tampered tables.

use std::fs;

use crate::checkpoint::{
    build_layer_has_ple, manifest_ple_path, open_manifest, parse_layer_is_linear,
    try_reserve_layer_mask, CheckpointConfig,
};
use crate::fixtures::{
    cleanup, minimal_checkpoint, minimal_checkpoint_dir, qwen4_checkpoint, read_manifest,
    write_manifest,
};
use crate::{ModelConfig, RuntimeError, MAX_MODEL_LAYERS};

fn err_text<T>(r: crate::Result<T>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn minimal_checkpoint_manifest_opens() {
    let m = open_manifest(&minimal_checkpoint_dir()).expect("minimal_checkpoint");
    assert_eq!(m.architecture.id, "synthetic_moe_v1");
    assert_eq!(m.tensors.len(), 1);
    assert_eq!(m.eos_token_ids, vec![248046, 248044]);
    let ple = manifest_ple_path(&minimal_checkpoint_dir()).unwrap();
    assert!(ple.unwrap().ends_with("ple_table.bin"));
}

#[test]
fn qwen4_fixture_derives_runtime_config() {
    let dir = qwen4_checkpoint("ckpt_qwen4");
    let ckpt = CheckpointConfig::open(&dir).expect("qwen4 fixture");
    assert_eq!(ckpt.config().num_layers, 40);
    assert_eq!(ckpt.config().hidden_size, 2048);
    assert_eq!(ckpt.eos_token_ids(), &[248046, 248044]);
    assert_eq!(ckpt.primary_eos_id(), 248044);
    assert!(ckpt.ple_path().unwrap().ends_with("ple_table.bin"));
    assert_eq!(ckpt.ple_aux().unwrap().n_heads, 16);
    assert_eq!(ckpt.shard_files().len(), 1);
    assert_eq!(ckpt.layer_has_ple().iter().filter(|&&b| b).count(), 1);
    assert_eq!(ckpt.document()["model_type"], "qwen4_moe");
    assert_eq!(ckpt.text_config()["num_hidden_layers"], 40);
    assert_eq!(ckpt.text_config()["hidden_size"], 2048);
    assert_eq!(ckpt.default_quant().group_size, 64);
    cleanup(&dir);
}

#[test]
fn ple_embed_dim_defaults_to_q4ples1_geometry() {
    // A small hidden size with a silent topology takes the PLE width from the container.
    let dir = qwen4_checkpoint("ckpt_ple_dim_default");
    let mut m = read_manifest(&dir);
    m["architecture"]["hidden_size"] = 256.into();
    write_manifest(&dir, &m);
    let ckpt = CheckpointConfig::open(&dir).expect("container-defined PLE width");
    assert_eq!(ckpt.config().hidden_size, 256);
    assert_eq!(
        (ckpt.config().ple_heads, ckpt.config().ple_head_dim),
        (16, 128)
    );
    assert_eq!(ckpt.text_config()["ple_embed_dim"], 2048);

    // An explicit conflicting topology value still fails closed.
    m["architecture"]["topology"]["ple_embed_dim"] = 256.into();
    write_manifest(&dir, &m);
    assert!(err_text(CheckpointConfig::open(&dir)).contains("mismatches topology PLE"));
    cleanup(&dir);
}

#[test]
fn legacy_metadata_files_are_rejected() {
    for legacy in ["config.json", "model.safetensors.index.json"] {
        let dir = qwen4_checkpoint(&format!("ckpt_legacy_{}", legacy.replace('.', "_")));
        fs::write(dir.join(legacy), b"{}").unwrap();
        let msg = err_text(CheckpointConfig::open(&dir));
        assert!(msg.contains(legacy), "{legacy}: {msg}");
        assert!(err_text(open_manifest(&dir)).contains(legacy));
        cleanup(&dir);
    }
}

#[test]
fn missing_manifest_and_fields_are_rejected() {
    let empty = crate::fixtures::scratch_dir("ckpt_empty");
    assert!(CheckpointConfig::open(&empty).is_err());
    cleanup(&empty);

    type Mutate = fn(&mut serde_json::Value);
    let cases: [(&str, Mutate); 4] = [
        ("hidden_size", |m| {
            m["architecture"]
                .as_object_mut()
                .unwrap()
                .remove("hidden_size");
        }),
        ("eos_token_ids", |m| {
            m.as_object_mut().unwrap().remove("eos_token_ids");
        }),
        ("format", |m| {
            m.as_object_mut().unwrap().remove("format");
        }),
        ("ple", |m| {
            m.as_object_mut().unwrap().remove("aux_containers");
        }),
    ];
    for (tag, mutate) in cases {
        let dir = qwen4_checkpoint(&format!("ckpt_missing_{tag}"));
        let mut manifest = read_manifest(&dir);
        mutate(&mut manifest);
        write_manifest(&dir, &manifest);
        assert!(
            CheckpointConfig::open(&dir).is_err(),
            "missing {tag} accepted"
        );
        cleanup(&dir);
    }
}

#[test]
fn tampered_ple_table_is_rejected() {
    // Flip one header metadata byte (SHA-256 re-pinned): the metadata CRC32 rejects it.
    let dir = minimal_checkpoint("ckpt_tamper_crc");
    let ple = dir.join("ple_table.bin");
    let mut raw = fs::read(&ple).unwrap();
    raw[erallm_format::Q4PLES1_HEADER_BYTES] ^= 0x01;
    fs::write(&ple, &raw).unwrap();
    let mut manifest = read_manifest(&dir);
    manifest["aux_containers"]["ple"]["sha256"] =
        erallm_format::hex_encode(&erallm_format::sha256_bytes(&raw)).into();
    write_manifest(&dir, &manifest);
    let msg = err_text(open_manifest(&dir));
    assert!(msg.contains("CRC32"), "{msg}");
    cleanup(&dir);

    // Flip one code byte: the whole-file SHA-256 rejects it.
    let dir = minimal_checkpoint("ckpt_tamper_sha");
    let ple = dir.join("ple_table.bin");
    let mut raw = fs::read(&ple).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(&ple, &raw).unwrap();
    let msg = err_text(open_manifest(&dir));
    assert!(msg.to_lowercase().contains("sha"), "{msg}");
    cleanup(&dir);
}

#[test]
fn manifest_reopen_reflects_edits() {
    let dir = qwen4_checkpoint("ckpt_reopen");
    assert!(CheckpointConfig::open(&dir).is_ok());
    let mut manifest = read_manifest(&dir);
    manifest["eos_token_ids"] = serde_json::json!([7]);
    manifest["architecture"]["topology"]
        .as_object_mut()
        .unwrap()
        .remove("ple_eos_token_id");
    write_manifest(&dir, &manifest);
    // FORMAT.md:20 requires ple_eos_token_id whenever ple_layer_ids is non-empty.
    assert!(CheckpointConfig::open(&dir).is_err());

    // Disabling PLE allows omitting ple_eos_token_id and reflects edited eos_token_ids on reopen.
    manifest["architecture"]["topology"]["ple_layer_ids"] = serde_json::json!([]);
    manifest["aux_containers"] = serde_json::json!({});
    write_manifest(&dir, &manifest);
    let ckpt = CheckpointConfig::open(&dir).expect("reopen after edit");
    assert_eq!(ckpt.eos_token_ids(), &[7]);
    assert_eq!(ckpt.primary_eos_id(), 7);
    assert!(ckpt.ple_eos_token_id().is_err());
    cleanup(&dir);
}

#[test]
fn num_layers_bounds_reject_over_capacity_before_allocation_and_accept_boundaries() {
    // 1. ModelConfig::validate and from_topology_json reject 0 and > MAX_MODEL_LAYERS.
    for invalid in [
        0,
        MAX_MODEL_LAYERS + 1,
        1 << 30,
        u32::MAX as usize,
        usize::MAX,
    ] {
        let mut cfg = ModelConfig::qwen4_35b();
        cfg.num_layers = invalid;
        let err = cfg.validate().unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{invalid}: {err}");

        let json_err = ModelConfig::from_topology_json(&serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": { "num_hidden_layers": invalid }
        }))
        .unwrap_err();
        assert!(
            matches!(json_err, RuntimeError::Config(_)),
            "{invalid}: {json_err}"
        );

        // Mask builders independently reject unvalidated infeasible depths without allocating.
        let lin_err = parse_layer_is_linear(&serde_json::json!({}), &cfg).unwrap_err();
        assert!(
            matches!(lin_err, RuntimeError::Config(_)),
            "{invalid}: {lin_err}"
        );
        let ple_err = build_layer_has_ple(&cfg).unwrap_err();
        assert!(
            matches!(ple_err, RuntimeError::Config(_)),
            "{invalid}: {ple_err}"
        );
    }

    // Direct fallible reservation check proves try_reserve_exact maps overflow to Config error.
    let reserve_err = try_reserve_layer_mask(usize::MAX, "layer_is_linear").unwrap_err();
    assert!(
        matches!(reserve_err, RuntimeError::Config(_)),
        "{reserve_err}"
    );

    // 2. CheckpointConfig::open rejects over-capacity num_layers BEFORE meta_gate or mask work.
    for huge in [MAX_MODEL_LAYERS + 1, 1 << 30, u32::MAX as usize, usize::MAX] {
        let dir = qwen4_checkpoint(&format!("ckpt_huge_layers_{huge}"));
        let mut manifest = read_manifest(&dir);
        manifest["architecture"]["num_layers"] = huge.into();
        manifest["architecture"]["topology"]
            .as_object_mut()
            .unwrap()
            .remove("layer_types");
        write_manifest(&dir, &manifest);

        let err = CheckpointConfig::open_with_meta_gate(&dir, |_| {
            panic!("meta_gate must not run for infeasible num_layers={huge}");
        })
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{huge}: {err}");
        cleanup(&dir);
    }

    // 2b. Nested `topology.text_config = {}` must NOT shadow an infeasible canonical
    //     `architecture.num_layers` and bypass the depth guard into `meta_gate`.
    for huge in [MAX_MODEL_LAYERS + 1, usize::MAX] {
        let dir = qwen4_checkpoint(&format!("ckpt_huge_layers_nested_tc_{huge}"));
        let mut manifest = read_manifest(&dir);
        manifest["architecture"]["num_layers"] = huge.into();
        let topo = manifest["architecture"]["topology"]
            .as_object_mut()
            .unwrap();
        topo.remove("layer_types");
        topo.insert("text_config".into(), serde_json::json!({}));
        write_manifest(&dir, &manifest);

        let err = CheckpointConfig::open_with_meta_gate(&dir, |_| {
            panic!("meta_gate must not run when text_config={{}} shadows num_layers={huge}");
        })
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{huge}: {err}");
        cleanup(&dir);
    }

    // 3. Valid boundary depths (1, normal 40, and MAX_MODEL_LAYERS) open cleanly without layer_types.
    for depth in [1usize, 40, MAX_MODEL_LAYERS] {
        let dir = qwen4_checkpoint(&format!("ckpt_valid_depth_{depth}"));
        let mut manifest = read_manifest(&dir);
        manifest["architecture"]["num_layers"] = depth.into();
        let topo = manifest["architecture"]["topology"]
            .as_object_mut()
            .unwrap();
        topo.remove("layer_types");
        topo.insert("ple_layer_ids".into(), serde_json::json!([1, depth]));
        write_manifest(&dir, &manifest);

        let ckpt = CheckpointConfig::open(&dir).expect("valid boundary depth");
        assert_eq!(ckpt.config().num_layers, depth);
        assert_eq!(ckpt.layer_is_linear().len(), depth);
        assert_eq!(ckpt.layer_has_ple().len(), depth);
        assert!(ckpt.layer_has_ple()[0]);
        assert!(ckpt.layer_has_ple()[depth - 1]);
        assert_eq!(
            ckpt.layer_is_linear()[0],
            !ckpt.config().is_full_attn_layer(0)
        );
        assert_eq!(
            ckpt.layer_is_linear()[depth - 1],
            !ckpt.config().is_full_attn_layer(depth - 1)
        );
        cleanup(&dir);
    }
}
