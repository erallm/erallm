//! Fail-closed regression tests for the native v1 open path: single PLE EOS resolver,
//! `generation_config.json` EOS agreement, no integrity cache of any kind, symlink
//! and legacy-layout rejection, and the single PLE `weight_scale` authority.

use std::fs;
use std::sync::Arc;

#[cfg(unix)]
use crate::checkpoint::read_root_file;
use crate::checkpoint::{open_manifest, reconcile_ple_weight_scale, CheckpointConfig};
use crate::fixtures::{
    cleanup, minimal_checkpoint, qwen4_checkpoint, read_manifest, write_manifest,
};

fn err_text<T>(r: crate::Result<T>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn ple_eos_single_resolver_and_conflict() {
    let dir = qwen4_checkpoint("review_ple_eos");
    let mut m = read_manifest(&dir);
    let topo = m["architecture"]["topology"].as_object_mut().unwrap();
    topo.remove("ple_eos_token_id");
    topo.insert("eos_token_id".into(), serde_json::json!([248_044, 1]));
    write_manifest(&dir, &m);
    // FORMAT.md:20 requires explicit ple_eos_token_id when ple_layer_ids is non-empty.
    assert!(err_text(CheckpointConfig::open(&dir)).contains("ple_eos_token_id"));
    // The helper itself still resolves legacy topology eos_token_id when called directly.
    let topo_map: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_value(m["architecture"]["topology"].clone()).unwrap();
    assert_eq!(
        crate::checkpoint::resolve_ple_eos_token_id(&topo_map).unwrap(),
        Some(248_044)
    );

    // Both present and disagreeing: fail closed.
    m["architecture"]["topology"]["ple_eos_token_id"] = 7.into();
    write_manifest(&dir, &m);
    assert!(err_text(CheckpointConfig::open(&dir)).contains("conflicting PLE EOS"));

    // Out-of-vocabulary PLE EOS: fail closed.
    let topo = m["architecture"]["topology"].as_object_mut().unwrap();
    topo.remove("eos_token_id");
    topo.insert("ple_eos_token_id".into(), 999_999.into());
    write_manifest(&dir, &m);
    assert!(err_text(CheckpointConfig::open(&dir)).contains(">= vocab"));
    cleanup(&dir);
}

#[test]
fn generation_config_eos_must_match_manifest() {
    let dir = qwen4_checkpoint("review_gen_cfg");
    fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [248046, 248044]}"#,
    )
    .unwrap();
    assert!(CheckpointConfig::open(&dir).is_ok());
    fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": 248044}"#,
    )
    .unwrap();
    assert!(err_text(CheckpointConfig::open(&dir)).contains("generation_config.json"));
    cleanup(&dir);
}

#[test]
fn reopen_detects_same_size_tamper_with_restored_mtime() {
    let dir = minimal_checkpoint("review_no_cache");
    assert!(open_manifest(&dir).is_ok());
    let ple = dir.join("ple_table.bin");
    let mtime = fs::metadata(&ple).unwrap().modified().unwrap();
    let mut raw = fs::read(&ple).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(&ple, &raw).unwrap();
    fs::File::options()
        .write(true)
        .open(&ple)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    // Same size and mtime: a stamp cache would have served the stale validation.
    assert!(err_text(open_manifest(&dir)).to_lowercase().contains("sha"));
    cleanup(&dir);
}

#[test]
fn reopen_after_ple_table_tamper_is_rejected_never_cached() {
    let dir = qwen4_checkpoint("review_reopen_tamper");
    // A validated handle held by the caller is the only reuse; it never shields later opens.
    let ckpt = Arc::new(CheckpointConfig::open(&dir).unwrap());
    fs::write(dir.join("ple_table.bin"), b"tampered").unwrap();
    assert!(ckpt.ple_path().is_some());
    assert!(err_text(open_manifest(&dir)).to_lowercase().contains("ple"));
    assert!(CheckpointConfig::open(&dir).is_err());
    // An explicitly passed Manifest derives a configuration without any by-path reopen.
    assert!(CheckpointConfig::from_manifest(&dir, Arc::clone(ckpt.shared_manifest())).is_ok());
    cleanup(&dir);
}

#[cfg(unix)]
#[test]
fn legacy_files_and_symlinks_are_rejected() {
    use std::os::unix::fs::symlink;
    for legacy in ["q4_ple_spec1.bin", "q4_ple_spec1.json", "config.json"] {
        let dir = qwen4_checkpoint(&format!("review_legacy_{}", legacy.replace('.', "_")));
        // A dangling symlink still counts as a legacy entry.
        symlink(dir.join("does-not-exist"), dir.join(legacy)).unwrap();
        assert!(err_text(open_manifest(&dir)).contains(legacy), "{legacy}");
        cleanup(&dir);
    }

    let dir = qwen4_checkpoint("review_manifest_symlink");
    fs::rename(dir.join("manifest.json"), dir.join("real_manifest.json")).unwrap();
    symlink(dir.join("real_manifest.json"), dir.join("manifest.json")).unwrap();
    assert!(err_text(open_manifest(&dir)).contains("regular file"));

    fs::write(dir.join("tok_real.json"), b"{}").unwrap();
    symlink(dir.join("tok_real.json"), dir.join("tokenizer.json")).unwrap();
    assert!(err_text(read_root_file(&dir, "tokenizer.json")).contains("regular file"));
    assert!(read_root_file(&dir, "absent.json").unwrap().is_none());
    cleanup(&dir);
}

#[test]
fn ple_weight_scale_has_one_authority() {
    assert_eq!(reconcile_ple_weight_scale(1.0, None).unwrap(), 1.0);
    assert_eq!(
        reconcile_ple_weight_scale(1.0, Some(("BF16", &[0x80, 0x3f]))).unwrap(),
        1.0
    );
    assert_eq!(
        reconcile_ple_weight_scale(0.5, Some(("F32", &0.5f32.to_le_bytes()))).unwrap(),
        0.5
    );
    let msg = err_text(reconcile_ple_weight_scale(
        1.0,
        Some(("BF16", &[0x00, 0x40])),
    ));
    assert!(msg.contains("mismatch"), "{msg}");
    assert!(reconcile_ple_weight_scale(1.0, Some(("F16", &[0, 0x3c]))).is_err());
    assert!(reconcile_ple_weight_scale(1.0, Some(("BF16", &[0x80]))).is_err());
}

#[test]
fn ple_weight_scale_checks_every_enabled_layer_in_any_order() {
    use crate::checkpoint::{ple_weight_scale_key, reconcile_ple_weight_scales};
    const ONE: [u8; 4] = [0, 0, 0x80, 0x3f]; // 1.0f32
    const HALF: [u8; 4] = [0, 0, 0, 0x3f]; // 0.5f32
    fn lookup(layer3: &'static [u8]) -> impl FnMut(&str) -> Option<(&'static str, &'static [u8])> {
        move |k| {
            if k == ple_weight_scale_key(1) {
                Some(("F32", &ONE[..]))
            } else if k == ple_weight_scale_key(3) {
                Some(("F32", layer3))
            } else {
                None
            }
        }
    }
    // Layers 1 and 3 enabled (e.g. `ple_layer_ids = [4, 2]`): only layer 3 disagrees.
    let enabled = [false, true, false, true];
    assert_eq!(
        reconcile_ple_weight_scales(&enabled, 1.0, lookup(&ONE)).unwrap(),
        1.0
    );
    let msg = err_text(reconcile_ple_weight_scales(&enabled, 1.0, lookup(&HALF)));
    assert!(msg.contains("layer 3") && msg.contains("mismatch"), "{msg}");
    // Disabled layers are never consulted.
    assert!(reconcile_ple_weight_scales(&[false, false], 1.0, |_| Some(("U8", &[][..]))).is_ok());
}

#[test]
fn layer_types_schedule_resolution_and_fail_closed_validation() {
    use crate::checkpoint::parse_layer_is_linear;
    use crate::{ModelConfig, RuntimeError};
    use serde_json::json;

    let open_with =
        |tag: &str, nl: usize, interval: Option<usize>, lt: Option<serde_json::Value>| {
            let dir = qwen4_checkpoint(tag);
            let mut m = read_manifest(&dir);
            m["architecture"]["num_layers"] = json!(nl);
            let topo = m["architecture"]["topology"].as_object_mut().unwrap();
            if let Some(iv) = interval {
                topo.insert("full_attention_interval".into(), json!(iv));
            }
            if let Some(v) = lt {
                topo.insert("layer_types".into(), v);
            } else {
                topo.remove("layer_types");
            }
            write_manifest(&dir, &m);
            let res = CheckpointConfig::open(&dir);
            cleanup(&dir);
            res
        };

    // Omitted and null `layer_types` match explicit equivalent periodic schedule (interval 4 & 2).
    let explicit_4 = json!([
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention"
    ]);
    let omitted_4 = open_with("lt_omit_4", 8, None, None).unwrap();
    let null_4 = open_with("lt_null_4", 8, None, Some(serde_json::Value::Null)).unwrap();
    let exp_4 = open_with("lt_exp_4", 8, None, Some(explicit_4)).unwrap();
    assert_eq!(omitted_4.layer_is_linear(), exp_4.layer_is_linear());
    assert_eq!(null_4.layer_is_linear(), exp_4.layer_is_linear());
    assert_eq!(
        omitted_4.layer_is_linear(),
        &[true, true, true, false, true, true, true, false]
    );

    let omitted_2 = open_with("lt_omit_2", 4, Some(2), None).unwrap();
    let exp_2 = open_with(
        "lt_exp_2",
        4,
        Some(2),
        Some(json!([
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention"
        ])),
    )
    .unwrap();
    assert_eq!(omitted_2.layer_is_linear(), exp_2.layer_is_linear());
    assert_eq!(omitted_2.layer_is_linear(), &[true, false, true, false]);

    // Non-periodic explicit schedule overrides periodic interval without altering order.
    let non_periodic = open_with(
        "lt_non_periodic",
        4,
        Some(4),
        Some(json!([
            "full_attention",
            "linear_attention",
            "full_attention",
            "full_attention"
        ])),
    )
    .unwrap();
    assert_eq!(non_periodic.layer_is_linear(), &[false, true, false, false]);

    // Malformed non-array, wrong length, non-string element, and unknown names fail closed.
    let bad_cases = [
        ("str", json!("linear_attention"), "must be an array"),
        ("int", json!(42), "must be an array"),
        ("obj", json!({"0": "linear_attention"}), "must be an array"),
        ("bool", json!(true), "must be an array"),
        (
            "short",
            json!(["linear_attention"]),
            "length 1 != num_layers 4",
        ),
        (
            "non_str",
            json!(["linear_attention", 1, "full_attention", "full_attention"]),
            "not a string",
        ),
        (
            "unknown",
            json!([
                "linear_attention",
                "sliding_attention",
                "linear_attention",
                "full_attention"
            ]),
            "unsupported",
        ),
        (
            "empty_name",
            json!(["", "full_attention", "full_attention", "full_attention"]),
            "unsupported",
        ),
    ];
    for (name, val, needle) in bad_cases {
        let err = open_with(&format!("lt_bad_{name}"), 4, None, Some(val))
            .expect_err(&format!("expected failure for {name}"));
        assert!(
            matches!(err, RuntimeError::Config(_)),
            "{name}: expected Config error, got {err:?}"
        );
        assert!(err.to_string().contains(needle), "{name}: {err}");
    }

    // Direct call with unvalidated zero interval fails closed rather than silently defaulting.
    let mut zero_iv = ModelConfig::qwen4_35b();
    zero_iv.full_attn_interval = 0;
    assert!(matches!(
        parse_layer_is_linear(&json!({}), &zero_iv),
        Err(RuntimeError::Config(_))
    ));
}

#[test]
fn explicit_ple_layer_ids_enforce_one_based_range_while_defaults_pass() {
    use crate::{ModelConfig, RuntimeError};
    use serde_json::json;

    // 1. ModelConfig::from_topology_json rejects explicit 0 and > num_layers.
    for (nl, ids) in [
        (4, json!([0])),
        (4, json!([2, 0])),
        (4, json!([5])),
        (1, json!([2])),
    ] {
        let err = ModelConfig::from_topology_json(&json!({
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": nl, "ple_layer_ids": ids}
        }))
        .expect_err(&format!("nl={nl} ids={ids} should fail"));
        assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("1-based range 1..="), "{err}");
    }

    // 2. Omitted and null `ple_layer_ids` on a 1-layer fixture inherit preset default cleanly.
    let omit_cfg = ModelConfig::from_topology_json(&json!({
        "model_type": "qwen4_moe",
        "text_config": {"num_hidden_layers": 1}
    }))
    .unwrap();
    assert_eq!(omit_cfg.ple_layer_ids, vec![2]);

    // 3. Explicit boundary values and empty list pass cleanly.
    let open_ckpt = |tag: &str, nl: usize, ids: Option<serde_json::Value>, keep_aux: bool| {
        let dir = qwen4_checkpoint(tag);
        let mut m = read_manifest(&dir);
        m["architecture"]["num_layers"] = json!(nl);
        let topo = m["architecture"]["topology"].as_object_mut().unwrap();
        match ids {
            Some(v) => {
                topo.insert("ple_layer_ids".into(), v);
            }
            None => {
                topo.remove("ple_layer_ids");
            }
        }
        if !keep_aux {
            m["aux_containers"] = json!({});
        }
        write_manifest(&dir, &m);
        let res = CheckpointConfig::open(&dir);
        cleanup(&dir);
        res
    };

    for (tag, nl, ids) in [
        ("ple_id_zero", 4, json!([0])),
        ("ple_id_oob", 4, json!([5])),
        ("ple_id_mixed", 4, json!([1, 5])),
        ("ple_id_1l_two", 1, json!([2])),
    ] {
        let err = open_ckpt(tag, nl, Some(ids), true).expect_err(tag);
        assert!(
            matches!(err, RuntimeError::Format(_) | RuntimeError::Config(_)),
            "{tag}: {err:?}"
        );
        assert!(
            err.to_string().contains("1-based range 1..="),
            "{tag}: {err}"
        );
    }

    let tiny_omit = open_ckpt("ple_1l_omit", 1, None, false).unwrap();
    assert_eq!(tiny_omit.layer_has_ple(), &[false]);
    let tiny_null = open_ckpt("ple_1l_null", 1, Some(serde_json::Value::Null), false).unwrap();
    assert_eq!(tiny_null.layer_has_ple(), &[false]);
    let explicit_empty = open_ckpt("ple_empty", 4, Some(json!([])), false).unwrap();
    assert_eq!(
        explicit_empty.layer_has_ple(),
        &[false, false, false, false]
    );
    let bounds = open_ckpt("ple_bounds", 4, Some(json!([4, 1])), true).unwrap();
    assert_eq!(bounds.layer_has_ple(), &[true, false, false, true]);

    // 4. Direct `parse_layer_is_linear` rejects `full_attn_interval == 0` even with explicit `layer_types`.
    let mut zero_iv_cfg = ModelConfig::qwen4_35b();
    zero_iv_cfg.num_layers = 2;
    zero_iv_cfg.full_attn_interval = 0;
    let err = crate::checkpoint::parse_layer_is_linear(
        &json!({"layer_types": ["linear_attention", "full_attention"]}),
        &zero_iv_cfg,
    )
    .expect_err("direct parse_layer_is_linear must reject full_attn_interval == 0");
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("full_attn_interval"), "{err}");
}
