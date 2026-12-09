//! CUDA MoE layout gate and shared-expert width tests (0-GPU).

use erallm_format::Manifest;
use serde_json::{json, Value};

use crate::moe_layout::validate_cuda_moe_layout;

fn groups(counts: &[usize]) -> Value {
    Value::Array(
        counts
            .iter()
            .enumerate()
            .map(|(i, &c)| json!({"group_id": i, "count": c, "rate_n": 32, "shard": "s.safetensors"}))
            .collect(),
    )
}

fn manifest(prefix: &str, g: &[usize], u: &[usize], d: &[usize]) -> Manifest {
    let t = |c: &[usize]| json!({"codec": "trellis-w15", "shape": [c.iter().sum::<usize>(), 64, 32], "groups": groups(c)});
    let mut tensors = serde_json::Map::new();
    tensors.insert(format!("{prefix}mlp.switch_mlp.gate_proj"), t(g));
    tensors.insert(format!("{prefix}mlp.switch_mlp.up_proj"), t(u));
    tensors.insert(format!("{prefix}mlp.switch_mlp.down_proj"), t(d));
    serde_json::from_value(json!({
        "format": "erallm-checkpoint", "format_version": 1,
        "architecture": {"id": "qwen4_moe", "num_layers": 1, "hidden_size": 32, "topology": {}},
        "codecs": {}, "eos_token_ids": [1], "aux_containers": {}, "tensors": tensors
    }))
    .unwrap()
}

const TRUNK: &str = "language_model.model.layers.0.";
const MTP: &str = "language_model.mtp.layers.0.";

#[test]
fn aligned_groups_pass_and_misaligned_fail_closed() {
    let none = |_: &str| false;
    validate_cuda_moe_layout(&manifest(TRUNK, &[2, 1], &[2, 1], &[2, 1]), none).unwrap();

    let e = validate_cuda_moe_layout(&manifest(TRUNK, &[2, 1], &[3], &[2, 1]), none).unwrap_err();
    assert!(e.to_string().contains("group counts differ"), "{e}");

    let e =
        validate_cuda_moe_layout(&manifest(TRUNK, &[2, 1], &[1, 2], &[2, 1]), none).unwrap_err();
    assert!(e.to_string().contains("expert counts differ"), "{e}");

    let mut m = manifest(TRUNK, &[3], &[3], &[3]);
    m.tensors
        .remove(&format!("{TRUNK}mlp.switch_mlp.down_proj"));
    let e = validate_cuda_moe_layout(&m, none).unwrap_err();
    assert!(e.to_string().contains("sibling"), "{e}");
}

#[test]
fn bare_single_group_is_mtp_only() {
    let bare = |k: &str| k.ends_with("_proj.trellis");
    validate_cuda_moe_layout(&manifest(MTP, &[3], &[3], &[3]), bare).unwrap();
    let e = validate_cuda_moe_layout(&manifest(TRUNK, &[3], &[3], &[3]), bare).unwrap_err();
    assert!(e.to_string().contains("bare single-group"), "{e}");
}

#[test]
fn mixed_bare_and_suffixed_projections_fail_closed() {
    // gate bare with up/down `.g0`, and each other single-projection mix, on trunk and MTP.
    for bare_proj in ["gate_proj", "up_proj", "down_proj"] {
        let only = |k: &str| k.ends_with(&format!("{bare_proj}.trellis"));
        for prefix in [TRUNK, MTP] {
            let e =
                validate_cuda_moe_layout(&manifest(prefix, &[3], &[3], &[3]), only).unwrap_err();
            assert!(
                e.to_string().contains("mixes bare"),
                "{bare_proj} {prefix}: {e}"
            );
        }
    }
    let up_down = |k: &str| k.ends_with("up_proj.trellis") || k.ends_with("down_proj.trellis");
    let e = validate_cuda_moe_layout(&manifest(MTP, &[3], &[3], &[3]), up_down).unwrap_err();
    assert!(e.to_string().contains("mixes bare"), "{e}");
}

#[test]
fn shared_expert_width_must_match_moe_width() {
    let mut cfg = erallm_runtime::ModelConfig::qwen4_35b();
    cfg.shared_intermediate_size = cfg.moe_intermediate_size * 2;
    let e = crate::validate_cuda_model_limits(&cfg, 2, 0).unwrap_err();
    assert!(
        e.to_string().contains("shared_expert_intermediate_size"),
        "{e}"
    );
}
