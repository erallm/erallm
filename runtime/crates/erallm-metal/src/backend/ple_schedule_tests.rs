//! 0-GPU tests for Metal PLE layer membership preflight, post-load PLE mask verification, and
//! Metal layer-schedule resolution (`layer_types` / `full_attention_interval`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use erallm_runtime::fixtures::{
    cleanup, qwen4_checkpoint, read_manifest, write_manifest, write_safetensors, EMBED_SHARD,
};
use erallm_runtime::{BackendLoadSpec, CheckpointConfig, RuntimeError};
use serde_json::{json, Value};

use super::open_guards::{ProcessMetalLockState, TensorShapeDesc};
use super::ple_preflight::{
    validate_effective_ple_membership, validate_effective_ple_membership_with,
    validate_loaded_ple_mask, PleProjDims,
};
use super::step_support::{load_metal_bundle_locked, locked_process_profile_snapshot};
use super::store_preflight::{
    EMBED_BIASES_KEY, EMBED_SCALES_KEY, EMBED_TOKENS_BASE, EMBED_WEIGHT_KEY,
};
use crate::st::{EmbBitsTestGuard, Store, EMB_BITS};

const FAKE_DIMS: PleProjDims = PleProjDims {
    key_n: 128,
    value_n: 128,
    k: 128,
};

const REAL_DIMS: PleProjDims = PleProjDims {
    key_n: 8192,
    value_n: 2048,
    k: 2048,
};

#[derive(Default)]
struct FakeStore(HashMap<String, (String, Vec<usize>, usize)>);

impl FakeStore {
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: usize) {
        self.0
            .insert(name.to_string(), (dtype.to_string(), shape.to_vec(), bytes));
    }

    fn desc(&self, name: &str) -> Option<TensorShapeDesc<'_>> {
        let (dt, sh, len) = self.0.get(name)?;
        Some(TensorShapeDesc {
            dtype: dt,
            shape: sh,
            byte_len: *len,
        })
    }

    fn put_affine(&mut self, base: &str) {
        self.put(&format!("{base}.weight"), "U32", &[128, 32], 128 * 32 * 4);
        self.put(&format!("{base}.scales"), "BF16", &[128, 2], 128 * 2 * 2);
        self.put(&format!("{base}.biases"), "BF16", &[128, 2], 128 * 2 * 2);
    }

    fn put_raw_bf16(&mut self, base: &str) {
        self.put(
            &format!("{base}.weight"),
            "BF16",
            &[128, 128],
            128 * 128 * 2,
        );
    }

    fn put_trellis(&mut self, base: &str) {
        self.put(
            &format!("{base}.trellis"),
            "U16",
            &[8, 8, 96],
            8 * 8 * 96 * 2,
        );
        self.put(&format!("{base}.suh"), "F16", &[128], 256);
        self.put(&format!("{base}.svh"), "F16", &[128], 256);
    }
}

fn ple_base(layer: usize, kind: &str) -> String {
    format!("language_model.model.layers.{layer}.ple.{kind}")
}

fn assert_format_err<T: std::fmt::Debug>(res: erallm_runtime::Result<T>, needles: &[&str]) {
    let err = res.expect_err("expected Format error");
    assert!(
        matches!(err, RuntimeError::Format(_)),
        "expected Format error, got {err:?}"
    );
    let msg = err.to_string();
    for needle in needles {
        assert!(msg.contains(needle), "expected '{needle}' in '{msg}'");
    }
}

fn assert_config_err<T: std::fmt::Debug>(res: erallm_runtime::Result<T>, needles: &[&str]) {
    let err = res.expect_err("expected Config error");
    assert!(
        matches!(err, RuntimeError::Config(_)),
        "expected Config error, got {err:?}"
    );
    let msg = err.to_string();
    for needle in needles {
        assert!(msg.contains(needle), "expected '{needle}' in '{msg}'");
    }
}

#[derive(Clone, Copy)]
enum ProjKind {
    Affine,
    Trellis,
}

type OwnedTensor = (String, &'static str, Vec<usize>, Vec<u8>);
type PleCase<'a> = (&'a str, &'a [(usize, ProjKind)], &'a [&'a str]);

fn push_ple_proj_pair(
    owned: &mut Vec<OwnedTensor>,
    tensors: &mut serde_json::Map<String, Value>,
    base_pfx: &str,
    kind: ProjKind,
) {
    for (proj, rows) in [
        ("key_proj", REAL_DIMS.key_n),
        ("value_proj", REAL_DIMS.value_n),
    ] {
        let base = format!("{base_pfx}.{proj}");
        let k = REAL_DIMS.k;
        match kind {
            ProjKind::Affine => {
                let wc = k / 4;
                let ng = k / 64;
                owned.push((
                    format!("{base}.weight"),
                    "U32",
                    vec![rows, wc],
                    vec![0u8; rows * wc * 4],
                ));
                owned.push((
                    format!("{base}.scales"),
                    "BF16",
                    vec![rows, ng],
                    vec![0u8; rows * ng * 2],
                ));
                owned.push((
                    format!("{base}.biases"),
                    "BF16",
                    vec![rows, ng],
                    vec![0u8; rows * ng * 2],
                ));
                tensors.insert(
                    base,
                    json!({"codec": "affine", "bits": 8, "group_size": 64, "shape": [rows, k], "shard": EMBED_SHARD}),
                );
            }
            ProjKind::Trellis => {
                let (it, ot) = (k / 16, rows / 16);
                owned.push((
                    format!("{base}.trellis"),
                    "U16",
                    vec![it, ot, 96],
                    vec![0u8; it * ot * 96 * 2],
                ));
                owned.push((format!("{base}.suh"), "F16", vec![k], vec![0u8; k * 2]));
                owned.push((
                    format!("{base}.svh"),
                    "F16",
                    vec![rows],
                    vec![0u8; rows * 2],
                ));
                tensors.insert(
                    base,
                    json!({"codec": "trellis-w15", "rate_n": 96, "shape": [rows, k], "shard": EMBED_SHARD}),
                );
            }
        }
    }
}

fn check_fake_ple(
    base: &FakeStore,
    ovs: &[&FakeStore],
    mask: &[bool],
    ov_ok: fn(&str) -> bool,
) -> erallm_runtime::Result<()> {
    validate_effective_ple_membership_with(
        base,
        ovs,
        None,
        mask,
        FAKE_DIMS,
        "ckpt",
        ov_ok,
        FakeStore::desc,
    )
}

fn build_ple_checkpoint(
    name: &str,
    num_layers: usize,
    ple_layer_ids: &[usize],
    ple_projs: &[(usize, ProjKind)],
    include_mtp_ple: bool,
    layer_types: Option<Value>,
) -> PathBuf {
    const D: usize = 2048;
    const V: usize = 16;
    let dir = qwen4_checkpoint(name);
    let _ = std::fs::remove_file(dir.join("weights_00001.bin"));

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            EMBED_WEIGHT_KEY.into(),
            "U32",
            vec![V, D / 8],
            vec![0u8; V * (D / 8) * 4],
        ),
        (
            EMBED_SCALES_KEY.into(),
            "BF16",
            vec![V, D / 64],
            vec![0u8; V * (D / 64) * 2],
        ),
        (
            EMBED_BIASES_KEY.into(),
            "BF16",
            vec![V, D / 64],
            vec![0u8; V * (D / 64) * 2],
        ),
        (
            "language_model.lm_head.weight".into(),
            "U32",
            vec![V, D / 4],
            vec![0u8; V * (D / 4) * 4],
        ),
        (
            "language_model.lm_head.scales".into(),
            "BF16",
            vec![V, D / 64],
            vec![0u8; V * (D / 64) * 2],
        ),
        (
            "language_model.lm_head.biases".into(),
            "BF16",
            vec![V, D / 64],
            vec![0u8; V * (D / 64) * 2],
        ),
    ];
    let mut tensors = serde_json::Map::new();
    tensors.insert(
        EMBED_TOKENS_BASE.into(),
        json!({"codec": "affine", "bits": 4, "group_size": 64, "shape": [V, D], "shard": EMBED_SHARD}),
    );
    tensors.insert(
        "language_model.lm_head".into(),
        json!({"codec": "affine", "bits": 8, "group_size": 64, "shape": [V, D], "shard": EMBED_SHARD}),
    );

    if let Some(&first_id) = ple_layer_ids.first().filter(|&&id| id >= 1) {
        let pfx = format!(
            "language_model.model.layers.{}.ple.ple_embedding",
            first_id - 1
        );
        let to_le = |xs: &[i64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let sizes = [1i64; 16];
        let offs: [i64; 16] = std::array::from_fn(|i| i as i64);
        for (suffix, vals) in [
            ("layer_multipliers", &[1i64, 2, 3][..]),
            ("ngram_heads_vocab_sizes", &sizes[..]),
            ("ngram_heads_offsets", &offs[..]),
        ] {
            let key = format!("{pfx}.{suffix}");
            owned.push((key.clone(), "I64", vec![vals.len()], to_le(vals)));
            tensors.insert(
                key,
                json!({"codec": "raw", "dtype": "I64", "shape": [vals.len()], "shard": EMBED_SHARD}),
            );
        }
    }

    for &(layer, kind) in ple_projs {
        push_ple_proj_pair(
            &mut owned,
            &mut tensors,
            &format!("language_model.model.layers.{layer}.ple"),
            kind,
        );
    }
    if include_mtp_ple {
        push_ple_proj_pair(
            &mut owned,
            &mut tensors,
            "language_model.mtp.layers.0.ple",
            ProjKind::Affine,
        );
    }

    let entries: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(&dir.join(EMBED_SHARD), &entries);

    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["num_layers"] = json!(num_layers);
    let topo = manifest["architecture"]["topology"]
        .as_object_mut()
        .unwrap();
    topo.insert("vocab_size".into(), json!(V));
    topo.insert("ple_eos_token_id".into(), json!(V - 1));
    topo.insert("ple_layer_ids".into(), json!(ple_layer_ids));
    topo.insert("ngram_size".into(), json!(3));
    topo.insert("heads_per_ngram".into(), json!(8));
    if let Some(lt) = layer_types {
        topo.insert("layer_types".into(), lt);
    }
    manifest["tensors"] = Value::Object(tensors);
    write_manifest(&dir, &manifest);
    dir
}

#[test]
fn ple_membership_handles_affine_raw_trellis_and_mtp() {
    let check = check_fake_ple;
    let all_ov: fn(&str) -> bool = |_| true;

    // Matching affine, raw BF16, trellis, multi-layer, empty mask, and separate MTP PLE pass.
    for setup in [
        FakeStore::put_affine as fn(&mut FakeStore, &str),
        FakeStore::put_raw_bf16,
        FakeStore::put_trellis,
    ] {
        let mut st = FakeStore::default();
        setup(&mut st, &ple_base(1, "key_proj"));
        setup(&mut st, &ple_base(1, "value_proj"));
        // MTP PLE tensors are kept strictly separate from trunk layer_has_ple.
        st.put_affine("language_model.mtp.layers.0.ple.key_proj");
        st.put_trellis("language_model.mtp.layers.0.ple.value_proj");
        check(&st, &[], &[false, true, false, false], all_ov).unwrap();
    }
    let mut multi = FakeStore::default();
    for l in [1, 3] {
        multi.put_affine(&ple_base(l, "key_proj"));
        multi.put_affine(&ple_base(l, "value_proj"));
    }
    assert_config_err(
        check(&multi, &[], &[false, true, false, true], all_ov),
        &["at most 1 PLE layer", "2 and 4"],
    );
    check(&FakeStore::default(), &[], &[false, false], all_ov).unwrap();

    // Missing declared PLE pair (and single side) fail closed; MTP cannot satisfy trunk layer 0.
    let mut mtp_only = FakeStore::default();
    mtp_only.put_affine("language_model.mtp.layers.0.ple.key_proj");
    mtp_only.put_affine("language_model.mtp.layers.0.ple.value_proj");
    assert_format_err(
        check(&mtp_only, &[], &[true, false], all_ov),
        &["missing declared PLE projections", "layer 0"],
    );
    let mut k_only = FakeStore::default();
    k_only.put_affine(&ple_base(1, "key_proj"));
    assert_format_err(
        check(&k_only, &[], &[false, true], all_ov),
        &["missing declared PLE projection 'value_proj'", "layer 1"],
    );

    // Incomplete affine / trellis triplets, mixed families, and bad dtype fail closed.
    let mut no_bias = FakeStore::default();
    no_bias.put(
        &format!("{}.weight", ple_base(1, "key_proj")),
        "U32",
        &[64, 16],
        4096,
    );
    no_bias.put(
        &format!("{}.scales", ple_base(1, "key_proj")),
        "BF16",
        &[64, 1],
        128,
    );
    no_bias.put_affine(&ple_base(1, "value_proj"));
    assert_format_err(
        check(&no_bias, &[], &[false, true], all_ov),
        &["incomplete affine companion pair"],
    );
    let mut no_svh = FakeStore::default();
    no_svh.put(
        &format!("{}.trellis", ple_base(1, "key_proj")),
        "U16",
        &[4, 4, 64],
        2048,
    );
    no_svh.put(
        &format!("{}.suh", ple_base(1, "key_proj")),
        "F16",
        &[64],
        128,
    );
    no_svh.put_trellis(&ple_base(1, "value_proj"));
    assert_format_err(
        check(&no_svh, &[], &[false, true], all_ov),
        &["incomplete STQ trellis"],
    );
    let mut mixed_pair = FakeStore::default();
    mixed_pair.put_affine(&ple_base(1, "key_proj"));
    mixed_pair.put_trellis(&ple_base(1, "value_proj"));
    assert_format_err(
        check(&mixed_pair, &[], &[false, true], all_ov),
        &["mix projection families"],
    );
    let mut u32_raw = FakeStore::default();
    u32_raw.put(
        &format!("{}.weight", ple_base(1, "key_proj")),
        "U32",
        &[64, 16],
        4096,
    );
    u32_raw.put(
        &format!("{}.weight", ple_base(1, "value_proj")),
        "U32",
        &[64, 16],
        4096,
    );
    assert_format_err(
        check(&u32_raw, &[], &[false, true], all_ov),
        &["without affine .scales/.biases"],
    );
}

#[test]
fn ple_membership_respects_overlays_and_precedence() {
    let check = check_fake_ple;
    let all_ov: fn(&str) -> bool = |_| true;
    let only_l1: fn(&str) -> bool = |k| k.contains("model.layers.1.");

    // Extra undeclared affine, trellis, and FRT plane fail closed on base and overlay.
    let mut extra_aff = FakeStore::default();
    extra_aff.put_affine(&ple_base(0, "key_proj"));
    extra_aff.put_affine(&ple_base(0, "value_proj"));
    assert_format_err(
        check(&extra_aff, &[], &[false, false], all_ov),
        &["undeclared PLE projection on layer 0"],
    );
    let mut extra_tr = FakeStore::default();
    extra_tr.put_trellis(&ple_base(0, "key_proj"));
    extra_tr.put_trellis(&ple_base(0, "value_proj"));
    assert_format_err(
        check(&extra_tr, &[], &[false, false], all_ov),
        &["undeclared PLE projection on layer 0", "trellis"],
    );
    let mut extra_frt = FakeStore::default();
    extra_frt.put(
        &format!("{}.p3", ple_base(0, "key_proj")),
        "U32",
        &[3, 2, 64],
        1536,
    );
    assert_format_err(
        check(
            &FakeStore::default(),
            &[&extra_frt],
            &[false, false],
            all_ov,
        ),
        &["undeclared PLE projection on layer 0", "key_proj.p3"],
    );

    // Overlay lookup precedence and layer filtering (`ov_ok`).
    let mut ov_l0_and_l1 = FakeStore::default();
    for l in [0, 1] {
        ov_l0_and_l1.put_affine(&ple_base(l, "key_proj"));
        ov_l0_and_l1.put_affine(&ple_base(l, "value_proj"));
    }
    let empty = FakeStore::default();
    assert_format_err(
        check(&empty, &[&ov_l0_and_l1], &[false, true], all_ov),
        &["undeclared PLE projection on layer 0"],
    );
    check(&empty, &[&ov_l0_and_l1], &[false, true], only_l1).unwrap();
    assert_format_err(
        check(&empty, &[&ov_l0_and_l1], &[true, false], only_l1),
        &["missing declared PLE projections", "layer 0"],
    );

    // Higher-precedence overlay shadows incomplete lower overlay; incomplete higher overlay rejects.
    let mut ov_complete = FakeStore::default();
    ov_complete.put_affine(&ple_base(1, "key_proj"));
    ov_complete.put_affine(&ple_base(1, "value_proj"));
    let mut ov_partial = FakeStore::default();
    ov_partial.put(
        &format!("{}.weight", ple_base(1, "key_proj")),
        "U32",
        &[64, 16],
        4096,
    );
    check(
        &ov_complete,
        &[&ov_complete, &ov_partial],
        &[false, true],
        all_ov,
    )
    .unwrap();
    assert_format_err(
        check(
            &ov_complete,
            &[&ov_partial, &ov_complete],
            &[false, true],
            all_ov,
        ),
        &["mixed-origin affine PLE projection"],
    );

    // Overlay-only STQ trellis on a declared layer fails closed (must live in base store).
    let mut ov_tr = FakeStore::default();
    ov_tr.put_trellis(&ple_base(1, "key_proj"));
    ov_tr.put_trellis(&ple_base(1, "value_proj"));
    assert_format_err(
        check(&empty, &[&ov_tr], &[false, true], all_ov),
        &["must reside in base store"],
    );
}

#[test]
fn load_metal_bundle_rejects_ple_membership_mismatch_before_global_mutation() {
    let _emb_guard = EmbBitsTestGuard::set(8);
    let profile_before = locked_process_profile_snapshot();

    let cases: [PleCase<'_>; 3] = [
        (
            "metal_ple_missing",
            &[],
            &["missing declared PLE projections", "layer 1"],
        ),
        (
            "metal_ple_extra_affine",
            &[(0, ProjKind::Affine), (1, ProjKind::Affine)],
            &["undeclared PLE projection on layer 0"],
        ),
        (
            "metal_ple_extra_trellis",
            &[(0, ProjKind::Trellis), (1, ProjKind::Affine)],
            &["undeclared PLE projection on layer 0"],
        ),
    ];
    for (name, projs, needles) in cases {
        let dir = build_ple_checkpoint(name, 4, &[2], projs, false, None);
        let res = load_metal_bundle_locked(&BackendLoadSpec::new(&dir));
        cleanup(&dir);
        assert_format_err(res.map(|_| ()), needles);
        assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
        assert_eq!(locked_process_profile_snapshot(), profile_before);
        assert_eq!(profile_before, ProcessMetalLockState::new());
    }

    // Matching real checkpoint with extra MTP PLE passes effective store preflight cleanly.
    let ok_dir = build_ple_checkpoint(
        "metal_ple_ok_mtp",
        4,
        &[2],
        &[(1, ProjKind::Affine)],
        true,
        None,
    );
    let ckpt = Arc::new(CheckpointConfig::open(&ok_dir).unwrap());
    let store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();
    validate_effective_ple_membership(&store, &[], None, ckpt.layer_has_ple(), REAL_DIMS, &ok_dir)
        .unwrap();
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    cleanup(&ok_dir);

    // Malformed layer_types rejected at CheckpointConfig::open before touching globals.
    let bad_lt_dir = build_ple_checkpoint(
        "metal_ple_bad_lt",
        4,
        &[2],
        &[(1, ProjKind::Affine)],
        false,
        Some(json!("linear_attention")),
    );
    let res = load_metal_bundle_locked(&BackendLoadSpec::new(&bad_lt_dir));
    cleanup(&bad_lt_dir);
    assert_config_err(res.map(|_| ()), &["layer_types must be an array"]);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
}

#[test]
fn loaded_ple_mask_and_metal_layer_schedule_resolution() {
    validate_loaded_ple_mask(&[false, true, false], &[false, true, false]).unwrap();
    validate_loaded_ple_mask(&[], &[]).unwrap();

    // Same count (1 vs 1) on different layer indices must be rejected.
    assert_config_err(
        validate_loaded_ple_mask(&[false, true], &[true, false]),
        &["missing_layers=[1]", "unexpected_layers=[0]"],
    );
    assert_config_err(
        validate_loaded_ple_mask(&[false, true], &[false, false]),
        &["missing_layers=[1]"],
    );
    assert_config_err(
        validate_loaded_ple_mask(&[false, false], &[false, true]),
        &["unexpected_layers=[1]"],
    );
    assert_config_err(
        validate_loaded_ple_mask(&[false], &[false, false]),
        &["length 2 != expected 1"],
    );

    // Standalone Metal schedule helper matches explicit periodic and non-periodic schedules.
    let omit = crate::eng::resolve_layer_is_linear_from_cfg(&json!({
        "model_type": "qwen4_moe",
        "text_config": {"num_hidden_layers": 6, "full_attention_interval": 3}
    }))
    .unwrap();
    let explicit = crate::eng::resolve_layer_is_linear_from_cfg(&json!({
        "model_type": "qwen4_moe",
        "num_hidden_layers": 6,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ]
    }))
    .unwrap();
    assert_eq!(omit, explicit);
    assert_eq!(omit, vec![true, true, false, true, true, false]);

    let non_periodic = crate::eng::resolve_layer_is_linear_from_cfg(&json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["full_attention", "linear_attention", "full_attention", "full_attention"]
        }
    }))
    .unwrap();
    assert_eq!(non_periodic, vec![false, true, false, false]);

    for bad in [
        json!({"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 4, "layer_types": 7}}),
        json!({"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 2, "layer_types": ["linear_attention", "mystery"]}}),
        json!({"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 2, "full_attention_interval": 0}}),
    ] {
        assert_config_err(crate::eng::resolve_layer_is_linear_from_cfg(&bad), &[]);
    }

    // Store-attached CheckpointConfig schedule is reused directly (even with omitted layer_types).
    let dir = build_ple_checkpoint("metal_sched_store", 4, &[2], &[], false, None);
    let ckpt = Arc::new(CheckpointConfig::open(&dir).unwrap());
    let store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();
    assert_eq!(
        crate::eng::resolve_layer_is_linear(&store, &Value::Null).unwrap(),
        vec![true, true, true, false]
    );
    cleanup(&dir);

    // Source contracts: no raw `layer_types` unwrap in layer_load; preflight & post-load gates wired.
    let ll = include_str!("../q38c/eng/layer_load.rs");
    assert!(!ll.contains("layer_types"));
    let run = include_str!("../q38c/run/mod.rs");
    let res_pos = run
        .find("eng::resolve_layer_is_linear(store, &cfg)")
        .unwrap();
    let scope_pos = run.find("std::thread::scope(|sc|").unwrap();
    assert!(res_pos < scope_pos);
    assert!(run.contains("eng::load_layer(&dev, &ld, l, layer_is_linear[l])"));
    let step = include_str!("step_support.rs");
    let vf = &step[step.find("fn verify_loaded_model_and_ple(").unwrap()
        ..step.find("struct LockedMetalLoad").unwrap()];
    assert!(vf.contains("validate_loaded_ple_mask(checkpoint.layer_has_ple(), &actual_ple_mask)?"));
}

#[test]
fn ple_membership_rejects_mixed_frt_overlay_and_mismatched_affine_quant() {
    let kb = ple_base(1, "key_proj");
    let vb = ple_base(1, "value_proj");
    let mut base = FakeStore::default();
    base.put_affine(&kb); // 8-bit g64 (k=128)
    base.put_affine(&vb); // 8-bit g64 (k=128)
    let check_ov = |ov: &FakeStore, tag: &str| {
        validate_effective_ple_membership_with(
            &base,
            &[ov],
            Some(0),
            &[false, true],
            FAKE_DIMS,
            tag,
            |_| true,
            FakeStore::desc,
        )
    };

    // 1. P1 #1a: overlay with only `key_proj.p3` (incomplete FRT) fails preflight.
    let mut ov_p3_only = FakeStore::default();
    ov_p3_only.put(&format!("{kb}.p3"), "U32", &[3, 4, 128], 3 * 4 * 128 * 4);
    assert_format_err(
        check_ov(&ov_p3_only, "frt_p3_only"),
        &["incomplete FRT PLE overlay", ".p3 present without .d3"],
    );

    // 2. P1 #1b: overlay with complete FRT on `key_proj` only (mixed 3-bit FRT / 8-bit affine) fails.
    let mut ov_half_frt = FakeStore::default();
    ov_half_frt.put(&format!("{kb}.p3"), "U32", &[3, 4, 128], 3 * 4 * 128 * 4);
    ov_half_frt.put(&format!("{kb}.d3"), "F16", &[1, 128], 128 * 2);
    assert_format_err(
        check_ov(&ov_half_frt, "frt_half"),
        &["mix projection families or quantization", "AffineFrt"],
    );

    // 3. Control: matching complete FRT on both key_proj and value_proj passes cleanly.
    let mut ov_full_frt = ov_half_frt;
    ov_full_frt.put(&format!("{vb}.p3"), "U32", &[3, 4, 128], 3 * 4 * 128 * 4);
    ov_full_frt.put(&format!("{vb}.d3"), "F16", &[1, 128], 128 * 2);
    check_ov(&ov_full_frt, "frt_full").expect("matching FRT overlay pair passes");

    // 3b. Complete FRT pair must NOT mask stray/orphan sibling FRT planes (.p5/.s4p or mixed .p3 with .p4/.s4).
    let mut ov_p3_stray_p5 = FakeStore::default();
    for b in [&kb, &vb] {
        ov_p3_stray_p5.put(&format!("{b}.p3"), "U32", &[3, 4, 128], 3 * 4 * 128 * 4);
        ov_p3_stray_p5.put(&format!("{b}.d3"), "F16", &[1, 128], 128 * 2);
    }
    ov_p3_stray_p5.put(&format!("{kb}.p5"), "U32", &[5, 4, 128], 5 * 4 * 128 * 4);
    assert_format_err(
        check_ov(&ov_p3_stray_p5, "frt_stray_p5"),
        &["conflicting FRT plane", ".p5"],
    );

    let mut ov_p4_stray_p3 = FakeStore::default();
    for b in [&kb, &vb] {
        ov_p4_stray_p3.put(&format!("{b}.p4"), "U32", &[4, 4, 128], 4 * 4 * 128 * 4);
        ov_p4_stray_p3.put(&format!("{b}.s4"), "U32", &[2, 128], 2 * 128 * 4);
    }
    ov_p4_stray_p3.put(&format!("{kb}.p3"), "U32", &[3, 4, 128], 3 * 4 * 128 * 4);
    assert_format_err(
        check_ov(&ov_p4_stray_p3, "frt_p4_stray_p3"),
        &["conflicting FRT plane", ".p3"],
    );

    // 4. P1 #2: overlay replacing only `key_proj` with 4-bit g64 while base `value_proj` stays 8-bit g64 fails.
    let mut ov_k4 = FakeStore::default();
    ov_k4.put(&format!("{kb}.weight"), "U32", &[128, 16], 128 * 16 * 4);
    ov_k4.put(&format!("{kb}.scales"), "BF16", &[128, 2], 128 * 2 * 2);
    ov_k4.put(&format!("{kb}.biases"), "BF16", &[128, 2], 128 * 2 * 2);
    assert_format_err(
        check_ov(&ov_k4, "mixed_4b_8b"),
        &[
            "mix projection families or quantization",
            "bits: 4",
            "bits: 8",
        ],
    );

    // 5. Control: matching 4-bit g64 overlay on both key_proj and value_proj passes cleanly.
    let mut ov_both4 = ov_k4;
    ov_both4.put(&format!("{vb}.weight"), "U32", &[128, 16], 128 * 16 * 4);
    ov_both4.put(&format!("{vb}.scales"), "BF16", &[128, 2], 128 * 2 * 2);
    ov_both4.put(&format!("{vb}.biases"), "BF16", &[128, 2], 128 * 2 * 2);
    check_ov(&ov_both4, "both_4b").expect("matching 4-bit affine overlay pair passes");
}
