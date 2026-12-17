//! 0-GPU regression tests for Metal PLE single-layer cap and exact `[hc * D, D]` /
//! `[D, D]` PLE projection shape validation across base and overlay stores.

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
    validate_loaded_ple_mask, validate_metal_single_ple, PleProjDims,
};
use super::step_support::{load_metal_bundle_locked, locked_process_profile_snapshot};
use super::store_preflight::{
    EMBED_BIASES_KEY, EMBED_SCALES_KEY, EMBED_TOKENS_BASE, EMBED_WEIGHT_KEY,
};
use crate::st::{EmbBitsTestGuard, Store, EMB_BITS};

const D: usize = 2048;
const HC: usize = 4;
const KEY_N: usize = HC * D; // 8192
const VAL_N: usize = D; // 2048
const DIMS_2048: PleProjDims = PleProjDims {
    key_n: KEY_N,
    value_n: VAL_N,
    k: D,
};

#[derive(Default)]
struct ShapeStore(HashMap<String, (String, Vec<usize>, usize)>);

impl ShapeStore {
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

    fn put_affine_q8_g64(&mut self, base: &str, rows: usize, cols: usize) {
        let wc = cols / 4;
        let ng = cols / 64;
        self.put(&format!("{base}.weight"), "U32", &[rows, wc], rows * wc * 4);
        self.put(
            &format!("{base}.scales"),
            "BF16",
            &[rows, ng],
            rows * ng * 2,
        );
        self.put(
            &format!("{base}.biases"),
            "BF16",
            &[rows, ng],
            rows * ng * 2,
        );
    }

    fn put_frt_p3(&mut self, base: &str, rows: usize, cols: usize) {
        let nc = cols / 32;
        let ng = if cols.is_multiple_of(128) {
            cols / 128
        } else {
            cols / 64
        };
        self.put(
            &format!("{base}.p3"),
            "U32",
            &[3, nc, rows],
            3 * nc * rows * 4,
        );
        self.put(&format!("{base}.d3"), "F16", &[ng, rows], ng * rows * 2);
    }

    fn put_raw_bf16(&mut self, base: &str, rows: usize, cols: usize) {
        self.put(
            &format!("{base}.weight"),
            "BF16",
            &[rows, cols],
            rows * cols * 2,
        );
    }

    fn put_trellis_k6(&mut self, base: &str, rows: usize, cols: usize) {
        let (it, ot) = (cols / 16, rows / 16);
        self.put(
            &format!("{base}.trellis"),
            "U16",
            &[it, ot, 96],
            it * ot * 96 * 2,
        );
        self.put(&format!("{base}.suh"), "F16", &[cols], cols * 2);
        self.put(&format!("{base}.svh"), "F16", &[rows], rows * 2);
    }
}

fn ple_base(layer: usize, kind: &str) -> String {
    format!("language_model.model.layers.{layer}.ple.{kind}")
}

fn build_real_ple_checkpoint(
    name: &str,
    ple_layer_ids: &[usize],
    layer_proj_rows: &[(usize, usize, usize)],
) -> PathBuf {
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

    let to_le = |xs: &[i64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let sizes = [1i64; 16];
    let offs: [i64; 16] = std::array::from_fn(|i| i as i64);
    let mut seen_layers = Vec::new();
    for &pid in ple_layer_ids {
        if pid >= 1 && !seen_layers.contains(&pid) {
            seen_layers.push(pid);
            let pfx = format!("language_model.model.layers.{}.ple.ple_embedding", pid - 1);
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
    }

    for &(layer, key_rows, val_rows) in layer_proj_rows {
        for (kind, rows) in [("key_proj", key_rows), ("value_proj", val_rows)] {
            let base = ple_base(layer, kind);
            owned.push((
                format!("{base}.weight"),
                "U32",
                vec![rows, D / 4],
                vec![0u8; rows * (D / 4) * 4],
            ));
            owned.push((
                format!("{base}.scales"),
                "BF16",
                vec![rows, D / 64],
                vec![0u8; rows * (D / 64) * 2],
            ));
            owned.push((
                format!("{base}.biases"),
                "BF16",
                vec![rows, D / 64],
                vec![0u8; rows * (D / 64) * 2],
            ));
            tensors.insert(
                base,
                json!({"codec": "affine", "bits": 8, "group_size": 64, "shape": [rows, D], "shard": EMBED_SHARD}),
            );
        }
    }

    let entries: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(&dir.join(EMBED_SHARD), &entries);

    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["num_layers"] = json!(4);
    let topo = manifest["architecture"]["topology"]
        .as_object_mut()
        .unwrap();
    topo.insert("vocab_size".into(), json!(V));
    topo.insert("ple_eos_token_id".into(), json!(V - 1));
    topo.insert("ple_layer_ids".into(), json!(ple_layer_ids));
    topo.insert("ngram_size".into(), json!(3));
    topo.insert("heads_per_ngram".into(), json!(8));
    manifest["tensors"] = Value::Object(tensors);
    write_manifest(&dir, &manifest);
    dir
}

#[test]
fn metal_rejects_multiple_ple_layers_before_global_publication() {
    // Unit-level cap: 0 or 1 enabled layer passes; >= 2 distinct layers fail closed.
    validate_metal_single_ple(&[]).unwrap();
    validate_metal_single_ple(&[false, false]).unwrap();
    validate_metal_single_ple(&[false, true, false, false]).unwrap();
    let err = validate_metal_single_ple(&[false, true, true, false]).unwrap_err();
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("2 and 3"), "{err}");

    // Even when expected == actual, post-load mask verification refuses >1 enabled PLE layer.
    let mask_err =
        validate_loaded_ple_mask(&[false, true, true, false], &[false, true, true, false])
            .unwrap_err();
    assert!(matches!(mask_err, RuntimeError::Config(_)), "{mask_err:?}");

    // Real checkpoint witness: ple_layer_ids=[2, 3] with complete valid projections on both layers.
    let _emb_guard = EmbBitsTestGuard::set(8);
    let profile_before = locked_process_profile_snapshot();
    let bad_dir = build_real_ple_checkpoint(
        "metal_ple_multi_2_3",
        &[2, 3],
        &[(1, KEY_N, VAL_N), (2, KEY_N, VAL_N)],
    );
    let res = load_metal_bundle_locked(&BackendLoadSpec::new(&bad_dir));
    cleanup(&bad_dir);
    let err = res.err().expect("ple_layer_ids=[2, 3] must be rejected");
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
    let msg = err.to_string();
    assert!(
        msg.contains("at most 1 PLE layer") && msg.contains("2 and 3"),
        "{msg}"
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(locked_process_profile_snapshot(), profile_before);
    assert_eq!(profile_before, ProcessMetalLockState::new());

    // Control: single PLE layer [2] (and duplicate [2, 2]) pass single-layer & membership preflight.
    for (name, ids) in [
        ("metal_ple_single_2", &[2][..]),
        ("metal_ple_dup_2_2", &[2, 2][..]),
    ] {
        let ok_dir = build_real_ple_checkpoint(name, ids, &[(1, KEY_N, VAL_N)]);
        let ckpt = Arc::new(CheckpointConfig::open(&ok_dir).unwrap());
        validate_metal_single_ple(ckpt.layer_has_ple()).unwrap();
        let store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();
        validate_effective_ple_membership(
            &store,
            &[],
            None,
            ckpt.layer_has_ple(),
            DIMS_2048,
            &ok_dir,
        )
        .unwrap();
        cleanup(&ok_dir);
    }
}

#[test]
fn metal_rejects_misplaced_ple_row_split_on_base_and_overlay() {
    let kb = ple_base(1, "key_proj");
    let vb = ple_base(1, "value_proj");
    let mask = [false, true, false, false];
    let all_ov = |_: &str| true;

    // 1. Misplaced row split on base store: 8128 + 2112 == 10240 vs expected 8192 + 2048.
    let mut bad_base = ShapeStore::default();
    bad_base.put_affine_q8_g64(&kb, 8128, D);
    bad_base.put_affine_q8_g64(&vb, 2112, D);
    let err = validate_effective_ple_membership_with(
        &bad_base,
        &[],
        None,
        &mask,
        DIMS_2048,
        "base_8128_2112",
        all_ov,
        ShapeStore::desc,
    )
    .unwrap_err();
    assert!(matches!(err, RuntimeError::Format(_)), "{err:?}");
    assert!(
        err.to_string()
            .contains("[8128, 2048] != expected [8192, 2048]"),
        "{err}"
    );

    // 2. Same misplaced row split supplied solely by a dense overlay (both over empty and valid base).
    let mut ok_base = ShapeStore::default();
    ok_base.put_affine_q8_g64(&kb, KEY_N, D);
    ok_base.put_affine_q8_g64(&vb, VAL_N, D);
    for (tag, base) in [
        ("empty_base", &ShapeStore::default()),
        ("valid_base", &ok_base),
    ] {
        let err = validate_effective_ple_membership_with(
            base,
            &[&bad_base],
            None,
            &mask,
            DIMS_2048,
            tag,
            all_ov,
            ShapeStore::desc,
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Format(_)), "{tag}: {err:?}");
        assert!(
            err.to_string()
                .contains("[8128, 2048] != expected [8192, 2048]"),
            "{tag}: {err}"
        );
    }

    // 3. Control: 8192 / 2048 passes on base and when supplied solely by a dense overlay.
    validate_effective_ple_membership_with(
        &ok_base,
        &[],
        None,
        &mask,
        DIMS_2048,
        "base_ctrl",
        all_ov,
        ShapeStore::desc,
    )
    .unwrap();
    validate_effective_ple_membership_with(
        &ShapeStore::default(),
        &[&ok_base],
        None,
        &mask,
        DIMS_2048,
        "ov_ctrl",
        all_ov,
        ShapeStore::desc,
    )
    .unwrap();

    // 4. Real on-disk checkpoint with 8128/2112 fails full open before mutating globals.
    let _emb_guard = EmbBitsTestGuard::set(8);
    let profile_before = locked_process_profile_snapshot();
    let bad_dir = build_real_ple_checkpoint("metal_ple_split_8128_2112", &[2], &[(1, 8128, 2112)]);
    let res = load_metal_bundle_locked(&BackendLoadSpec::new(&bad_dir));
    cleanup(&bad_dir);
    let err = res.err().expect("8128/2112 affine split must fail open");
    assert!(matches!(err, RuntimeError::Format(_)), "{err:?}");
    assert!(
        err.to_string()
            .contains("[8128, 2048] != expected [8192, 2048]"),
        "{err}"
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(locked_process_profile_snapshot(), profile_before);
}

#[test]
fn metal_rejects_misplaced_frt_raw_and_trellis_ple_row_splits() {
    let kb = ple_base(1, "key_proj");
    let vb = ple_base(1, "value_proj");
    let mask = [false, true, false, false];
    let all_ov = |_: &str| true;
    let mut ok_base = ShapeStore::default();
    ok_base.put_affine_q8_g64(&kb, KEY_N, D);
    ok_base.put_affine_q8_g64(&vb, VAL_N, D);

    let mut bad_frt = ShapeStore::default();
    bad_frt.put_frt_p3(&kb, 8128, D);
    bad_frt.put_frt_p3(&vb, 2112, D);
    let err = validate_effective_ple_membership_with(
        &ok_base,
        &[&bad_frt],
        Some(0),
        &mask,
        DIMS_2048,
        "frt_split",
        all_ov,
        ShapeStore::desc,
    )
    .unwrap_err();
    assert!(err.to_string().contains("[8128, 2048]"), "{err}");

    let mut ok_frt = ShapeStore::default();
    ok_frt.put_frt_p3(&kb, KEY_N, D);
    ok_frt.put_frt_p3(&vb, VAL_N, D);
    validate_effective_ple_membership_with(
        &ok_base,
        &[&ok_frt],
        Some(0),
        &mask,
        DIMS_2048,
        "frt_ctrl",
        all_ov,
        ShapeStore::desc,
    )
    .unwrap();

    let mut bad_raw = ShapeStore::default();
    bad_raw.put_raw_bf16(&kb, 8128, D);
    bad_raw.put_raw_bf16(&vb, 2112, D);
    assert!(validate_effective_ple_membership_with(
        &bad_raw,
        &[],
        None,
        &mask,
        DIMS_2048,
        "raw_split",
        all_ov,
        ShapeStore::desc,
    )
    .is_err());

    let mut bad_tr = ShapeStore::default();
    bad_tr.put_trellis_k6(&kb, 8128, D);
    bad_tr.put_trellis_k6(&vb, 2112, D);
    assert!(validate_effective_ple_membership_with(
        &bad_tr,
        &[],
        None,
        &mask,
        DIMS_2048,
        "trellis_split",
        all_ov,
        ShapeStore::desc,
    )
    .is_err());
}

#[test]
fn metal_frt_dtypes_group_size_and_overlay_origin_guards() {
    let kb = ple_base(1, "key_proj");
    let vb = ple_base(1, "value_proj");
    let mask = [false, true, false, false];
    let all_ov = |_: &str| true;
    let mut ok_base = ShapeStore::default();
    ok_base.put_affine_q8_g64(&kb, KEY_N, D);
    ok_base.put_affine_q8_g64(&vb, VAL_N, D);
    let check = |base: &ShapeStore, ov: &ShapeStore, frt_idx: Option<usize>, tag: &str| {
        validate_effective_ple_membership_with(
            base,
            &[ov],
            frt_idx,
            &mask,
            DIMS_2048,
            tag,
            all_ov,
            ShapeStore::desc,
        )
    };

    // U8 `.p3` with valid [3, 64, 8192] geometry must fail preflight dtype check.
    let mut u8_frt = ShapeStore::default();
    u8_frt.put(&format!("{kb}.p3"), "U8", &[3, 64, KEY_N], 3 * 64 * KEY_N);
    u8_frt.put(&format!("{kb}.d3"), "F16", &[16, KEY_N], 16 * KEY_N * 2);
    u8_frt.put_frt_p3(&vb, VAL_N, D);
    let err = check(&ok_base, &u8_frt, Some(0), "frt_u8").unwrap_err();
    assert!(err.to_string().contains("invalid FRT PLE dtypes"), "{err}");

    // `.p3/.d3` at D=2048 requires gs=128 (ng=16), `.p4/.s4` requires gs=64 (ng=32).
    let mut bad_ng_p3 = ShapeStore::default();
    bad_ng_p3.put(
        &format!("{kb}.p3"),
        "U32",
        &[3, 64, KEY_N],
        3 * 64 * KEY_N * 4,
    );
    bad_ng_p3.put(&format!("{kb}.d3"), "F16", &[32, KEY_N], 32 * KEY_N * 2);
    bad_ng_p3.put_frt_p3(&vb, VAL_N, D);
    let err = check(&ok_base, &bad_ng_p3, Some(0), "frt_p3_ng32").unwrap_err();
    assert!(err.to_string().contains("expected gs=128"), "{err}");

    let mut bad_ng_p4 = ShapeStore::default();
    bad_ng_p4.put(
        &format!("{kb}.p4"),
        "U32",
        &[4, 64, KEY_N],
        4 * 64 * KEY_N * 4,
    );
    bad_ng_p4.put(&format!("{kb}.s4"), "U32", &[16, KEY_N], 16 * KEY_N * 4);
    let err = check(&ok_base, &bad_ng_p4, Some(0), "frt_p4_ng16").unwrap_err();
    assert!(err.to_string().contains("expected gs=64"), "{err}");

    // FRT planes placed solely in Q38_DENSE4 (`frt_overlay_idx = None`) cannot bypass
    // malformed 8128/2112 affine geometry and are rejected even over valid affine weights.
    let mut bad_base = ShapeStore::default();
    bad_base.put_affine_q8_g64(&kb, 8128, D);
    bad_base.put_affine_q8_g64(&vb, 2112, D);
    let mut dense4_frt = ShapeStore::default();
    dense4_frt.put_frt_p3(&kb, KEY_N, D);
    dense4_frt.put_frt_p3(&vb, VAL_N, D);
    let err = check(&bad_base, &dense4_frt, None, "dense4_frt_bad_affine").unwrap_err();
    assert!(
        err.to_string()
            .contains("[8128, 2048] != expected [8192, 2048]"),
        "{err}"
    );
    let err = check(&ok_base, &dense4_frt, None, "dense4_frt_ok_affine").unwrap_err();
    assert!(err.to_string().contains("route-A overlay"), "{err}");
}

#[test]
fn metal_nested_ple_mismatch_and_pre_reap_ordering() {
    // Nested `text_config.ple_layer_ids=[2]` with outer `[2, 3]` fails closed.
    let _emb_guard = EmbBitsTestGuard::set(8);
    let profile_before = locked_process_profile_snapshot();
    let nest_dir =
        build_real_ple_checkpoint("metal_ple_nested_mismatch", &[2], &[(1, KEY_N, VAL_N)]);
    let mut manifest = read_manifest(&nest_dir);
    let topo = manifest["architecture"]["topology"]
        .as_object_mut()
        .unwrap();
    topo.insert("ple_layer_ids".into(), json!([2, 3]));
    topo.insert(
        "text_config".into(),
        json!({"vocab_size": 16, "hidden_size": D, "num_hidden_layers": 4, "ple_layer_ids": [2]}),
    );
    write_manifest(&nest_dir, &manifest);
    let res = load_metal_bundle_locked(&BackendLoadSpec::new(&nest_dir));
    cleanup(&nest_dir);
    let err = res
        .err()
        .expect("divergent nested/outer ple_layer_ids must fail");
    assert!(matches!(err, RuntimeError::Format(_)), "{err:?}");
    assert!(
        err.to_string()
            .contains("checkpoint ple_layer_ids [2] != Metal ModelCfg ple_layer_ids [2, 3]"),
        "{err}"
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    assert_eq!(locked_process_profile_snapshot(), profile_before);

    // Source contracts: FRT never enters `a8_g128`, and quarantine reap runs
    // only after `validate_metal_single_ple` and `validate_checkpoint_model_cfg`.
    let enc_ple = include_str!("../q38c/eng/enc_ple.rs");
    assert!(enc_ple.contains("!p.kv.fr && p.kv.bits == 8 && p.kv.gs == 128"));
    let step = include_str!("step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let single = lb.find("validate_metal_single_ple(").unwrap();
    let mcfg = lb.find("validate_checkpoint_model_cfg(").unwrap();
    let reap = lb.find("reap_quarantined_devices();").unwrap();
    let store = lb.find("Store::try_open_checkpoint(").unwrap();
    assert!(single < mcfg && mcfg < reap && reap < store);
}
