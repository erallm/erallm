//! Native v1 [`CheckpointBundle`] tests (0-GPU): EOS resolution, RoPE tables, affine embed
//! lookup, geometry mismatch, and gate ordering.

use erallm_runtime::fixtures::{
    cleanup, qwen4_checkpoint, qwen4_embed_checkpoint, read_manifest, write_manifest,
    write_safetensors, EMBED_SHARD,
};
use erallm_runtime::{CheckpointMeta, ModelConfig, QuantHint, RopeConfig, RopeTable, RuntimeError};
use serde_json::json;

use crate::{validate_cuda_bundle_meta_limits, validate_cuda_model_limits, CheckpointBundle};

#[test]
fn checkpoint_bundle_eos_rope_and_embed_host_table() {
    let dir = qwen4_embed_checkpoint("cuda_bundle_embed", 4, 4);
    let b = CheckpointBundle::open(&dir).expect("open native bundle");
    assert_eq!(b.eos_token_ids(), &[248_046, 248_044]);
    assert_eq!(b.primary_eos_id(), 3);
    assert_eq!(b.checkpoint().ple_eos_token_id().unwrap(), 3);
    assert_eq!(b.store().files().len(), 1);
    assert!(b.ple_header().is_some());

    let rope = b.build_rope_table(16).expect("rope table");
    assert!(rope.half_dim() > 0);
    assert!((f64::from(rope.cos_row(0).unwrap()[0]) - b.config().rope.mscale()).abs() < 1e-6);
    assert_eq!(rope.sin_row(0).unwrap()[0], 0.0);
    let def = RopeTable::build(&RopeConfig::default_qwen4(), 8).expect("default rope");
    assert_eq!(def.cos_row(0).unwrap()[0], 1.0);

    let emb = b.open_embed_table().expect("open embed");
    assert_eq!(
        (emb.bits(), emb.hidden_size(), emb.vocab_size()),
        (4, 2048, 4)
    );
    let mut hc = vec![0.0f32; 4 * 2048];
    emb.lookup_one_hc_f32(2, 4, &mut hc).expect("hc lookup");
    // Nibble j of 0x76543210 = j -> j * 0.25 - 1.0.
    assert_eq!((hc[0], hc[4], hc[7]), (-1.0, 0.0, 0.75));
    assert_eq!(hc[2048], -1.0);
    assert_eq!(hc[3 * 2048 + 7], 0.75);
    cleanup(&dir);
}

#[test]
fn checkpoint_bundle_rejects_mismatched_embed_vocab() {
    let dir = qwen4_embed_checkpoint("cuda_bundle_vocab", 4, 8);
    let b = CheckpointBundle::open(&dir).unwrap();
    let err = b.open_embed_table().unwrap_err();
    assert!(err.to_string().contains("vocab_size"), "{err}");
    cleanup(&dir);
}

#[test]
fn checkpoint_bundle_gates_run_before_shard_open() {
    let dir = qwen4_checkpoint("cuda_bundle_gate");
    let gate: fn(&ModelConfig) -> erallm_runtime::Result<()> =
        |_| Err(RuntimeError::Config("gated-by-model-config".into()));
    let err = CheckpointBundle::open_with_config_gate(&dir, gate).unwrap_err();
    assert!(err.to_string().contains("gated-by-model-config"));
    let meta_gate = |m: &CheckpointMeta| -> erallm_runtime::Result<()> {
        assert_eq!(m.default_quant.group_size, 64);
        Err(RuntimeError::Config("gated-by-meta".into()))
    };
    let err = CheckpointBundle::open_with_meta_gate(&dir, meta_gate).unwrap_err();
    assert!(err.to_string().contains("gated-by-meta"));

    std::fs::write(dir.join("config.json"), "{}").unwrap();
    let err = CheckpointBundle::open(&dir).unwrap_err();
    assert!(err.to_string().contains("config.json"), "{err}");
    cleanup(&dir);
}

fn i64_le_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_ple_meta_checkpoint(
    tag: &str,
    ngram: Option<(usize, usize)>,
    ple_layer_ids: &[usize],
    explicit_meta: Option<(&[i64; 16], &[i64; 16])>,
) -> std::path::PathBuf {
    let dir = qwen4_embed_checkpoint(tag, 4, 4);
    let mut m = read_manifest(&dir);
    m["architecture"]["topology"]["ple_layer_ids"] = json!(ple_layer_ids);
    if let Some((ng, hpn)) = ngram {
        m["architecture"]["topology"]["ngram_size"] = json!(ng);
        m["architecture"]["topology"]["heads_per_ngram"] = json!(hpn);
    }
    if let Some((sizes, offs)) = explicit_meta {
        let pfx = "language_model.model.layers.0.ple.ple_embedding";
        let (km, kv, ko) = (
            format!("{pfx}.layer_multipliers"),
            format!("{pfx}.ngram_heads_vocab_sizes"),
            format!("{pfx}.ngram_heads_offsets"),
        );
        let (bm, bv, bo) = (
            i64_le_bytes(&[31, 131, 1313]),
            i64_le_bytes(sizes),
            i64_le_bytes(offs),
        );
        write_safetensors(
            &dir.join(EMBED_SHARD),
            &[
                (&km, "I64", &[3], &bm),
                (&kv, "I64", &[16], &bv),
                (&ko, "I64", &[16], &bo),
            ],
        );
        m["tensors"] = json!({
            km: {"codec": "raw", "dtype": "I64", "shape": [3], "shard": EMBED_SHARD},
            kv: {"codec": "raw", "dtype": "I64", "shape": [16], "shard": EMBED_SHARD},
            ko: {"codec": "raw", "dtype": "I64", "shape": [16], "shard": EMBED_SHARD},
        });
    }
    write_manifest(&dir, &m);
    dir
}

#[test]
fn cuda_ple_hash_geometry_gates_3x8_and_allows_non_ple() {
    let q4 = ModelConfig::qwen4_35b();
    let meta = |cfg: ModelConfig, ngram_size: usize| CheckpointMeta {
        config: cfg,
        ngram_size,
        default_quant: QuantHint::default(),
        quant_overrides: std::collections::HashMap::new(),
    };
    assert!(validate_cuda_bundle_meta_limits(&meta(q4.clone(), 3), 128, 0).is_ok());

    // 2x16 yields ple_heads = 16 but uses ngram_size = 2 (not 3x8) -> rejected when PLE enabled.
    let mut cfg_2x16 = q4.clone();
    cfg_2x16.ple_heads = 16;
    let err = validate_cuda_bundle_meta_limits(&meta(cfg_2x16.clone(), 2), 128, 0).unwrap_err();
    assert!(err.to_string().contains("ngram_size=3"), "{err}");

    // 3x16 yields ple_heads = 32 -> rejected when PLE enabled.
    let mut cfg_3x16 = q4;
    cfg_3x16.ple_heads = 32;
    assert!(validate_cuda_model_limits(&cfg_3x16, 128, 0).is_err());

    // Non-PLE checkpoints are unaffected by the 3x8 PLE hash convention gate.
    cfg_2x16.ple_layer_ids.clear();
    assert!(validate_cuda_bundle_meta_limits(&meta(cfg_2x16, 2), 128, 0).is_ok());
    cfg_3x16.ple_layer_ids.clear();
    assert!(validate_cuda_model_limits(&cfg_3x16, 128, 0).is_ok());

    // End-to-end manifest parsing with 2x16 vs 3x8 vs non-PLE.
    let sizes = [1i64; 16];
    let offs: [i64; 16] = std::array::from_fn(|i| i as i64);
    let d_bad =
        write_ple_meta_checkpoint("cuda_ple_2x16", Some((2, 16)), &[1], Some((&sizes, &offs)));
    let b_bad = CheckpointBundle::open(&d_bad).unwrap();
    assert!(b_bad.open_ple_hasher_and_scale().is_err());
    cleanup(&d_bad);

    let d_ok = write_ple_meta_checkpoint("cuda_ple_3x8", Some((3, 8)), &[1], Some((&sizes, &offs)));
    let b_ok = CheckpointBundle::open(&d_ok).unwrap();
    assert!(b_ok.open_ple_hasher_and_scale().is_ok());
    cleanup(&d_ok);

    let d_nople = write_ple_meta_checkpoint("cuda_ple_off", Some((2, 16)), &[], None);
    let b_nople = CheckpointBundle::open(&d_nople).unwrap();
    assert!(b_nople.open_ple_hasher_and_scale().is_ok());
    cleanup(&d_nople);
}

#[test]
fn cuda_bundle_validates_ple_reachable_intervals_explicit_and_default() {
    // Fixture Q4PLES1 table has total_rows = 16; default Qwen4 constants (~160M rows) must fail.
    let d_def = write_ple_meta_checkpoint("cuda_ple_def_small", None, &[1], None);
    let b_def = CheckpointBundle::open(&d_def).unwrap();
    assert_eq!(b_def.ple_header().unwrap().total_rows, 16);
    assert!(b_def.open_ple_hasher_and_scale().is_err());
    cleanup(&d_def);

    // Enabled PLE layer without an attached Q4PLES1 table must fail closed.
    let d_missing = write_ple_meta_checkpoint("cuda_ple_missing_tbl", None, &[1], None);
    let mut m_missing = read_manifest(&d_missing);
    m_missing["aux_containers"] = json!({});
    write_manifest(&d_missing, &m_missing);
    let err_missing = CheckpointBundle::open(&d_missing).unwrap_err();
    assert!(
        err_missing.to_string().contains("aux_containers.ple"),
        "{err_missing}"
    );
    cleanup(&d_missing);

    let exact_offs: [i64; 16] = std::array::from_fn(|i| i as i64);
    let cases: &[(&str, [i64; 16], [i64; 16], bool)] = &[
        ("exact_end", [1; 16], exact_offs, true),
        ("full_span", [16; 16], [0; 16], true),
        ("over_by_one", [17; 16], [0; 16], false),
        ("off_eq_total", [1; 16], [16; 16], false),
        ("neg_off", [1; 16], [-1; 16], false),
        ("overflow_off", [2; 16], [i64::MAX; 16], false),
    ];
    for (name, sizes, offs, expect_ok) in cases {
        let dir =
            write_ple_meta_checkpoint(&format!("cuda_ple_{name}"), None, &[1], Some((sizes, offs)));
        let b = CheckpointBundle::open(&dir).unwrap();
        let res = b.open_ple_hasher_and_scale();
        assert_eq!(res.is_ok(), *expect_ok, "case {name}: {res:?}");
        cleanup(&dir);
    }
}
