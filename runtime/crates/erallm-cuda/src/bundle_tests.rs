//! Native v1 [`CheckpointBundle`] tests (0-GPU): EOS resolution, RoPE tables, affine embed
//! lookup, geometry mismatch, and gate ordering.

use erallm_runtime::fixtures::{cleanup, qwen4_checkpoint, qwen4_embed_checkpoint};
use erallm_runtime::{CheckpointMeta, ModelConfig, RopeConfig, RopeTable, RuntimeError};

use crate::CheckpointBundle;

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
