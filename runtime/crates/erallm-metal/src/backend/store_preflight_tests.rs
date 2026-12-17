//! 0-GPU CPU tests for R2 P0.1 (effective `embed_tokens` group-64 triplet preflight) and
//! P1.1 (nonpublishing staged overlays, worker loader isolation, active-lease & retry safety).

use std::collections::HashMap;
use std::env::VarError;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use erallm_runtime::fixtures::{
    cleanup, qwen4_checkpoint, read_manifest, write_manifest, write_safetensors, EMBED_SHARD,
};
use erallm_runtime::{BackendLoadSpec, CheckpointConfig, RuntimeError};
use serde_json::json;

use super::*;
use crate::backend::open_guards::{
    KernelModelProfile, ProcessGlobalMetalProfile, ProcessMetalLockState, ProcessProfileState,
    RopeProfile, TensorShapeDesc,
};
use crate::backend::open_ple_guards::ParsedMoeMix;
use crate::backend::step_support::{load_metal_bundle_locked, locked_process_profile_snapshot};
use crate::st::{emb_bits, set_emb_bits, EmbBitsTestGuard, Store, EMB_BITS};

type TensorMap = HashMap<String, (String, Vec<usize>, usize)>;

struct OwnedEmbedDecl {
    codec: String,
    bits: Option<usize>,
    group_size: Option<usize>,
    shape: Vec<usize>,
}

enum FakeManifestDecl {
    NoManifest,
    Missing,
    Declared(OwnedEmbedDecl),
}

struct FakeStore {
    tensors: TensorMap,
    decl: FakeManifestDecl,
}

impl FakeStore {
    fn new() -> Self {
        Self {
            tensors: HashMap::new(),
            decl: FakeManifestDecl::NoManifest,
        }
    }

    fn insert(&mut self, name: &str, dtype: &str, shape: Vec<usize>, byte_len: usize) {
        self.tensors
            .insert(name.to_string(), (dtype.to_string(), shape, byte_len));
    }

    fn with_embed_affine(mut self, vocab: usize, d: usize, bits: usize, gs: usize) -> Self {
        let w_cols = d * bits / 32;
        let groups = d / gs;
        self.insert(
            EMBED_WEIGHT_KEY,
            "U32",
            vec![vocab, w_cols],
            vocab * w_cols * 4,
        );
        self.insert(
            EMBED_SCALES_KEY,
            "BF16",
            vec![vocab, groups],
            vocab * groups * 2,
        );
        self.insert(
            EMBED_BIASES_KEY,
            "BF16",
            vec![vocab, groups],
            vocab * groups * 2,
        );
        self.decl = FakeManifestDecl::Declared(OwnedEmbedDecl {
            codec: "affine".into(),
            bits: Some(bits),
            group_size: Some(gs),
            shape: vec![vocab, d],
        });
        self
    }

    fn desc(&self, name: &str) -> Option<TensorShapeDesc<'_>> {
        let (dt, sh, len) = self.tensors.get(name)?;
        Some(TensorShapeDesc {
            dtype: dt,
            shape: sh,
            byte_len: *len,
        })
    }

    fn embed_decl(&self) -> EmbedManifestDecl<'_> {
        match &self.decl {
            FakeManifestDecl::NoManifest => EmbedManifestDecl::NoManifest,
            FakeManifestDecl::Missing => EmbedManifestDecl::Missing,
            FakeManifestDecl::Declared(d) => EmbedManifestDecl::Declared(EmbedCodecDecl {
                codec: &d.codec,
                bits: d.bits,
                group_size: d.group_size,
                shape: &d.shape,
            }),
        }
    }
}

/// Build a native v1 Qwen4 checkpoint containing `embed_tokens` (affine `bits` / `group_size`)
/// and optionally an affine-8 g64 `lm_head`, sized to `vocab x hidden_size`.
fn build_embed_head_checkpoint(
    name: &str,
    rows: usize,
    vocab: usize,
    bits: usize,
    group_size: usize,
    include_lm_head: bool,
    include_biases: bool,
) -> PathBuf {
    const D: usize = 2048;
    let dir = qwen4_checkpoint(name);
    let _ = std::fs::remove_file(dir.join("weights_00001.bin"));
    let w_cols = D * bits / 32;
    let groups = D / group_size;
    let emb_w = vec![0u8; rows * w_cols * 4];
    let emb_sb = vec![0u8; rows * groups * 2];
    let lm_w = vec![0u8; vocab * (D / 4) * 4];
    let lm_sb = vec![0u8; vocab * (D / 64) * 2];

    let mut entries: Vec<(&str, &str, Vec<usize>, &[u8])> = vec![
        (EMBED_WEIGHT_KEY, "U32", vec![rows, w_cols], &emb_w),
        (EMBED_SCALES_KEY, "BF16", vec![rows, groups], &emb_sb),
    ];
    if include_biases {
        entries.push((EMBED_BIASES_KEY, "BF16", vec![rows, groups], &emb_sb));
    }
    if include_lm_head {
        entries.push((
            "language_model.lm_head.weight",
            "U32",
            vec![vocab, D / 4],
            &lm_w,
        ));
        entries.push((
            "language_model.lm_head.scales",
            "BF16",
            vec![vocab, D / 64],
            &lm_sb,
        ));
        entries.push((
            "language_model.lm_head.biases",
            "BF16",
            vec![vocab, D / 64],
            &lm_sb,
        ));
    }
    let slice_entries: Vec<(&str, &str, &[usize], &[u8])> = entries
        .iter()
        .map(|(k, dt, sh, b)| (*k, *dt, sh.as_slice(), *b))
        .collect();
    write_safetensors(&dir.join(EMBED_SHARD), &slice_entries);

    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["topology"]["vocab_size"] = json!(vocab);
    manifest["architecture"]["topology"]["ple_eos_token_id"] = json!(vocab - 1);
    let mut tensors = serde_json::Map::new();
    tensors.insert(
        EMBED_TOKENS_BASE.into(),
        json!({
            "codec": "affine",
            "bits": bits,
            "group_size": group_size,
            "shape": [rows, D],
            "shard": EMBED_SHARD
        }),
    );
    if include_lm_head {
        tensors.insert(
            "language_model.lm_head".into(),
            json!({
                "codec": "affine",
                "bits": 8,
                "group_size": 64,
                "shape": [vocab, D],
                "shard": EMBED_SHARD
            }),
        );
    }
    manifest["tensors"] = serde_json::Value::Object(tensors);
    write_manifest(&dir, &manifest);
    dir
}

/// Build a native v1 Qwen4 checkpoint whose `embed_tokens` is a raw BF16 matrix (unsupported on Metal).
fn build_bf16_embed_checkpoint(name: &str, vocab: usize) -> PathBuf {
    const D: usize = 2048;
    let dir = qwen4_checkpoint(name);
    let _ = std::fs::remove_file(dir.join("weights_00001.bin"));
    let emb_bf16 = vec![0u8; vocab * D * 2];
    write_safetensors(
        &dir.join(EMBED_SHARD),
        &[(EMBED_WEIGHT_KEY, "BF16", &[vocab, D], &emb_bf16)],
    );
    let mut manifest = read_manifest(&dir);
    manifest["architecture"]["topology"]["vocab_size"] = json!(vocab);
    manifest["architecture"]["topology"]["ple_eos_token_id"] = json!(vocab - 1);
    manifest["tensors"] = json!({
        EMBED_WEIGHT_KEY: {
            "codec": "raw",
            "dtype": "BF16",
            "shape": [vocab, D],
            "shard": EMBED_SHARD
        }
    });
    write_manifest(&dir, &manifest);
    dir
}

fn assert_err_all<T>(res: Result<T>, needles: &[&str]) {
    let msg = res.err().expect("expected Err").to_string();
    for needle in needles {
        assert!(msg.contains(needle), "missing `{needle}` in: {msg}");
    }
}

fn assert_config_err<T>(res: Result<T>, needles: &[&str]) {
    match res {
        Err(RuntimeError::Config(msg)) => {
            for needle in needles {
                assert!(msg.contains(needle), "missing `{needle}` in: {msg}");
            }
        }
        Err(other) => panic!("expected Config error, got {other}"),
        Ok(_) => panic!("expected Config error, got Ok"),
    }
}

#[test]
fn p0_1_rejects_both_alias_cases_and_malformed_embed_triplets() {
    let (v, d) = (16usize, 2048usize);
    let check = |base: &FakeStore, ovs: &[&FakeStore], q8: Option<usize>| {
        validate_effective_embed_tokens(
            base,
            ovs,
            v,
            d,
            "test",
            q8,
            FakeStore::desc,
            FakeStore::embed_decl,
        )
    };

    // Valid 4-bit g64 and 8-bit g64 controls pass cleanly.
    let base4 = FakeStore::new().with_embed_affine(v, d, 4, 64);
    let base8 = FakeStore::new().with_embed_affine(v, d, 8, 64);
    assert_eq!(check(&base4, &[], None).unwrap(), 4);
    assert_eq!(check(&base8, &[], None).unwrap(), 8);

    // Witness 1 (4-bit g128 aliases 8-bit g64) & Witness 2 (8-bit g32 aliases 4-bit g64),
    // both WITH and WITHOUT manifest declaration.
    for (bits, gs, bad_shape) in [(4, 128, "[16, 16]"), (8, 32, "[16, 64]")] {
        let mut alias = FakeStore::new().with_embed_affine(v, d, bits, gs);
        let expect_shape = format!("embed_tokens.scales shape {bad_shape}");
        let needles = [
            expect_shape.as_str(),
            "!= expected [16, 32]",
            "group_size=64",
        ];
        assert_err_all(check(&alias, &[], None), &needles);
        alias.decl = FakeManifestDecl::NoManifest;
        assert_err_all(check(&alias, &[], None), &needles);
    }

    // Short vocab rows, wrong rank, and non-multiple-of-64 hidden_size rejected for exact reasons.
    let short_rows = FakeStore::new().with_embed_affine(v - 1, d, 4, 64);
    assert_err_all(
        check(&short_rows, &[], None),
        &["embed_tokens.scales shape [15, 32]", "!= expected [16, 32]"],
    );
    let mut bad_rank = FakeStore::new().with_embed_affine(v, d, 4, 64);
    bad_rank.tensors.get_mut(EMBED_WEIGHT_KEY).unwrap().1 = vec![1, v, d / 8];
    assert_err_all(
        check(&bad_rank, &[], None),
        &[
            "embed_tokens.weight shape [1, 16, 256]",
            "!= expected [16, 256] (4-bit) or [16, 512] (8-bit)",
        ],
    );
    assert_err_all(
        validate_effective_embed_tokens(
            &base4,
            &[],
            v,
            96,
            "bad_d",
            None,
            FakeStore::desc,
            FakeStore::embed_decl,
        ),
        &[
            "invalid embed_tokens dimensions",
            "hidden_size=96",
            "divisible by 64",
        ],
    );

    // Wrong dtypes rejected (U8 weight, F16 scales, F32 biases).
    for (key, suffix, dtype) in [
        (EMBED_WEIGHT_KEY, "weight", "U8"),
        (EMBED_SCALES_KEY, "scales", "F16"),
        (EMBED_BIASES_KEY, "biases", "F32"),
    ] {
        let mut bad = FakeStore::new().with_embed_affine(v, d, 4, 64);
        bad.tensors.get_mut(key).unwrap().0 = dtype.into();
        let expect = format!("unsupported embed_tokens.{suffix} dtype '{dtype}'");
        assert_err_all(check(&bad, &[], None), &[&expect]);
    }

    // Missing biases, BF16-only layout, and truncated weight payload bytes rejected.
    let mut no_biases = FakeStore::new().with_embed_affine(v, d, 4, 64);
    no_biases.tensors.remove(EMBED_BIASES_KEY);
    assert_err_all(
        check(&no_biases, &[], None),
        &["missing required tensor", EMBED_BIASES_KEY],
    );
    let mut bf16_only = FakeStore::new();
    bf16_only.insert(EMBED_WEIGHT_KEY, "BF16", vec![v, d], v * d * 2);
    assert_err_all(
        check(&bf16_only, &[], None),
        &["unsupported embed_tokens layout", "BF16"],
    );
    let mut short_bytes = FakeStore::new().with_embed_affine(v, d, 4, 64);
    short_bytes.tensors.get_mut(EMBED_WEIGHT_KEY).unwrap().2 -= 4;
    assert_err_all(
        check(&short_bytes, &[], None),
        &["embed_tokens.weight byte len", "!= expected"],
    );
}

#[test]
fn p0_1_rejects_mixed_origin_manifest_conflicts_and_q8_overrides() {
    let (v, d) = (16usize, 2048usize);
    let check = |base: &FakeStore, ovs: &[&FakeStore], q8: Option<usize>| {
        validate_effective_embed_tokens(
            base,
            ovs,
            v,
            d,
            "test",
            q8,
            FakeStore::desc,
            FakeStore::embed_decl,
        )
    };
    let base4 = FakeStore::new().with_embed_affine(v, d, 4, 64);
    let base8 = FakeStore::new().with_embed_affine(v, d, 8, 64);

    // Mixed base/overlay origins rejected (weight in overlay, scales/biases in base; and missing bias in overlay).
    let mut ov_weight_only = FakeStore::new();
    ov_weight_only.insert(EMBED_WEIGHT_KEY, "U32", vec![v, d / 4], v * d);
    assert_err_all(
        check(&base4, &[&ov_weight_only], None),
        &[
            "mixed-origin",
            "weight=overlay[0], scales=base, biases=base",
        ],
    );
    let mut ov_no_bias = FakeStore::new().with_embed_affine(v, d, 8, 64);
    ov_no_bias.tensors.remove(EMBED_BIASES_KEY);
    assert_err_all(
        check(&base4, &[&ov_no_bias], None),
        &[
            "mixed-origin",
            "weight=overlay[0], scales=overlay[0], biases=base",
        ],
    );

    // Manifest declaration conflicts and missing affine base entry rejected.
    let mut bad_decl_bits = FakeStore::new().with_embed_affine(v, d, 4, 64);
    bad_decl_bits.decl = FakeManifestDecl::Declared(OwnedEmbedDecl {
        codec: "affine".into(),
        bits: Some(8),
        group_size: Some(64),
        shape: vec![v, d],
    });
    assert_err_all(
        check(&bad_decl_bits, &[], None),
        &["manifest declares embed_tokens bits=Some(8) != resolved 4-bit"],
    );
    let mut missing_decl = FakeStore::new().with_embed_affine(v, d, 8, 64);
    missing_decl.decl = FakeManifestDecl::Missing;
    assert_err_all(
        check(&missing_decl, &[], None),
        &["declares no affine", EMBED_TOKENS_BASE],
    );

    // Q38_EMB_Q8 parsing & conflict checks (base and complete 8-bit overlay over 4-bit base).
    assert_eq!(parse_emb_q8_env(Err(VarError::NotPresent)).unwrap(), None);
    assert_eq!(parse_emb_q8_env(Ok("0".into())).unwrap(), Some(4));
    assert_eq!(parse_emb_q8_env(Ok("1".into())).unwrap(), Some(8));
    assert_config_err(parse_emb_q8_env(Ok("2".into())), &["Q38_EMB_Q8=2"]);
    assert_config_err(
        check(&base4, &[], Some(8)),
        &["Q38_EMB_Q8 requests 8-bit", "holds 4-bit"],
    );
    assert_eq!(check(&base4, &[&base8], Some(8)).unwrap(), 8);
    assert_config_err(
        check(&base4, &[&base8], Some(4)),
        &["Q38_EMB_Q8 requests 4-bit", "holds 8-bit"],
    );
}

#[test]
fn p0_1_on_disk_alias_and_bf16_checkpoints_rejected_before_emb_bits_mutation() {
    // Distinct uninitialized sentinel `0`: neither 4-bit nor 8-bit publication can mask mutation.
    let _emb_guard = EmbBitsTestGuard::set(0);
    let v = 16usize;

    // 1. 4-bit g128 checkpoint (aliases 8-bit g64): rejected by both load_metal_bundle_locked
    //    and standalone Store::try_open without mutating EMB_BITS.
    let dir_4b_g128 = build_embed_head_checkpoint("metal_alias_4b_g128", v, v, 4, 128, true, true);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_4b_g128))
        .err()
        .expect("4-bit g128 must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("[16, 32]"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    let st_err = Store::try_open(&dir_4b_g128)
        .err()
        .expect("standalone try_open must reject 4-bit g128");
    assert!(st_err.contains("group_size=Some(128)"), "{st_err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    cleanup(&dir_4b_g128);

    // 2. 8-bit g32 checkpoint (aliases 4-bit g64): rejected before any EMB_BITS mutation.
    let dir_8b_g32 = build_embed_head_checkpoint("metal_alias_8b_g32", v, v, 8, 32, true, true);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_8b_g32))
        .err()
        .expect("8-bit g32 must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("[16, 32]"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    let st_err = Store::try_open(&dir_8b_g32)
        .err()
        .expect("standalone try_open must reject 8-bit g32");
    assert!(st_err.contains("group_size=Some(32)"), "{st_err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    cleanup(&dir_8b_g32);

    // 3. BF16-only embedding checkpoint: rejected explicitly before any global mutation.
    let dir_bf16 = build_bf16_embed_checkpoint("metal_embed_bf16_only", v);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_bf16))
        .err()
        .expect("BF16-only embed_tokens must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("BF16"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    cleanup(&dir_bf16);

    // 4. Valid 4-bit g64 & 8-bit g64 base controls pass validate_store_tensors_with_overlays
    //    without mutating EMB_BITS, and shader codegen strides match both widths.
    let dir_4b = build_embed_head_checkpoint("metal_ctrl_4b_g64", v, v, 4, 64, true, true);
    let dir_8b = build_embed_head_checkpoint("metal_ctrl_8b_g64", v, v, 8, 64, true, true);
    let ckpt4 = Arc::new(CheckpointConfig::open(&dir_4b).unwrap());
    let ckpt8 = Arc::new(CheckpointConfig::open(&dir_8b).unwrap());
    let st4 = Store::try_open_checkpoint(Arc::clone(&ckpt4)).unwrap();
    let st8 = Store::try_open_checkpoint(Arc::clone(&ckpt8)).unwrap();
    let (_, bits4) =
        validate_store_tensors_with_overlays(&st4, &[], &dir_4b, ckpt4.config(), None).unwrap();
    let (_, bits8) =
        validate_store_tensors_with_overlays(&st8, &[], &dir_8b, ckpt8.config(), None).unwrap();
    assert_eq!(bits4, 4);
    assert_eq!(bits8, 8);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);

    // Verify both shader strides (`PD / 8u` for 4-bit, `PD / 4u` for 8-bit, `PD / 64` for scales/biases).
    set_emb_bits(4);
    let msl4 = crate::ple::ple_msl_cfg(2048, 4, 128, v, 1e-6, 64);
    assert!(msl4.contains("(PD / 8u)") && msl4.contains("& 15u") && msl4.contains("(PD / 64)"));
    set_emb_bits(8);
    let msl8 = crate::ple::ple_msl_cfg(2048, 4, 128, v, 1e-6, 64);
    assert!(msl8.contains("(PD / 4u)") && msl8.contains("& 255u") && msl8.contains("(PD / 64)"));

    drop((st4, st8));
    cleanup(&dir_4b);
    cleanup(&dir_8b);
}

fn sample_metal_profile(vocab: usize, bits: usize) -> ProcessGlobalMetalProfile {
    ProcessGlobalMetalProfile {
        model: KernelModelProfile {
            model_type: "qwen4_moe".into(),
            nl: 40,
            d: 2048,
            hc: 4,
            hc_lr: 32,
            ne: 256,
            topk: 8,
            inter: 512,
            sh_inter: 512,
            gdn_kh: 16,
            gdn_vh: 32,
            gdn_kd: 128,
            gdn_vd_head: 128,
            gdn_conv_k: 4,
            qsa_qh: 16,
            qsa_kvh: 2,
            qsa_hd: 256,
            qsa_rot: 64,
            full_attn_interval: 4,
            idx_nh: 4,
            idx_kvh: 1,
            idx_hd: 64,
            idx_cr: 32,
            idx_budget: 2048,
            ple_dim: 2048,
            ple_heads: 16,
            ple_head_dim: 128,
            ple_conv_k: 3,
            ple_layer_ids: vec![1],
            vocab,
            rms_norm_eps_bits: 1e-6f32.to_bits(),
            norm_zero_centred: false,
            max_pos: 32768,
            rope: RopeProfile::Default {
                theta_bits: 10_000_000.0f64.to_bits(),
                rot_dim: 64,
            },
            probit: None,
        },
        emb_bits: bits,
        stq_on: false,
        q4ples1_present: true,
        ple_bf16_present: false,
        ple_weight_scale_bits: 1.0f32.to_bits(),
        moe_mix: None,
        expert_f3_flags: [false; 4],
    }
}

#[test]
fn p1_1_staged_overlays_and_failed_reconciliation_never_mutate_emb_bits() {
    let _emb_guard = EmbBitsTestGuard::set(4);
    let v = 16usize;

    let base_dir = build_embed_head_checkpoint("metal_p11_base4", v, v, 4, 64, true, true);
    let ov8_dir = build_embed_head_checkpoint("metal_p11_ov8", v, v, 8, 64, false, true);
    let ov4_dir = build_embed_head_checkpoint("metal_p11_ov4", v, v, 4, 64, false, true);

    // 1a. Single conflicting 8-bit overlay against sentinel 4 cannot be masked by a second overlay.
    let ov8_str = ov8_dir.to_string_lossy().into_owned();
    let ov4_str = ov4_dir.to_string_lossy().into_owned();
    let (_, single_ov, frt_none) =
        open_overlay_stores_from_lookup(|k| (k == "Q38_DENSE4").then(|| ov8_str.clone())).unwrap();
    assert_eq!(single_ov.len(), 1);
    assert_eq!(frt_none, None);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    assert_eq!(emb_bits(), 4);
    drop(single_ov);

    // 1b. Two-overlay open against distinct uninitialized sentinel 0 (neither 8 nor 4 can restore 0).
    set_emb_bits(0);
    let (_, overlays, frt_idx) = open_overlay_stores_from_lookup(|k| {
        if k == "Q38_DENSE4" {
            Some(ov8_str.clone())
        } else if k == "Q38_DENSE3" {
            Some(ov4_str.clone())
        } else {
            None
        }
    })
    .unwrap();
    assert_eq!(overlays.len(), 2);
    assert_eq!(frt_idx, Some(1));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);

    // 2. Effective resolution picks Q38_DENSE4 (8-bit) over Q38_DENSE3 (4-bit) and base (4-bit).
    let ckpt = Arc::new(CheckpointConfig::open(&base_dir).unwrap());
    let base_store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();
    let (_, eff_bits) = validate_store_tensors_with_overlays(
        &base_store,
        &overlays,
        &base_dir,
        ckpt.config(),
        None,
    )
    .unwrap();
    assert_eq!(eff_bits, 8);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);

    // 3. Failed manifest reconciliation (stray undeclared tensor in 8-bit overlay shard) MUST NOT
    //    mutate EMB_BITS via either try_open_staged or standalone try_open!
    let stray_dir = build_embed_head_checkpoint("metal_p11_stray8", v, v, 8, 64, false, true);
    let w_bytes = vec![0u8; v * 512 * 4];
    let sb_bytes = vec![0u8; v * 32 * 2];
    write_safetensors(
        &stray_dir.join(EMBED_SHARD),
        &[
            (EMBED_WEIGHT_KEY, "U32", &[v, 512], &w_bytes),
            (EMBED_SCALES_KEY, "BF16", &[v, 32], &sb_bytes),
            (EMBED_BIASES_KEY, "BF16", &[v, 32], &sb_bytes),
            ("stray.undeclared", "BF16", &[1], &[0, 0]),
        ],
    );
    let err_staged = Store::try_open_staged(&stray_dir)
        .err()
        .expect("stray tensor fails staged reconciliation");
    assert!(err_staged.contains("not declared"), "{err_staged}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    let err_standalone = Store::try_open(&stray_dir)
        .err()
        .expect("stray tensor fails standalone reconciliation");
    assert!(err_standalone.contains("not declared"), "{err_standalone}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);

    // 4. Filtered mix overlay containing 8-bit embed_tokens in signs.safetensors MUST NOT mutate EMB_BITS.
    let mix_root = erallm_runtime::fixtures::scratch_dir("metal_p11_mix_emb");
    let d3 = mix_root.join("p3");
    std::fs::create_dir_all(&d3).unwrap();
    write_safetensors(
        &d3.join("layer_00_e8p.safetensors"),
        &[("t", "U8", &[4], &[0u8; 4])],
    );
    write_safetensors(
        &d3.join("signs.safetensors"),
        &[
            (EMBED_WEIGHT_KEY, "U32", &[v, 512], &w_bytes),
            (EMBED_SCALES_KEY, "BF16", &[v, 32], &sb_bytes),
            (EMBED_BIASES_KEY, "BF16", &[v, 32], &sb_bytes),
        ],
    );
    let mix = ParsedMoeMix {
        layers: vec![(3, 3)],
        dirs: std::collections::BTreeMap::from([(3, d3)]),
    };
    let mix_store = open_mix_overlay_store(&mix).unwrap();
    assert_eq!(mix_store.emb_bits, Some(8));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);

    // 5. Active lease, profile conflict, and clean retry on ProcessMetalLockState.
    let p4 = sample_metal_profile(v, 4);
    let p8 = sample_metal_profile(v, 8);
    let mut lock_state = ProcessMetalLockState {
        profile: ProcessProfileState::Ready(p4.clone()),
        active_devices: 1,
    };
    assert_config_err(
        lock_state.ensure_no_active_device(),
        &["active MetalStepDevice"],
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    lock_state.release_device_lease();
    assert!(lock_state.ensure_no_active_device().is_ok());
    assert_config_err(
        lock_state.profile.verify_compat(&p8),
        &[
            "Metal process-global profile mismatch",
            "emb_bits: 4",
            "emb_bits: 8",
        ],
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 0);
    assert!(lock_state.profile.verify_compat(&p4).is_ok());

    drop((base_store, overlays, mix_store));
    cleanup(&base_dir);
    cleanup(&ov8_dir);
    cleanup(&ov4_dir);
    cleanup(&stray_dir);
    cleanup(&mix_root);
}

const SUBPROC_ENV_BASE: &str = "ERALLM_TEST_P11_BASE";
const SUBPROC_ENV_SENTINEL: &str = "ERALLM_TEST_P11_SENTINEL";
const SUBPROC_MARKER: &str = "ERALLM_P11_WORKER_ISOLATION_OK";

fn run_p11_worker_child(
    base_dir: &Path,
    dense4: Option<&Path>,
    dense3: Option<&Path>,
    sentinel: usize,
) {
    let exe = std::env::current_exe().expect("current test binary path");
    let mut cmd = std::process::Command::new(&exe);
    cmd.args([
        "--ignored",
        "--exact",
        "backend::store_preflight::tests::p1_1_worker_loader_child_proc",
        "--nocapture",
    ])
    .env(SUBPROC_ENV_BASE, base_dir)
    .env(SUBPROC_ENV_SENTINEL, sentinel.to_string())
    .env_remove("Q38_DENSE4")
    .env_remove("Q38_DENSE3")
    .env_remove("Q38_MOE_MIX")
    .env_remove("Q38_EMB_Q8");
    if let Some(d4) = dense4 {
        cmd.env("Q38_DENSE4", d4);
    }
    if let Some(d3) = dense3 {
        cmd.env("Q38_DENSE3", d3);
    }
    let out = cmd.output().expect("spawn p1_1 worker isolation child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed (sentinel={sentinel}, status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    assert!(
        stdout.contains(SUBPROC_MARKER),
        "child did not execute test body (sentinel={sentinel}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn p1_1_worker_loader_reopening_dense_overlays_never_mutates_emb_bits_subprocess() {
    let v = 16usize;
    let base_dir = build_embed_head_checkpoint("metal_subproc_base4", v, v, 4, 64, true, true);
    let ov8_dir = build_embed_head_checkpoint("metal_subproc_ov8", v, v, 8, 64, false, true);
    let ov4_dir = build_embed_head_checkpoint("metal_subproc_ov4", v, v, 4, 64, false, true);

    // Case 1: Single conflicting 8-bit overlay against sentinel 4 (no second overlay can mask publication).
    run_p11_worker_child(&base_dir, Some(&ov8_dir), None, 4);
    // Case 2: Both 8-bit Q38_DENSE4 and 4-bit Q38_DENSE3 against distinct uninitialized sentinel 0
    //         (neither 8 nor 4 can restore 0, while still exercising two-overlay precedence).
    run_p11_worker_child(&base_dir, Some(&ov8_dir), Some(&ov4_dir), 0);

    cleanup(&base_dir);
    cleanup(&ov8_dir);
    cleanup(&ov4_dir);
}

#[test]
#[ignore = "invoked by p1_1_worker_loader_reopening_dense_overlays_never_mutates_emb_bits_subprocess"]
fn p1_1_worker_loader_child_proc() {
    let base_dir = PathBuf::from(std::env::var(SUBPROC_ENV_BASE).expect("base dir env"));
    let sentinel: usize = std::env::var(SUBPROC_ENV_SENTINEL)
        .expect("sentinel env")
        .parse()
        .expect("parse sentinel");
    let ckpt = Arc::new(CheckpointConfig::open(&base_dir).unwrap());
    let base_store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();

    // Pin sentinel EMB_BITS before preflight, worker Loader::new, and full load retries.
    set_emb_bits(sentinel);

    // 1. Preflight resolves the effective 8-bit overlay without mutating EMB_BITS, and enforces
    //    Q38_EMB_Q8 against the effective 8-bit overlay (accepts 8, rejects 4).
    let preflight = validate_store_tensors(&base_store, &base_dir, ckpt.config(), None).unwrap();
    assert_eq!(preflight.effective_emb_bits, 8);
    assert_eq!(
        validate_store_tensors(&base_store, &base_dir, ckpt.config(), Some(8))
            .unwrap()
            .effective_emb_bits,
        8
    );
    assert_config_err(
        validate_store_tensors(&base_store, &base_dir, ckpt.config(), Some(4)),
        &["Q38_EMB_Q8 requests 4-bit", "holds 8-bit"],
    );
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), sentinel);

    // 2. Worker Loader::new reopens dense overlays via Store::open_staged WITHOUT mutating EMB_BITS,
    //    and resolves embed_tokens.weight to the 8-bit overlay bytes.
    let ld = crate::eng::Loader::new(&base_store);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), sentinel);
    let expected_8bit_bytes = ckpt.config().vocab * ckpt.config().hidden_size;
    assert_eq!(ld.bytes_of(EMBED_WEIGHT_KEY), expected_8bit_bytes);

    // 3. Full load_metal_bundle_locked passes embedding/head preflight and fails at PLE config
    //    validation without mutating EMB_BITS or LOCKED_PROCESS_PROFILE; a retry sees clean state
    //    and returns the exact same diagnostic.
    let state_before = locked_process_profile_snapshot();
    assert_eq!(state_before, ProcessMetalLockState::new());
    let mut errs = Vec::with_capacity(2);
    for _ in 0..2 {
        let err = load_metal_bundle_locked(&BackendLoadSpec::new(&base_dir))
            .err()
            .expect("embed-only checkpoint must fail PLE config preflight");
        assert_eq!(err.code(), "format_error", "{err}");
        let msg = err.to_string();
        assert!(
            msg.contains("PLE Q4PLES1: expected ngram_size=3 and heads_per_ngram=8"),
            "unexpected preflight error (expected PLE diagnostic): {msg}"
        );
        assert_eq!(EMB_BITS.load(Ordering::Relaxed), sentinel);
        assert_eq!(locked_process_profile_snapshot(), state_before);
        errs.push(msg);
    }
    assert_eq!(errs[0], errs[1]);

    println!("{SUBPROC_MARKER}");
}
