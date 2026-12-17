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
use crate::backend::step_support::load_metal_bundle_locked;
use crate::st::{emb_bits, set_emb_bits, EmbBitsTestGuard, Store, EMB_BITS};

type TensorMap = HashMap<String, (String, Vec<usize>, usize)>;

struct OwnedEmbedDecl {
    codec: String,
    bits: Option<usize>,
    group_size: Option<usize>,
    shape: Vec<usize>,
}

struct FakeStore {
    tensors: TensorMap,
    decl: Option<OwnedEmbedDecl>,
}

impl FakeStore {
    fn new() -> Self {
        Self {
            tensors: HashMap::new(),
            decl: None,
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
        self.decl = Some(OwnedEmbedDecl {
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

    fn embed_decl(&self) -> Option<EmbedCodecDecl<'_>> {
        let d = self.decl.as_ref()?;
        Some(EmbedCodecDecl {
            codec: &d.codec,
            bits: d.bits,
            group_size: d.group_size,
            shape: &d.shape,
        })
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

    // Witness 1: 4-bit g128 (256 U32 words, 16 BF16 scales/biases) aliases 8-bit g64 by ratio alone.
    // Must reject both WITH and WITHOUT manifest declaration.
    let mut alias_4b_g128 = FakeStore::new().with_embed_affine(v, d, 4, 128);
    let err1 = check(&alias_4b_g128, &[], None).unwrap_err();
    assert!(err1.to_string().contains("[16, 32]"), "{err1}");
    alias_4b_g128.decl = None;
    let err1_nodecl = check(&alias_4b_g128, &[], None).unwrap_err();
    assert!(
        err1_nodecl.to_string().contains("[16, 32]"),
        "{err1_nodecl}"
    );

    // Witness 2: 8-bit g32 (512 U32 words, 64 BF16 scales/biases) aliases 4-bit g64 by ratio alone.
    let mut alias_8b_g32 = FakeStore::new().with_embed_affine(v, d, 8, 32);
    let err2 = check(&alias_8b_g32, &[], None).unwrap_err();
    assert!(err2.to_string().contains("[16, 32]"), "{err2}");
    alias_8b_g32.decl = None;
    assert!(check(&alias_8b_g32, &[], None).is_err());

    // Short vocab rows, wrong rank, and non-multiple-of-64 hidden_size rejected.
    let short_rows = FakeStore::new().with_embed_affine(v - 1, d, 4, 64);
    assert!(check(&short_rows, &[], None).is_err());
    let mut bad_rank = FakeStore::new().with_embed_affine(v, d, 4, 64);
    bad_rank.tensors.get_mut(EMBED_WEIGHT_KEY).unwrap().1 = vec![1, v, d / 8];
    assert!(check(&bad_rank, &[], None).is_err());
    assert!(validate_effective_embed_tokens(
        &base4,
        &[],
        v,
        96,
        "bad_d",
        None,
        FakeStore::desc,
        FakeStore::embed_decl,
    )
    .is_err());

    // Wrong dtypes rejected (U8 weight, F16 scales, F32 biases).
    for (key, dtype) in [
        (EMBED_WEIGHT_KEY, "U8"),
        (EMBED_SCALES_KEY, "F16"),
        (EMBED_BIASES_KEY, "F32"),
    ] {
        let mut bad = FakeStore::new().with_embed_affine(v, d, 4, 64);
        bad.tensors.get_mut(key).unwrap().0 = dtype.into();
        assert!(check(&bad, &[], None).is_err(), "{key}={dtype}");
    }

    // Missing biases rejected.
    let mut no_biases = FakeStore::new().with_embed_affine(v, d, 4, 64);
    no_biases.tensors.remove(EMBED_BIASES_KEY);
    let err_nb = check(&no_biases, &[], None).unwrap_err();
    assert!(err_nb.to_string().contains(EMBED_BIASES_KEY), "{err_nb}");

    // BF16-only embedding rejected explicitly.
    let mut bf16_only = FakeStore::new();
    bf16_only.insert(EMBED_WEIGHT_KEY, "BF16", vec![v, d], v * d * 2);
    let err_bf16 = check(&bf16_only, &[], None).unwrap_err();
    assert!(err_bf16.to_string().contains("BF16"), "{err_bf16}");

    // Truncated weight payload bytes rejected.
    let mut short_bytes = FakeStore::new().with_embed_affine(v, d, 4, 64);
    short_bytes.tensors.get_mut(EMBED_WEIGHT_KEY).unwrap().2 -= 4;
    assert!(check(&short_bytes, &[], None).is_err());

    // Mixed base/overlay origins rejected (weight in overlay, scales/biases in base; and missing bias in overlay).
    let mut ov_weight_only = FakeStore::new();
    ov_weight_only.insert(EMBED_WEIGHT_KEY, "U32", vec![v, d / 4], v * d);
    let err_mix1 = check(&base4, &[&ov_weight_only], None).unwrap_err();
    assert!(err_mix1.to_string().contains("mixed-origin"), "{err_mix1}");

    let mut ov_no_bias = FakeStore::new().with_embed_affine(v, d, 8, 64);
    ov_no_bias.tensors.remove(EMBED_BIASES_KEY);
    let err_mix2 = check(&base4, &[&ov_no_bias], None).unwrap_err();
    assert!(err_mix2.to_string().contains("mixed-origin"), "{err_mix2}");

    // Manifest declaration conflicts rejected (declared bits != weight shape).
    let mut bad_decl_bits = FakeStore::new().with_embed_affine(v, d, 4, 64);
    bad_decl_bits.decl = Some(OwnedEmbedDecl {
        codec: "affine".into(),
        bits: Some(8),
        group_size: Some(64),
        shape: vec![v, d],
    });
    assert!(check(&bad_decl_bits, &[], None).is_err());

    // Q38_EMB_Q8 parsing & conflict checks (base and complete 8-bit overlay over 4-bit base).
    assert_eq!(parse_emb_q8_env(Err(VarError::NotPresent)).unwrap(), None);
    assert_eq!(parse_emb_q8_env(Ok("0".into())).unwrap(), Some(4));
    assert_eq!(parse_emb_q8_env(Ok("1".into())).unwrap(), Some(8));
    assert!(matches!(
        parse_emb_q8_env(Ok("2".into())),
        Err(RuntimeError::Config(_))
    ));
    assert!(matches!(
        check(&base4, &[], Some(8)),
        Err(RuntimeError::Config(_))
    ));
    assert_eq!(check(&base4, &[&base8], Some(8)).unwrap(), 8);
    assert!(matches!(
        check(&base4, &[&base8], Some(4)),
        Err(RuntimeError::Config(_))
    ));
}

#[test]
fn p0_1_on_disk_alias_and_bf16_checkpoints_rejected_before_emb_bits_mutation() {
    let _emb_guard = EmbBitsTestGuard::set(8);
    let v = 16usize;

    // 1. 4-bit g128 checkpoint (aliases 8-bit g64): rejected by both load_metal_bundle_locked
    //    and standalone Store::try_open without mutating EMB_BITS.
    let dir_4b_g128 = build_embed_head_checkpoint("metal_alias_4b_g128", v, v, 4, 128, true, true);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_4b_g128))
        .err()
        .expect("4-bit g128 must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("[16, 32]"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    let st_err = Store::try_open(&dir_4b_g128)
        .err()
        .expect("standalone try_open must reject 4-bit g128");
    assert!(st_err.contains("group_size=Some(128)"), "{st_err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    cleanup(&dir_4b_g128);

    // 2. 8-bit g32 checkpoint (aliases 4-bit g64): rejected before any EMB_BITS mutation.
    let dir_8b_g32 = build_embed_head_checkpoint("metal_alias_8b_g32", v, v, 8, 32, true, true);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_8b_g32))
        .err()
        .expect("8-bit g32 must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("[16, 32]"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    let st_err = Store::try_open(&dir_8b_g32)
        .err()
        .expect("standalone try_open must reject 8-bit g32");
    assert!(st_err.contains("group_size=Some(32)"), "{st_err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
    cleanup(&dir_8b_g32);

    // 3. BF16-only embedding checkpoint: rejected explicitly before any global mutation.
    let dir_bf16 = build_bf16_embed_checkpoint("metal_embed_bf16_only", v);
    let err = load_metal_bundle_locked(&BackendLoadSpec::new(&dir_bf16))
        .err()
        .expect("BF16-only embed_tokens must fail preflight");
    assert_eq!(err.code(), "format_error", "{err}");
    assert!(err.to_string().contains("BF16"), "{err}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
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
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);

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

    // 1. Opening 8-bit overlay via open_overlay_stores_from_lookup MUST NOT mutate EMB_BITS.
    let ov8_str = ov8_dir.to_string_lossy().into_owned();
    let ov4_str = ov4_dir.to_string_lossy().into_owned();
    let (_, overlays) = open_overlay_stores_from_lookup(|k| {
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
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    assert_eq!(emb_bits(), 4);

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
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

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
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    let err_standalone = Store::try_open(&stray_dir)
        .err()
        .expect("stray tensor fails standalone reconciliation");
    assert!(err_standalone.contains("not declared"), "{err_standalone}");
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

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
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

    // 5. Active lease, profile conflict, and clean retry on ProcessMetalLockState.
    let p4 = sample_metal_profile(v, 4);
    let p8 = sample_metal_profile(v, 8);
    let mut lock_state = ProcessMetalLockState {
        profile: ProcessProfileState::Ready(p4.clone()),
        active_devices: 1,
    };
    assert!(lock_state.ensure_no_active_device().is_err());
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    lock_state.release_device_lease();
    assert!(lock_state.ensure_no_active_device().is_ok());
    assert!(lock_state.profile.verify_compat(&p8).is_err());
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    assert!(lock_state.profile.verify_compat(&p4).is_ok());

    drop((base_store, overlays, mix_store));
    cleanup(&base_dir);
    cleanup(&ov8_dir);
    cleanup(&ov4_dir);
    cleanup(&stray_dir);
    cleanup(&mix_root);
}

const SUBPROC_ENV_BASE: &str = "ERALLM_TEST_P11_BASE";
const SUBPROC_MARKER: &str = "ERALLM_P11_WORKER_ISOLATION_OK";

#[test]
fn p1_1_worker_loader_reopening_dense_overlays_never_mutates_emb_bits_subprocess() {
    let v = 16usize;
    let base_dir = build_embed_head_checkpoint("metal_subproc_base4", v, v, 4, 64, true, true);
    let ov8_dir = build_embed_head_checkpoint("metal_subproc_ov8", v, v, 8, 64, false, true);
    let ov4_dir = build_embed_head_checkpoint("metal_subproc_ov4", v, v, 4, 64, false, true);

    let exe = std::env::current_exe().expect("current test binary path");
    let out = std::process::Command::new(&exe)
        .args([
            "--ignored",
            "--exact",
            "backend::store_preflight::tests::p1_1_worker_loader_child_proc",
            "--nocapture",
        ])
        .env(SUBPROC_ENV_BASE, &base_dir)
        .env("Q38_DENSE4", &ov8_dir)
        .env("Q38_DENSE3", &ov4_dir)
        .env_remove("Q38_MOE_MIX")
        .env_remove("Q38_EMB_Q8")
        .output()
        .expect("spawn p1_1 worker isolation child");
    cleanup(&base_dir);
    cleanup(&ov8_dir);
    cleanup(&ov4_dir);

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed ({:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    assert!(
        stdout.contains(SUBPROC_MARKER),
        "child did not execute test body:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
#[ignore = "invoked by p1_1_worker_loader_reopening_dense_overlays_never_mutates_emb_bits_subprocess"]
fn p1_1_worker_loader_child_proc() {
    let base_dir = PathBuf::from(std::env::var(SUBPROC_ENV_BASE).expect("base dir env"));
    let ckpt = Arc::new(CheckpointConfig::open(&base_dir).unwrap());
    let base_store = Store::try_open_checkpoint(Arc::clone(&ckpt)).unwrap();

    // Pin sentinel EMB_BITS=4 before preflight AND worker Loader::new.
    set_emb_bits(4);

    // 1. Preflight resolves Q38_DENSE4 (8-bit) over Q38_DENSE3 (4-bit) & base (4-bit) without mutating EMB_BITS,
    //    and enforces Q38_EMB_Q8 against the effective 8-bit overlay (accepts 8, rejects 4).
    let preflight = validate_store_tensors(&base_store, &base_dir, ckpt.config(), None).unwrap();
    assert_eq!(preflight.effective_emb_bits, 8);
    assert_eq!(
        validate_store_tensors(&base_store, &base_dir, ckpt.config(), Some(8))
            .unwrap()
            .effective_emb_bits,
        8
    );
    assert!(matches!(
        validate_store_tensors(&base_store, &base_dir, ckpt.config(), Some(4)),
        Err(RuntimeError::Config(_))
    ));
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);

    // 2. Worker Loader::new reopens Q38_DENSE4 (8-bit) + Q38_DENSE3 (4-bit) via Store::open_staged
    //    WITHOUT mutating EMB_BITS, and resolves embed_tokens.weight to the 8-bit overlay bytes.
    let ld = crate::eng::Loader::new(&base_store);
    assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    let expected_8bit_bytes = ckpt.config().vocab * ckpt.config().hidden_size;
    assert_eq!(ld.bytes_of(EMBED_WEIGHT_KEY), expected_8bit_bytes);

    // 3. Full load_metal_bundle_locked fails later in preflight (no PLE table tensors) without mutating EMB_BITS;
    //    a retry after rejection sees clean state and produces the same deterministic error.
    for _ in 0..2 {
        let err = load_metal_bundle_locked(&BackendLoadSpec::new(&base_dir))
            .err()
            .expect("embed-only checkpoint fails later in preflight");
        assert_eq!(err.code(), "format_error", "{err}");
        assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
    }

    println!("{SUBPROC_MARKER}");
}
