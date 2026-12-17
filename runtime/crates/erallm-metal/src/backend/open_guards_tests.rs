//! Unit tests for `open_guards` (0-GPU, zero hardware dependencies).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::open_ple_guards::{
    mix_keep_tensor, validate_ple_config_and_coverage, validate_ple_row_coverage,
    validate_s4d_as_env, verify_mix_signs_and_files,
};
use super::*;

fn sample_kernel_profile() -> KernelModelProfile {
    KernelModelProfile {
        model_type: "qwen4_moe".into(),
        nl: 40,
        d: 2048,
        hc: 4,
        hc_lr: 256,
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
        idx_hd: 128,
        idx_cr: 4,
        idx_budget: 2048,
        ple_dim: 2048,
        ple_heads: 16,
        ple_head_dim: 128,
        ple_conv_k: 4,
        ple_layer_ids: vec![2],
        vocab: 248_320,
        rms_norm_eps_bits: 1e-6f32.to_bits(),
        norm_zero_centred: false,
        max_pos: 1_048_576,
        rope: RopeProfile::Default {
            theta_bits: 1e7f64.to_bits(),
            rot_dim: 64,
        },
        probit: None,
    }
}

fn sample_process_profile() -> ProcessGlobalMetalProfile {
    ProcessGlobalMetalProfile {
        model: sample_kernel_profile(),
        emb_bits: 4,
        stq_on: true,
        q4ples1_present: true,
        ple_bf16_present: false,
        ple_weight_scale_bits: 1.0f32.to_bits(),
        moe_mix: None,
        expert_f3_flags: [false; 4],
    }
}

#[test]
fn b2_failed_first_open_tracks_mutated_incomplete_and_rejects_incompatible_retry() {
    let p1 = sample_process_profile();
    let mut p_non_trellis = p1.clone();
    p_non_trellis.q4ples1_present = false;
    let mut p_diff_eps = p1.clone();
    p_diff_eps.model.rms_norm_eps_bits = 1e-5f32.to_bits();
    let mut p_diff_emb = p1.clone();
    p_diff_emb.emb_bits = 8;

    let mut state = ProcessProfileState::Uninitialized;
    assert!(state.verify_compat(&p1).is_ok());
    state.mark_entering_load(&p1);
    assert_eq!(state, ProcessProfileState::MutatedIncomplete(p1.clone()));

    assert!(validate_stage_capacity(4160 * 64 - 1, 4160, 64).is_err());
    assert_eq!(state, ProcessProfileState::MutatedIncomplete(p1.clone()));

    assert!(state.verify_compat(&p_non_trellis).is_err());
    assert!(state.verify_compat(&p_diff_eps).is_err());
    assert!(state.verify_compat(&p_diff_emb).is_err());

    assert!(state.verify_compat(&p1).is_ok());
    assert!(validate_stage_capacity(4160 * 64, 4160, 64).is_ok());
    state.promote_ready(p1.clone());
    assert_eq!(state, ProcessProfileState::Ready(p1.clone()));
    assert!(state.verify_compat(&p_diff_eps).is_err());
    assert!(state.verify_compat(&p_diff_emb).is_err());
    assert!(state.verify_compat(&p1).is_ok());
    assert!(validate_stage_capacity(usize::MAX, usize::MAX, 64).is_err());
}

fn as_desc<'a>((dt, sh, bl): &'a (&'a str, Vec<usize>, usize)) -> TensorShapeDesc<'a> {
    TensorShapeDesc {
        dtype: dt,
        shape: sh,
        byte_len: *bl,
    }
}

type TestTensorMap = HashMap<&'static str, (&'static str, Vec<usize>, usize)>;

fn map_get<'a>(m: &'a TestTensorMap, k: &str) -> Option<TensorShapeDesc<'a>> {
    m.get(k).map(as_desc)
}

#[test]
fn m_b3a_affine_lm_head_rejects_f16_and_wrong_shapes() {
    let (v, d) = (1024usize, 256usize);
    let w_ok = ("U32", vec![v, d / 4], v * d);
    let s_ok = ("BF16", vec![v, d / 64], v * (d / 64) * 2);
    let b_ok = ("BF16", vec![v, d / 64], v * (d / 64) * 2);
    let s_f16 = ("F16", vec![v, d / 64], v * (d / 64) * 2);
    let b_f16 = ("F16", vec![v, d / 64], v * (d / 64) * 2);
    let w_bad = ("U32", vec![v / 2, d / 2], v * d);
    let w_tr = ("U32", vec![d / 4, v], v * d);

    assert!(
        validate_affine_lm_head_shapes(v, d, as_desc(&w_ok), as_desc(&s_ok), as_desc(&b_ok))
            .is_ok()
    );
    assert!(
        validate_affine_lm_head_shapes(v, d, as_desc(&w_ok), as_desc(&s_f16), as_desc(&b_ok))
            .is_err()
    );
    assert!(
        validate_affine_lm_head_shapes(v, d, as_desc(&w_ok), as_desc(&s_ok), as_desc(&b_f16))
            .is_err()
    );
    assert!(
        validate_affine_lm_head_shapes(v, d, as_desc(&w_bad), as_desc(&s_ok), as_desc(&b_ok))
            .is_err()
    );
    assert!(
        validate_affine_lm_head_shapes(v, d, as_desc(&w_tr), as_desc(&s_ok), as_desc(&b_ok))
            .is_err()
    );
    assert!(validate_vocab_and_head_capacity(
        248_320,
        248_320,
        2048,
        6,
        248_320 * 4,
        Some(248_320),
        0,
        0
    )
    .is_ok());
    assert!(validate_vocab_and_head_capacity(
        248_320,
        151_936,
        2048,
        6,
        248_320 * 4,
        Some(248_320),
        0,
        0
    )
    .is_err());
}

#[test]
fn r4_b1_overlay_only_trellis_still_validates_affine_f16_scales_and_bad_shapes() {
    let (v, d) = (1024usize, 256usize);
    let emb = ("BF16", vec![v, d], v * d * 2);
    let w_ok = ("U32", vec![v, d / 4], v * d);
    let s_ok = ("BF16", vec![v, d / 64], v * (d / 64) * 2);
    let b_ok = ("BF16", vec![v, d / 64], v * (d / 64) * 2);
    let s_f16 = ("F16", vec![v, d / 64], v * (d / 64) * 2);
    let w_bad = ("U32", vec![v / 2, d / 2], v * d);
    let fake_trellis = (
        "U16",
        vec![v / 16, d / 16, 96],
        (v / 16) * (d / 16) * 96 * 2,
    );

    let mut base = TestTensorMap::new();
    base.insert("language_model.model.embed_tokens.weight", emb);
    base.insert("language_model.lm_head.weight", w_ok.clone());
    base.insert("language_model.lm_head.scales", s_ok.clone());
    base.insert("language_model.lm_head.biases", b_ok.clone());
    assert!(validate_effective_lm_head(&base, &[], v, d, "base", map_get).is_ok());

    // Overlay supplies `lm_head.trellis` + F16 scales: `Loader::has_stq` checks base only, so
    // preflight MUST still run affine BF16 validation and reject F16 scales.
    let mut ov_trellis_f16 = TestTensorMap::new();
    ov_trellis_f16.insert("language_model.lm_head.trellis", fake_trellis.clone());
    ov_trellis_f16.insert("language_model.lm_head.scales", s_f16);
    assert!(
        validate_effective_lm_head(&base, &[&ov_trellis_f16], v, d, "ov_f16", map_get).is_err()
    );

    // Overlay supplies `lm_head.trellis` + equal-byte wrong-shape weight -> MUST reject.
    let mut ov_bad_shape = TestTensorMap::new();
    ov_bad_shape.insert("language_model.lm_head.trellis", fake_trellis.clone());
    ov_bad_shape.insert("language_model.lm_head.weight", w_bad);
    assert!(
        validate_effective_lm_head(&base, &[&ov_bad_shape], v, d, "ov_shape", map_get).is_err()
    );

    // Base genuinely owns `lm_head.trellis` -> STQ head path accepted.
    base.insert("language_model.lm_head.trellis", fake_trellis);
    assert!(validate_effective_lm_head(&base, &[], v, d, "stq_base", map_get).is_ok());
}

fn make_test_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit")
        .join(format!(
            "open_guards_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn write_safetensors(path: &std::path::Path, header_json: &str, payload_len: usize) {
    let hdr = header_json.as_bytes();
    let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(hdr);
    bytes.resize(bytes.len() + payload_len, 0u8);
    std::fs::write(path, &bytes).unwrap();
}

#[test]
fn r4_m5_r5_m2_overlay_selectors_and_empty_dense_paths() {
    let no_file = |_: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    let no_suffix = |_: &str, _: &str| false;

    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_DENSE4").then(|| "".into()),
        no_file,
        no_suffix
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_DENSE4").then(|| "   ".into()),
        no_file,
        no_suffix
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_DENSE3").then(|| "".into()),
        no_file,
        no_suffix
    )
    .is_err());
    let rtn_plan = resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_DENSE4").then(|| "rtn".into()),
        no_file,
        no_suffix,
    )
    .unwrap();
    assert!(rtn_plan.dense4_dir.is_none() && rtn_plan.dense3_dir.is_none());

    // R5 M2: Invalid Q38_E8P_CFG / malformed Q38_OV_LAYERS rejected; Q38_OV_LAYERS wins precedence.
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_E8P_CFG").then(|| "99G".into()),
        no_file,
        no_suffix
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_OV_LAYERS").then(|| "1-bad".into()),
        no_file,
        no_suffix
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_OV_LAYERS").then(|| "".into()),
        no_file,
        no_suffix
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| match k {
            "Q38_OV_LAYERS" => Some("1-36".into()),
            "Q38_E8P_CFG" => Some("bogus".into()),
            _ => None,
        },
        no_file,
        no_suffix
    )
    .is_ok());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_E8P_CFG").then(|| "57G".into()),
        no_file,
        no_suffix
    )
    .is_ok());
}

#[test]
fn r4_m3_moe_mix_manifest_and_s4d_as_preflight() {
    let no_file = |_: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    let no_suffix = |_: &str, _: &str| false;

    // Missing or malformed Q38_MOE_MIX returns Config error instead of panicking.
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_MOE_MIX").then(|| "missing.json".into()),
        no_file,
        no_suffix
    )
    .is_err());
    let bad_json = |_: &str| Ok(b"{not-json".to_vec());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_MOE_MIX").then(|| "bad.json".into()),
        bad_json,
        no_suffix
    )
    .is_err());

    // Valid manifest + Q38_MIX_DIRS succeeds; invalid Q38_S4D_AS with mix/plane-14 rejected.
    let ok_manifest = |_: &str| Ok(br#"{"layers":{"0":{"egu":14,"ed":3}}}"#.to_vec());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_MOE_MIX").then(|| "m.json".into()),
        ok_manifest,
        no_suffix
    )
    .is_err());
    let ok_env = |k: &str| match k {
        "Q38_MOE_MIX" => Some("m.json".into()),
        "Q38_MIX_DIRS" => Some("3=/d3,14=/d14".into()),
        "Q38_S4D_AS" => Some("const".into()),
        _ => None,
    };
    assert!(
        resolve_overlay_plan_from_lookup(ok_env, ok_manifest, no_suffix)
            .unwrap()
            .moe_mix
            .is_some()
    );
    let bad_s4d_env = |k: &str| match k {
        "Q38_MOE_MIX" => Some("m.json".into()),
        "Q38_MIX_DIRS" => Some("3=/d3,14=/d14".into()),
        "Q38_S4D_AS" => Some("invalid".into()),
        _ => None,
    };
    assert!(resolve_overlay_plan_from_lookup(bad_s4d_env, ok_manifest, no_suffix).is_err());
    assert!(validate_s4d_as_env(&|k| (k == "Q38_S4D_AS").then(|| "tg".into())).is_ok());
    assert!(validate_s4d_as_env(&|k| (k == "Q38_S4D_AS").then(|| "bad".into())).is_err());

    let conflict_env = |k: &str| match k {
        "Q38_MOE_MIX" => Some("m.json".into()),
        "Q38_MIX_DIRS" => Some("3=/d3,14=/d14".into()),
        "Q38_DENSE3" => Some("/dense3".into()),
        _ => None,
    };
    assert!(resolve_overlay_plan_from_lookup(conflict_env, ok_manifest, no_suffix).is_err());
}

#[test]
fn r6_b1_m1_m2_m3_mix_reopen_lock_moe3_real_conflict_and_overflow_probe() {
    // R6 B1: ProcessProfileState locks `moe_mix` (including `None`) and `expert_f3_flags`.
    let p_none = sample_process_profile();
    let mix_a = ParsedMoeMix {
        layers: vec![(4, 3)],
        dirs: BTreeMap::from([(3, PathBuf::from("/a3")), (4, PathBuf::from("/a4"))]),
    };
    let mix_b = ParsedMoeMix {
        layers: vec![(4, 3)],
        dirs: BTreeMap::from([(3, PathBuf::from("/b3")), (4, PathBuf::from("/b4"))]),
    };
    let mut p_mix_a = p_none.clone();
    p_mix_a.moe_mix = Some(mix_a);
    let mut p_mix_b = p_none.clone();
    p_mix_b.moe_mix = Some(mix_b);
    let mut p_s4d = p_none.clone();
    p_s4d.expert_f3_flags = [false, false, false, true];

    let mut st_a = ProcessProfileState::Ready(p_mix_a.clone());
    assert!(st_a.verify_compat(&p_mix_a).is_ok());
    assert!(st_a.verify_compat(&p_mix_b).is_err());
    assert!(st_a.verify_compat(&p_none).is_err());
    st_a = ProcessProfileState::Ready(p_none);
    assert!(st_a.verify_compat(&p_mix_a).is_err());
    assert!(st_a.verify_compat(&p_s4d).is_err());

    // R6 M1: `Q38_MOE3_REAL` containing `_s4d14.safetensors` activates S4D & validates `Q38_S4D_AS`.
    let no_file = |_: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    let real_has_s4d = |dir: &str, suf: &str| dir == "/real" && suf == "_s4d14.safetensors";
    let env_moe3_bad_as = |k: &str| match k {
        "Q38_DENSE3" => Some("/d3".into()),
        "Q38_MOE3_REAL" => Some("/real".into()),
        "Q38_S4D_AS" => Some("bogus".into()),
        _ => None,
    };
    assert!(resolve_overlay_plan_from_lookup(env_moe3_bad_as, no_file, real_has_s4d).is_err());
    let env_moe3_ok_as = |k: &str| match k {
        "Q38_DENSE3" => Some("/d3".into()),
        "Q38_MOE3_REAL" => Some("/real".into()),
        "Q38_S4D_AS" => Some("const".into()),
        _ => None,
    };
    let ok_plan = resolve_overlay_plan_from_lookup(env_moe3_ok_as, no_file, real_has_s4d).unwrap();
    assert_eq!(ok_plan.expert_f3_flags, [false, false, false, true]);

    // R6 M2: Conflicting expert formats (`Q38_E8P4=1` + `Q38_S4D=1`, or dir-detected) rejected.
    let env_conflict = |k: &str| match k {
        "Q38_DENSE3" => Some("/d3".into()),
        "Q38_E8P4" => Some("1".into()),
        "Q38_S4D" => Some("1".into()),
        "Q38_S4D_AS" => Some("tg".into()),
        _ => None,
    };
    assert!(resolve_overlay_plan_from_lookup(env_conflict, no_file, |_, _| false).is_err());
    let two_dir_conflict = |dir: &str, suf: &str| {
        (dir == "/d3" && suf == "_e8p4.safetensors")
            || (dir == "/real" && suf == "_s4d14.safetensors")
    };
    assert!(resolve_overlay_plan_from_lookup(env_moe3_ok_as, no_file, two_dir_conflict).is_err());
}

#[test]
fn r7_r8_b1_audit_export_isolation_mix_reconciliation_and_tmax_guard() {
    let p_a = sample_process_profile();
    let mix_a = ParsedMoeMix {
        layers: vec![(4, 3)],
        dirs: BTreeMap::from([(3, PathBuf::from("/a3")), (4, PathBuf::from("/a4"))]),
    };
    let mix_b = ParsedMoeMix {
        layers: vec![(4, 3)],
        dirs: BTreeMap::from([(3, PathBuf::from("/b3")), (4, PathBuf::from("/b4"))]),
    };

    // 1. Offline MSL export claims the process (`Uninitialized -> AuditExported`), blocking BOTH
    //    subsequent `MetalStepDevice::open` (regardless of mix/PE/tmax) AND a second export.
    let mut st = ProcessProfileState::Uninitialized;
    st.begin_audit_export().expect("first audit export");
    assert_eq!(st, ProcessProfileState::AuditExported);
    assert!(st.verify_compat(&p_a).is_err());
    assert!(st.begin_audit_export().is_err());

    // 2. Reverse order: BOTH `MutatedIncomplete` and `Ready` block `begin_audit_export`.
    let mut p_mix_a = p_a.clone();
    p_mix_a.moe_mix = Some(mix_a);
    let mut p_mix_b = p_a;
    p_mix_b.moe_mix = Some(mix_b.clone());

    let mut st_open = ProcessProfileState::Uninitialized;
    st_open.mark_entering_load(&p_mix_a);
    assert!(st_open.begin_audit_export().is_err());

    // 3. External manifest swap (preflight validated A, q38c OnceLock cached B): reconciling
    //    `MutatedIncomplete` with actual mix B rejects a later retry requesting A and admits B.
    st_open.sync_actual_moe_mix(Some(mix_b));
    assert!(st_open.verify_compat(&p_mix_a).is_err());
    assert!(st_open.verify_compat(&p_mix_b).is_ok());

    // 4. R9-M1 & R10-M1: Atomic swap changing `rms_norm_eps` during load OR load panic reconciles
    //    `MutatedIncomplete` to actual B, blocking retry A and admitting B.
    let mut p_eps_b = p_mix_b.clone();
    p_eps_b.model.rms_norm_eps_bits = 1e-5f32.to_bits();
    st_open.reconcile_on_load_panic(p_eps_b.clone());
    assert!(st_open.verify_compat(&p_mix_b).is_err());
    assert!(st_open
        .reconcile_loaded_profile(&p_mix_b, p_eps_b.clone())
        .is_err());
    let reconciled = st_open
        .reconcile_loaded_profile(&p_eps_b, p_eps_b.clone())
        .expect("matching profile reconciles");

    // R10-M2: `Ready` mismatch preserves `ready_profile()` for global restore; lease blocks 2nd open.
    let mut lock_st = ProcessMetalLockState::new();
    lock_st.profile.promote_ready(reconciled.clone());
    lock_st.acquire_device_lease();
    assert!(lock_st.ensure_no_active_device().is_err());
    lock_st.release_device_lease();
    assert!(lock_st.ensure_no_active_device().is_ok());
    let mut p_trellis_flip = reconciled.clone();
    p_trellis_flip.q4ples1_present = !reconciled.q4ples1_present;
    assert!(lock_st
        .profile
        .reconcile_loaded_profile(&reconciled, p_trellis_flip)
        .is_err());
    assert_eq!(lock_st.profile.ready_profile(), Some(&reconciled));
    assert!(lock_st.profile.begin_audit_export().is_err());

    // 5. `Q38_TMAX` & `Q38_LOAD_THREADS` preflight guards reject malformed values.
    let no_file = |_: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    let no_suf = |_: &str, _: &str| false;
    for (k, bad) in [
        ("Q38_TMAX", ""),
        ("Q38_TMAX", "2048"),
        ("Q38_TMAX", "4100"),
        ("Q38_LOAD_THREADS", ""),
        ("Q38_LOAD_THREADS", "abc"),
        ("Q38_LOAD_THREADS", "0"),
    ] {
        assert!(resolve_overlay_plan_from_lookup(
            |e| (e == k).then(|| bad.into()),
            no_file,
            no_suf
        )
        .is_err());
    }
    assert!(resolve_overlay_plan_from_lookup(
        |e| match e {
            "Q38_TMAX" => Some("4096".into()),
            "Q38_LOAD_THREADS" => Some("4".into()),
            _ => None,
        },
        no_file,
        no_suf
    )
    .is_ok());
}

#[test]
fn r5_b1_m1_mix_store_preflight_validates_files_signs_and_head_shadowing() {
    let root = make_test_dir("mix");
    let d3 = root.join("p3");
    let d4 = root.join("p4");
    std::fs::create_dir_all(&d3).unwrap();
    std::fs::create_dir_all(&d4).unwrap();
    let mix = ParsedMoeMix {
        layers: vec![(4, 3)],
        dirs: BTreeMap::from([(3, d3.clone()), (4, d4.clone())]),
    };

    // Missing layer files rejected before load.
    assert!(verify_mix_signs_and_files(&mix).is_err());
    write_safetensors(
        &d3.join("layer_00_e8p.safetensors"),
        r#"{"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
        4,
    );
    write_safetensors(
        &d4.join("layer_00_e8p4.safetensors"),
        r#"{"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
        4,
    );
    // Missing signs.safetensors rejected.
    assert!(verify_mix_signs_and_files(&mix).is_err());
    // Differing signs.safetensors rejected.
    let v = 16usize;
    let d = 64usize;
    let s_bytes = v * (d / 64) * 2;
    let bad_signs = format!(
        r#"{{"language_model.lm_head.scales":{{"dtype":"F16","shape":[{v},1],"data_offsets":[0,{s_bytes}]}}}}"#
    );
    let ok_signs = r#"{"__sign_2560":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    write_safetensors(&d3.join("signs.safetensors"), &bad_signs, s_bytes);
    write_safetensors(&d4.join("signs.safetensors"), ok_signs, 16);
    assert!(verify_mix_signs_and_files(&mix).is_err());

    // Identical signs.safetensors passes file/signs verification, and keeps lm_head.scales.
    write_safetensors(&d4.join("signs.safetensors"), &bad_signs, s_bytes);
    let (_, files, lut0) = verify_mix_signs_and_files(&mix).unwrap();
    assert!(mix_keep_tensor(
        files.last().unwrap(),
        "language_model.lm_head.scales",
        &mix.layers,
        lut0.as_deref()
    ));

    #[cfg(target_os = "macos")]
    {
        let base_dir = root.join("base");
        std::fs::create_dir_all(&base_dir).unwrap();
        let w_bytes = v * d;
        let emb_bytes = v * d * 2;
        let base_hdr = format!(
            concat!(
                r#"{{"language_model.model.embed_tokens.weight":{{"dtype":"BF16","shape":[{v},{d}],"data_offsets":[0,{e1}]}},"#,
                r#""language_model.lm_head.weight":{{"dtype":"U32","shape":[{v},{wc}],"data_offsets":[{e1},{e2}]}},"#,
                r#""language_model.lm_head.scales":{{"dtype":"BF16","shape":[{v},1],"data_offsets":[{e2},{e3}]}},"#,
                r#""language_model.lm_head.biases":{{"dtype":"BF16","shape":[{v},1],"data_offsets":[{e3},{e4}]}}}}"#
            ),
            v = v,
            d = d,
            wc = d / 4,
            e1 = emb_bytes,
            e2 = emb_bytes + w_bytes,
            e3 = emb_bytes + w_bytes + s_bytes,
            e4 = emb_bytes + w_bytes + s_bytes * 2,
        );
        write_safetensors(
            &base_dir.join("model.safetensors"),
            &base_hdr,
            emb_bytes + w_bytes + s_bytes * 2,
        );
        let base_store = crate::st::Store::try_open_filtered(
            &base_dir,
            vec![base_dir.join("model.safetensors")],
            &|_, _| true,
        )
        .unwrap();
        let mix_store = super::super::step_support::open_mix_overlay_store(&mix).unwrap();
        fn store_desc<'a>(st: &'a crate::st::Store, name: &str) -> Option<TensorShapeDesc<'a>> {
            let info = st.t.get(name)?;
            Some(TensorShapeDesc {
                dtype: &info.dtype,
                shape: &info.shape,
                byte_len: info.end.checked_sub(info.start)?,
            })
        }
        assert!(validate_effective_lm_head(&base_store, &[], v, d, "base", store_desc).is_ok());
        // R5 BLOCKER: F16 lm_head.scales inside mix signs.safetensors MUST be rejected!
        assert!(
            validate_effective_lm_head(&base_store, &[&mix_store], v, d, "mix", store_desc)
                .is_err()
        );

        // Clean signs.safetensors without bad head tensors passes.
        write_safetensors(&d3.join("signs.safetensors"), ok_signs, 16);
        write_safetensors(&d4.join("signs.safetensors"), ok_signs, 16);
        let clean_mix = super::super::step_support::open_mix_overlay_store(&mix).unwrap();
        assert!(
            validate_effective_lm_head(&base_store, &[&clean_mix], v, d, "mix_ok", store_desc)
                .is_ok()
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r13_b1_m1_rejects_ngl_slacktier_env_overrides() {
    let no_file = |_: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    let no_suf = |_: &str, _: &str| false;
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_NGL").then(|| "/nonexistent/bad.ngl".into()),
        no_file,
        no_suf
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_PLE_SLACKTIER").then(|| "1".into()),
        no_file,
        no_suf
    )
    .is_err());
    assert!(resolve_overlay_plan_from_lookup(
        |k| (k == "Q38_PLE_SLACKTIER").then(|| "0".into()),
        no_file,
        no_suf
    )
    .is_ok());
}

#[test]
fn r5_m4_ple_row_coverage_rejects_short_tables_across_all_formats() {
    let cfg = serde_json::json!({
        "text_config": {
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_eos_token_id": 100
        }
    });
    // A legacy-only `eos_token_id` is not read here; the canonical key comes from the runtime resolver.
    let legacy = serde_json::json!({
        "text_config": {"ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8, "eos_token_id": 100}
    });
    let none = |_: &str, _: usize| -> Result<Vec<i64>> { Ok(vec![0; 16]) };
    let err =
        validate_ple_config_and_coverage(&legacy, 1024, 128, 160, "Q4PLES1", none).unwrap_err();
    assert!(err.to_string().contains("ple_eos_token_id"), "{err}");
    let sizes = vec![10i64; 16];
    let mut offs = Vec::with_capacity(16);
    for j in 0..16 {
        offs.push((j as i64) * 10);
    }
    let reader = |key: &str, len: usize| -> Result<Vec<i64>> {
        if key.ends_with("layer_multipliers") && len == 3 {
            Ok(vec![1, 3, 7])
        } else if key.ends_with("ngram_heads_vocab_sizes") && len == 16 {
            Ok(sizes.clone())
        } else if key.ends_with("ngram_heads_offsets") && len == 16 {
            Ok(offs.clone())
        } else {
            Err(RuntimeError::Format(format!("unexpected {key}")))
        }
    };
    for label in ["Q4PLES1", "BF16", "affine-4bit"] {
        assert!(validate_ple_config_and_coverage(&cfg, 1024, 128, 160, label, reader).is_ok());
        assert!(validate_ple_config_and_coverage(&cfg, 1024, 128, 159, label, reader).is_err());
    }
    let mut neg_offs = offs.clone();
    neg_offs[3] = -1;
    assert!(validate_ple_row_coverage(&sizes, &neg_offs, 1000, "Q4PLES1").is_err());
    let mut zero_sz = sizes.clone();
    zero_sz[5] = 0;
    assert!(validate_ple_row_coverage(&zero_sz, &offs, 1000, "BF16").is_err());
}

#[test]
fn m_mm3_should_load_mtp_skips_fixed1_and_unfused() {
    assert!(!should_load_mtp(
        true,
        SpecWidthPolicy::Fixed(1),
        true,
        false
    ));
    assert!(!should_load_mtp(true, SpecWidthPolicy::Auto, false, false));
    assert!(!should_load_mtp(
        true,
        SpecWidthPolicy::Fixed(2),
        false,
        false
    ));
    assert!(!should_load_mtp(true, SpecWidthPolicy::Auto, true, true));
    assert!(!should_load_mtp(false, SpecWidthPolicy::Auto, true, false));
    assert!(should_load_mtp(true, SpecWidthPolicy::Auto, true, false));
    assert!(should_load_mtp(
        true,
        SpecWidthPolicy::Fixed(2),
        true,
        false
    ));
    assert!(should_load_mtp(
        true,
        SpecWidthPolicy::Fixed(3),
        true,
        false
    ));
}
