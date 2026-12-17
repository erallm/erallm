//! `ModelCfg` preset, topology-parse, and norm-convention MSL tests.
use super::*;

#[test]
fn model_cfg_presets_and_derived_dimensions() {
    let c35 = ModelCfg::qwen4_35b();
    c35.validate().expect("35b preset valid");
    assert_eq!(c35.nl, 40);
    assert_eq!(c35.d, 2048);
    assert_eq!(c35.h(), 8192);
    assert_eq!(c35.hc_lr, 256);
    assert_eq!(c35.ne, 256);
    assert_eq!(c35.topk, 8);
    assert_eq!(c35.inter, 512);
    assert_eq!(c35.sh_inter, 512);
    assert_eq!(c35.rsh(), 1280);
    assert_eq!(c35.rtr_tgs(), 32);
    assert_eq!(c35.gdn_key(), 2048);
    assert_eq!(c35.gdn_vd(), 4096);
    assert_eq!(c35.gdn_ch(), 8192);
    assert_eq!(c35.gdn_proj(), 12352);
    assert_eq!(c35.gdn_ft(), 6208);
    assert_eq!(c35.gdn_out_nsl(), 4);
    assert_eq!(c35.qsa_qrows(), 8192);
    assert_eq!(c35.qsa_astr(), 9216);
    assert_eq!(c35.qsa_out_dim(), 4096);
    assert_eq!(c35.qsa_gqa(), 8);
    assert_eq!(c35.idx_qk_out(), 640);
    assert_eq!(c35.ple_head_dim, 128);
    assert_eq!(c35.ple_slot_bf16(), 4096);
    assert_eq!(c35.ple_slot_4bit(), 1280);
    assert_eq!(c35.d_t16(), 128);
    assert_eq!(c35.i_t16(), 32);
    assert_eq!(c35.d_h128(), 16);
    assert_eq!(c35.i_h128(), 4);
    assert_eq!(c35.hc_nd_tgs(), 64);
    assert_eq!(c35.hc_mo_tgs(), 64);
    assert_eq!(c35.hc_part_elems(), 4096);
    assert_eq!(c35.hc_blk_elems(), 128);
    assert_eq!(c35.h_tgs256(), 32);

    let c125 = ModelCfg::qwen38_125b();
    c125.validate().expect("125b preset valid");
    assert_eq!(c125.h(), 10240);
    assert_eq!(c125.rsh(), 1792);
    assert_eq!(c125.gdn_vd(), 6144);
    assert_eq!(c125.gdn_ch(), 10240);
    assert_eq!(c125.gdn_proj(), 16480);
    assert_eq!(c125.gdn_ft(), 8288);
    assert_eq!(c125.gdn_out_nsl(), 6);
    assert_eq!(c125.qsa_qrows(), 12288);
    assert_eq!(c125.qsa_astr(), 13312);
    assert_eq!(c125.qsa_out_dim(), 6144);
    assert_eq!(c125.qsa_gqa(), 12);
    assert_eq!(c125.idx_qk_out(), 640);
    assert_eq!(c125.ple_head_dim, 160);
    assert_eq!(c125.ple_slot_bf16(), 5120);
    assert_eq!(c125.ple_slot_4bit(), 1600);
    assert_eq!(c125.hc_blk_elems(), 160);
}

#[test]
fn model_cfg_parses_qwen4_35b_and_qwen38_125b_json() {
    let j35 = serde_json::json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "hc_count": 4,
            "hc_lowrank": 256,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            },
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "vocab_size": 248320
        }
    });
    let parsed = ModelCfg::from_topology_json(&j35).expect("parse Qwen4-35B-A3B json");
    assert_eq!(parsed, ModelCfg::qwen4_35b());
    assert!(!parsed.rope.is_yarn());
    assert_eq!(parsed.max_pos, 1_048_576);

    let real_125b_path = crate::test_assets::path("sushi_stq_4bpw_topology.json");
    let real_125b = std::path::Path::new(&real_125b_path);
    if real_125b.is_file() {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(real_125b).unwrap()).unwrap();
        let c = ModelCfg::from_topology_json(&v).expect("parse real 125B config");
        assert_eq!(
            (c.nl, c.d, c.ne, c.topk, c.inter, c.ple_head_dim),
            (48, 2560, 512, 10, 640, 160)
        );
    }

    // Reject unsupported model_type and invalid tiling.
    let bad_mt = serde_json::json!({"model_type": "llama", "text_config": {"model_type": "llama"}});
    assert!(ModelCfg::from_topology_json(&bad_mt).is_err());

    let mut bad_d = ModelCfg::qwen4_35b();
    bad_d.d = 2100;
    assert!(bad_d.validate().is_err());

    // Finding #8: enforce 6 * topk <= 64 (topk <= 10) for M<=6 planner and 32 * topk <= 320 for M=32 prefill.
    let mut bad_topk = ModelCfg::qwen4_35b();
    bad_topk.topk = 11;
    assert!(bad_topk.validate().is_err());
    bad_topk.topk = 10;
    assert!(bad_topk.validate().is_ok());

    assert_eq!(
        ModelCfg::from_arch_flag("qwen4-35b").unwrap(),
        ModelCfg::qwen4_35b()
    );
    assert_eq!(
        ModelCfg::from_arch_flag("qwen3.8").unwrap(),
        ModelCfg::qwen38_125b()
    );
    assert!(ModelCfg::from_arch_flag("unknown-arch").is_err());
}

#[test]
fn model_cfg_parses_norm_convention() {
    let with = |nc: Option<serde_json::Value>| {
        let mut tc = serde_json::json!({"model_type": "qwen4_moe", "num_hidden_layers": 40, "hidden_size": 2048});
        if let Some(v) = nc {
            tc["norm_convention"] = v;
        }
        ModelCfg::from_topology_json(&tc)
    };
    assert!(!with(None).unwrap().norm_zero_centred);
    assert!(
        !with(Some(serde_json::Value::Null))
            .unwrap()
            .norm_zero_centred
    );
    assert!(
        !with(Some("plus_one_bf16".into()))
            .unwrap()
            .norm_zero_centred
    );
    let zc = with(Some("zero_centred".into())).unwrap();
    assert!(zc.norm_zero_centred);
    // only the norm convention differs from the preset
    assert_eq!(
        ModelCfg {
            norm_zero_centred: false,
            ..zc
        },
        ModelCfg::qwen4_35b()
    );
    let e = with(Some("zero_centered".into())).unwrap_err();
    assert!(e.contains("norm_convention"), "{e}");
    assert!(with(Some(serde_json::json!(1))).is_err());
    assert!(!ModelCfg::qwen4_35b().norm_zero_centred && !ModelCfg::qwen38_125b().norm_zero_centred);
    assert!(norm_off_msl_for(true).contains("NORM_OFF = 1.0f;"));
    assert!(norm_off_msl_for(false).contains("NORM_OFF = 0.0f;"));
    assert_eq!(
        norm_msl_for("x * (bff(w[i]) + NORM_OFF);", false),
        "x * bff(w[i]);"
    );
}

#[test]
fn model_cfg_rotary_precedence_matches_runtime_and_validates_kernel_geometry() {
    let mk_doc = |outer: Option<f64>, nested: Option<f64>| {
        let mut tc = serde_json::json!({
            "model_type": "qwen4_moe_text",
            "head_dim": 256,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0
            }
        });
        if let Some(o) = outer {
            tc["partial_rotary_factor"] = serde_json::json!(o);
        }
        if let Some(n) = nested {
            tc["rope_parameters"]["partial_rotary_factor"] = serde_json::json!(n);
        }
        serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": tc
        })
    };

    // Nested partial_rotary_factor=0.25 wins over outer=0.5 -> rot_dim == 64, valid for Metal kernels.
    let nested_25 = mk_doc(Some(0.5), Some(0.25));
    let rt_25 = erallm_runtime::ModelConfig::from_topology_json(&nested_25).expect("runtime parse");
    let mc_25 = ModelCfg::from_topology_json(&nested_25).expect("metal parse");
    assert_eq!(rt_25.qsa_rot_dim, 64);
    assert_eq!(rt_25.rope.rot_dim(), 64);
    assert_eq!(mc_25.qsa_rot, 64);
    assert_eq!(mc_25.rope.rot_dim(), 64);
    assert_eq!(mc_25, ModelCfg::qwen4_35b());
    crate::attn::validate_attn_rope_geometry(mc_25.qsa_hd, mc_25.qsa_rot, &mc_25.rope)
        .expect("rot_dim=64 supported by Metal kernels");

    // Inverse pairing: nested partial_rotary_factor=0.5 wins over outer=0.25 -> rot_dim == 128,
    // consistent across ModelCfg and erallm_runtime, and rejected cleanly by Metal kernel validation.
    let nested_50 = mk_doc(Some(0.25), Some(0.5));
    let rt_50 = erallm_runtime::ModelConfig::from_topology_json(&nested_50).expect("runtime parse");
    let mc_50 = ModelCfg::from_topology_json(&nested_50).expect("metal parse");
    assert_eq!(rt_50.qsa_rot_dim, 128);
    assert_eq!(rt_50.rope.rot_dim(), 128);
    assert_eq!(mc_50.qsa_rot, 128);
    assert_eq!(mc_50.rope.rot_dim(), 128);
    let err = crate::attn::validate_attn_rope_geometry(mc_50.qsa_hd, mc_50.qsa_rot, &mc_50.rope)
        .expect_err("rot_dim=128 must be rejected cleanly before kernel codegen");
    assert!(
        err.contains("qsa_rot=128") && err.contains("rot_dim=64"),
        "{err}"
    );

    // Mismatched synthetic ModelCfg (qsa_rot != rope.rot_dim()) fails both validate() and kernel check.
    let mut mismatched = ModelCfg::qwen4_35b();
    mismatched.rope = RopeConfig::Default {
        theta: 1e7,
        rot_dim: 128,
    };
    assert!(mismatched.validate().is_err());
    assert!(crate::attn::validate_attn_rope_geometry(
        mismatched.qsa_hd,
        mismatched.qsa_rot,
        &mismatched.rope
    )
    .is_err());

    // Non-conflicting configs and both built-in presets remain unchanged and emit identical attention MSL.
    for doc in [
        mk_doc(Some(0.25), Some(0.25)),
        mk_doc(Some(0.25), None),
        mk_doc(None, Some(0.25)),
        mk_doc(None, None),
    ] {
        let parsed = ModelCfg::from_topology_json(&doc).expect("non-conflicting parse");
        assert_eq!(parsed, ModelCfg::qwen4_35b());
    }
    for preset in [ModelCfg::qwen38_125b(), ModelCfg::qwen4_35b()] {
        preset.validate().expect("preset valid");
        assert_eq!(preset.qsa_hd, 256);
        assert_eq!(preset.qsa_rot, 64);
        assert_eq!(preset.rope.rot_dim(), 64);
        let msl = crate::attn::attn_msl_rope(
            preset.qsa_qh,
            preset.qsa_kvh,
            preset.qsa_hd,
            preset.qsa_rot,
            &preset.rope,
            preset.eps,
            4096,
        );
        assert!(msl.contains("HD = 256, ROT = 64"));
    }
}
