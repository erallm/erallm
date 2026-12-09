//! ADR-0003 Metal Wave 6C Astra R1 regressions (0-GPU): `Q38_BMAX` parsed and bounded at the `Scr` rows with only
//! 6C on (B1), `u128` checked bounds with no overflow panic (B2), down / up `Wp` / `Wsb` 32-bit indices (M1), the
//! kept MTP layer gate (M2), the non-STQ store preflight (M3), spec mode resolved before `Ready` (M4), and the
//! tail-merged widest chunk (m1).
use super::wave6_hc::validate_shape;
use super::wave6_hc_cfg::{
    check_capacity, index_bounds, mtp_gate, open_check_at, open_check_bmax_at, open_check_cfg,
    open_check_cfg_bmax, w6c_max_chunk_rows, w6c_preflight_stq, HcPfLayout, HcPfMtp, HcPfScrBytes,
};
use crate::backend::spec_runtime::ENV_WAVE6_HC_PF;
use crate::model_cfg::ModelCfg;
use erallm_runtime::RuntimeError;

fn lookup(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let m: std::collections::HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent)
}

const Q4: (usize, usize, usize) = (2048, 256, 4);

fn config_msg(r: erallm_runtime::Result<()>) -> String {
    match r {
        Err(RuntimeError::Config(m)) => m,
        other => panic!("expected Config, got {other:?}"),
    }
}

fn cfg_with(d: usize, low: usize) -> ModelCfg {
    let mut c = ModelCfg::qwen4_35b();
    (c.d, c.hc_lr, c.hc) = (d, low, 4);
    c
}

#[test]
fn r1_b1_bmax_is_parsed_and_bounded_with_only_6c_on() {
    let c = ModelCfg::qwen4_35b();
    let open =
        |bmax: &str| open_check_cfg(true, &c, (2048, 0), lookup(&[("Q38_BMAX", bmax)]), None);
    // No Wave 6A toggle in the lookup: Wave 6C alone must still reject every bad / oversized `Q38_BMAX`.
    let m = config_msg(open("abc"));
    assert!(m.contains("Q38_BMAX") && m.contains(ENV_WAVE6_HC_PF), "{m}");
    for huge in ["18446744073709551615", "1844674407370955161", "1048576"] {
        let m = config_msg(open(huge));
        assert!(
            m.contains("u32::MAX") || m.contains("overflows"),
            "{huge}: {m}"
        );
    }
    assert!(open("4096").is_ok() && open("0").is_ok());
    assert!(open_check_cfg(true, &c, (2048, 0), lookup(&[]), None).is_ok());
    // Bounds run at `m_cap = max(alloc_m, mscr)`, the rows `Scr` allocates (not at the chunk alone).
    let (d, low) = (Q4.0, Q4.1);
    let first_bad = (2048..1 << 20)
        .step_by(32)
        .find(|&r| index_bounds(d, low, r).is_err());
    let r = first_bad.unwrap();
    let at = |b: usize| {
        open_check_at(
            true,
            Q4,
            (7, 0),
            lookup(&[("Q38_BMAX", &b.to_string())]),
            None,
        )
    };
    assert!(at(r - 32).is_ok() && at(r).is_err());
    // Toggle off: `Q38_BMAX` is not this check's concern.
    assert!(open_check_cfg(false, &c, (2048, 0), lookup(&[("Q38_BMAX", "abc")]), None).is_ok());
}

#[test]
fn r1_b2_bounds_never_overflow_and_reject_with_config() {
    let big = 1usize << 62;
    for (d, low) in [
        (big, 256),
        (2048, big),
        (usize::MAX, usize::MAX),
        (big, big),
    ] {
        assert!(index_bounds(d, low, 2048).is_err(), "{d} {low}");
        assert!(index_bounds(d, low, usize::MAX).is_err(), "{d} {low}");
        assert!(HcPfLayout::try_new(d, low, 2048).is_err(), "{d} {low}");
        let full = HcPfScrBytes {
            h: u64::MAX,
            n: u64::MAX,
            part: u64::MAX,
            blk: u64::MAX,
            mixed: u64::MAX,
            inj: u64::MAX,
            br: u64::MAX,
        };
        assert!(check_capacity(d, low, 2048, &full).is_err());
        let m = config_msg(open_check_cfg(
            true,
            &cfg_with(d, low),
            (2048, 0),
            lookup(&[]),
            None,
        ));
        assert!(m.contains(ENV_WAVE6_HC_PF), "{m}");
    }
    assert!(index_bounds(2048, 256, usize::MAX).is_err());
    assert!(validate_shape(big, 256, 4).is_err() && validate_shape(usize::MAX, 256, 4).is_err());
    assert!(HcPfLayout::try_new(2048, 256, 2048).is_ok());
}

#[test]
fn r1_m1_down_up_weight_indices_fit_u32() {
    let m = config_msg(open_check_cfg(
        true,
        &cfg_with(12288, 786432),
        (2048, 0),
        lookup(&[]),
        None,
    ));
    assert!(m.contains("Wp") && m.contains("u32::MAX"), "{m}");
    // `FH * FLOW / 8 <= u32::MAX` boundary at FD = 12288 (FH = 49152): FLOW = 699008 fits, the next multiple of 64
    // does not (scratch bounds at 2048 rows stay in range on both sides).
    assert!(index_bounds(12288, 699008, 2048).is_ok());
    let e = index_bounds(12288, 699072, 2048).unwrap_err();
    assert!(e.contains("Wp"), "{e}");
    assert!(open_check_cfg(true, &cfg_with(12288, 699008), (2048, 0), lookup(&[]), None).is_ok());
}

#[test]
fn r1_m2_kept_mtp_layer_must_run_the_wave6c_hc_prefill() {
    let good = HcPfMtp {
        ha_a8: true,
        hm_a8: true,
        stq_batch: true,
    };
    assert!(mtp_gate(true, Some(good)).is_ok() && mtp_gate(true, None).is_ok());
    for (f, why) in [
        (
            HcPfMtp {
                ha_a8: false,
                ..good
            },
            "ha.cm=false",
        ),
        (
            HcPfMtp {
                hm_a8: false,
                ..good
            },
            "hm.cm=false",
        ),
        (
            HcPfMtp {
                stq_batch: false,
                ..good
            },
            "STQ attention",
        ),
    ] {
        let e = mtp_gate(true, Some(f)).unwrap_err();
        assert!(e.contains(ENV_WAVE6_HC_PF) && e.contains(why), "{why}: {e}");
        assert!(mtp_gate(false, Some(f)).is_ok());
    }
    // Live gate: `Config`, on the MTP kept after `Standard` drops it, inside `resolve_open_spec` (before Ready).
    let cfg = include_str!("wave6_hc_cfg.rs");
    assert!(cfg.contains("mtp_gate(hc_pf, facts).map_err(erallm_runtime::RuntimeError::Config)"));
    let g = include_str!("../../backend/guards.rs");
    let ro = &g[g.find("pub(crate) fn resolve_open_spec(").unwrap()..];
    let ro = &ro[..ro.find("\n}\n").unwrap()];
    let (keep, gate) = (
        ro.find("let mtp = mtp.filter(|_| mode != MetalSpecMode::Standard);")
            .unwrap(),
        ro.find("crate::hc2m16::w6c_mtp_gate(model.s.w6c_hc_pf, mtp.as_ref())?;")
            .unwrap(),
    );
    assert!(ro.find("resolve_spec_mode(").unwrap() < keep && keep < gate);
}

#[test]
fn r1_m3_non_stq_store_is_rejected_before_the_profile_is_inspected() {
    let e = w6c_preflight_stq(true, false).unwrap_err();
    assert!(e.contains(ENV_WAVE6_HC_PF) && e.contains(".trellis"), "{e}");
    assert!(w6c_preflight_stq(true, true).is_ok() && w6c_preflight_stq(false, false).is_ok());
    let ex = include_str!("../../backend/spec_exec.rs");
    assert!(
        ex.contains("crate::hc2m16::w6c_preflight_stq(hc_pf, stq).map_err(RuntimeError::Config)")
    );
    let step = include_str!("../../backend/step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (val, pre, insp, lock) = (
        lb.find("validate_store_tensors(&store,").unwrap(),
        lb.find("super::spec_exec::w6_preflight_store(&store, w6d, w6b.hc_pf)?;")
            .unwrap(),
        lb.find("inspect_process_profile(spec,").unwrap(),
        lb.find("load_model_under_lock(").unwrap(),
    );
    assert!(val < pre && pre < insp && insp < lock);
}

#[test]
fn r1_m4_spec_mode_resolves_before_ready_and_the_lease() {
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    let (verify, spec, err, ready, lease) = (
        lu.find("verify_loaded_model_and_ple(").unwrap(),
        lu.find("super::guards::resolve_open_spec(&model, mtp, width_policy)")
            .unwrap(),
        lu.find(
            "restore_mutable_q38c_globals(&prev);\n            }\n            return Err(err);",
        )
        .unwrap(),
        lu.find("locked.profile.promote_ready(verified_profile);")
            .unwrap(),
        lu.find("locked.acquire_device_lease();").unwrap(),
    );
    assert!(verify < spec && spec < err && err < ready && ready < lease);
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let lb = &lb[..lb.find("\n}\n").unwrap()];
    assert!(
        !lb.contains("resolve_spec_mode(") && !lb.contains("can_mx_dc") && !lb.contains("mut mtp")
    );
    // `Fixed(3)` without MxDc (e.g. `Q38_GDN_DC=0`) is the `Config` that must now fail before `promote_ready`.
    use crate::backend::guards::resolve_spec_mode;
    use erallm_runtime::engine::SpecWidthPolicy;
    assert!(matches!(
        resolve_spec_mode(true, true, false, false, true, SpecWidthPolicy::Fixed(3)),
        Err(RuntimeError::Config(_))
    ));
}

#[test]
fn r1_minor_m1_tail_merged_widest_chunk_reaches_the_pf_path() {
    let at = |rows| open_check_at(true, Q4, rows, lookup(&[]), None);
    for c in 1..=6 {
        let e = at((c, 0)).unwrap_err();
        assert!(e.contains("> 6 rows"), "{c}: {e}");
    }
    assert!(at((5, 1)).is_err() && at((1, 32)).is_err());
    assert!(at((6, 1)).is_ok() && at((6, 4)).is_ok() && at((7, 0)).is_ok());
    // plan_chunks_tail merges only tail < chunk_m: (2,5), (3,4), (4,2) reach <= 6 and fail; (4,3)/(6,1)/(7,0) pass.
    for (chunk, tail, ok) in [
        (2, 5, false),
        (3, 4, false),
        (4, 2, false),
        (4, 3, true),
        (6, 1, true),
        (7, 0, true),
    ] {
        let cap = crate::wave2::alloc_rows(chunk, tail);
        let max_real = (1..=32)
            .flat_map(|p| crate::wave2::plan_chunks_tail(0, p, chunk, tail, cap))
            .map(|(_, mc)| mc)
            .max()
            .unwrap();
        assert_eq!(w6c_max_chunk_rows(chunk, tail, cap), max_real);
        assert_eq!(at((chunk, tail)).is_ok(), ok, "({chunk},{tail})");
    }
}

#[test]
fn r1_bmax_raii_pin_and_full_part_bounds() {
    let c = ModelCfg::qwen4_35b();
    // Validated Q38_BMAX is returned as raw `Some(32)` and reused without rereading env when `pre_bmax = Some`.
    let raw = open_check_bmax_at(
        true,
        Q4,
        (2048, 0),
        lookup(&[("Q38_BMAX", "32")]),
        None,
        None,
    )
    .unwrap();
    assert_eq!(raw, Some(32));
    assert_eq!(
        open_check_bmax_at(
            true,
            Q4,
            (2048, 0),
            lookup(&[("Q38_BMAX", "abc")]),
            None,
            Some(32)
        )
        .unwrap(),
        Some(32)
    );
    let slot = crate::eng::BmaxSlot::new();
    {
        let _p = crate::eng::BmaxPinGuard::pin_in(&slot, raw);
        assert_eq!(crate::eng::bmax_with(slot.get(), || panic!("no env")), 32);
    }
    assert_eq!(slot.get(), None);
    crate::eng::BmaxPinGuard::pin_in(&slot, Some(32)).disarm();
    assert_eq!((slot.get(), slot.replace(None)), (Some(32), Some(32)));
    // Wiring: pinned before load (covers Kern::new, Scr, W2Scr, Mtp), disarmed after lease, cleared on drop.
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()..];
    let p = |s: &str| lu.find(s).unwrap();
    assert!(p("BmaxPinGuard::pin(w6.bmax_raw)") < p("load_model_with_lm_argmax("));
    assert!(p("locked.acquire_device_lease();") < p("bmax_pin.disarm();"));
    assert!(step.contains("crate::eng::set_bmax_override(None);"));
    let scr = include_str!("../eng/scratch.rs");
    let bw = &scr[scr.find("pub fn with_wave2_w6(").unwrap()..];
    let bw = &bw[..bw.find("\n    }\n").unwrap()];
    assert!(bw.contains("scr_bmax_rows(&w6cfg, mscr)") && !bw.contains("mscr()"));
    // Full `s.part` overflow rejected cleanly without panic/wrap on both paths:
    // (a) valid 35B `qwen4_moe` JSON with `linear_value_head_dim = 2^56` passes `from_topology_json` (`gvd=2^61`,
    //     `(gvd/1024)*d=2^62` fits usize) and is rejected by Wave 6C `open_check_cfg_bmax` with `RuntimeError::Config`;
    // (b) overflowing `config.json` dims (`2^62`) fail `ModelCfg::from_topology_json` (`RuntimeError::Format` at open).
    let mut big = c;
    (big.gdn_vh, big.gdn_vd_head) = (usize::MAX, usize::MAX);
    let e =
        config_msg(open_check_cfg_bmax(true, &big, (2048, 0), lookup(&[]), None, None).map(|_| ()));
    assert!(e.contains("s.part"), "{e}");
    let base_35b = serde_json::json!({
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
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_layer_ids": [2],
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            },
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6
        }
    });
    assert_eq!(
        ModelCfg::from_topology_json(&base_35b).unwrap(),
        ModelCfg::qwen4_35b()
    );
    let mut part_ovf = base_35b.clone();
    part_ovf["text_config"]["linear_value_head_dim"] = serde_json::json!(1u64 << 56);
    let parsed_ovf = ModelCfg::from_topology_json(&part_ovf).unwrap();
    let e = config_msg(
        open_check_cfg_bmax(true, &parsed_ovf, (2048, 0), lookup(&[]), None, None).map(|_| ()),
    );
    assert!(e.contains("s.part"), "{e}");
    for (field, val) in [
        ("linear_value_head_dim", 1u64 << 62),
        ("linear_key_head_dim", 1u64 << 62),
        ("head_dim", 1u64 << 62),
        ("indexer_head_dim", 1u64 << 62),
        ("hidden_size", 1u64 << 62),
    ] {
        let mut bad = base_35b.clone();
        bad["text_config"][field] = serde_json::json!(val);
        assert!(
            ModelCfg::from_topology_json(&bad).is_err(),
            "{field}={val} must fail validate() without overflow panic/wrap"
        );
    }
    assert!(step.contains("RuntimeError::Format(format!(\n            \"invalid Metal ModelCfg"));
}
