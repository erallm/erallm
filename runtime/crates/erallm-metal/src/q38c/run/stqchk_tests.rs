use super::*;
use crate::eng::H;

#[test]
fn mtp_width_default_degrades_explicit_kept() {
    let fits_le = |lim: usize| move |mm: usize| mm <= lim;
    assert_eq!(super::mtp_width(None, 3, &fits_le(3)), 3);
    assert_eq!(super::mtp_width(None, 3, &fits_le(2)), 2); // context budget / non-fp32 GDN: M = 3 -> 2
    assert_eq!(super::mtp_width(None, 2, &fits_le(1)), 2); // default 2 never degrades here (caller: M = 1 path)
    assert_eq!(super::mtp_width(Some(3), 2, &fits_le(2)), 3); // explicit width kept (caller falls back to M = 1)
    assert_eq!(super::mtp_width(Some(6), 3, &fits_le(6)), 6);
}

#[test]
fn stqchk_checked_metrics_reject_nan_and_inf() {
    // Finite baseline passes.
    assert_eq!(checked_max(0.1, 0.5, "m").unwrap(), 0.5);
    assert!(checked_rel_err(&[1.0f32, -2.0], &[1.0f64, -2.0], "ok").unwrap() < 1e-12);
    assert!((checked_cosine(&[1.0f32, 2.0], &[1.0f32, 2.0], "cos").unwrap() - 1.0).abs() < 1e-12);

    // NaN and Inf MUST fail loudly (never silently ignored as in f64::max).
    assert!(checked_max(0.0, f64::NAN, "nan_b").is_err());
    assert!(checked_max(f64::NAN, 0.0, "nan_a").is_err());
    assert!(checked_max(0.0, f64::INFINITY, "inf_b").is_err());
    assert!(checked_rel_err(&[1.0f32, f32::NAN], &[1.0f64, 2.0], "gpu_nan").is_err());
    assert!(checked_rel_err(&[1.0f32, f32::INFINITY], &[1.0f64, 2.0], "gpu_inf").is_err());
    assert!(checked_rel_err(&[1.0f32, 2.0], &[1.0f64, f64::NAN], "ref_nan").is_err());
    assert!(checked_cosine(&[1.0f32, f32::NAN], &[1.0f32, 2.0], "cos_nan").is_err());
    assert!(checked_cosine(&[0.0f32, 0.0], &[1.0f32, 2.0], "cos_zero").is_err());
}

#[test]
fn stqchk_phase1_reference_fixtures_parse_cleanly_on_cpu() {
    let (base_s, hid_s) = (default_stqchk_baseline_dir(), default_stqchk_hidden_dir());
    let base_dir = std::path::Path::new(&base_s);
    let hid_dir = std::path::Path::new(&hid_s);
    if base_dir.is_dir() && hid_dir.is_dir() {
        let prompts = load_stq_baseline_prompts(base_dir).expect("load baseline.json");
        assert_eq!(prompts.len(), 2);
        assert_eq!(
            (
                prompts[0].id.as_str(),
                prompts[0].prompt_tokens.len(),
                prompts[0].generated_tokens.len()
            ),
            ("p64", 64, 32)
        );
        assert_eq!(
            (
                prompts[1].id.as_str(),
                prompts[1].prompt_tokens.len(),
                prompts[1].generated_tokens.len()
            ),
            ("p256", 256, 32)
        );
        // Spot-check boundary-00 and boundary-48 rows load with finite BF16 values matching H=10240.
        let b0 = read_bf16_boundary_row(&hid_dir.join("boundary-00.bin"), 0, H).expect("read b0");
        let b48 =
            read_bf16_boundary_row(&hid_dir.join("boundary-48.bin"), 63, H).expect("read b48");
        assert_eq!(b0.len(), H);
        assert_eq!(b48.len(), H);
        assert!(b0.iter().all(|v| v.is_finite()));
        assert!(b48.iter().all(|v| v.is_finite()));
        assert!((checked_cosine(&b48, &b48, "self").unwrap() - 1.0).abs() < 1e-12);

        let (p64, plan) = require_stqchk_full_fixtures(hid_dir, base_dir, 4096, 4160, None)
            .expect("full fixtures");
        assert_eq!((p64.id.as_str(), plan.len()), ("p64", 2));
        assert_eq!((plan[0].0.id.as_str(), plan[0].1), ("p64", 32));
        assert_eq!((plan[1].0.id.as_str(), plan[1].1), ("p256", 32));
        // Reject missing boundaries or insufficient tmax/toks_cap before GPU copies.
        assert!(require_stqchk_full_fixtures(base_dir, base_dir, 4096, 4160, None).is_err());
        assert!(require_stqchk_full_fixtures(hid_dir, base_dir, 128, 4160, None).is_err());
        assert!(require_stqchk_full_fixtures(hid_dir, base_dir, 4096, 200, None).is_err());
    }

    // Mandatory --full fixture & floor validation.
    assert!((validate_stqchk_cos_thr(None).unwrap() - 0.999).abs() < 1e-12);
    assert!((validate_stqchk_cos_thr(Some("0.9995")).unwrap() - 0.9995).abs() < 1e-12);
    assert!(validate_stqchk_cos_thr(Some("0.99")).is_err());
    assert!(validate_stqchk_cos_thr(Some("NaN")).is_err());
    assert!(validate_stqchk_cos_thr(Some("1.01")).is_err());

    // MTP coverage helper: full coverage passes; shortened prefix or EOS mismatch fails.
    let plain = vec![10u32, 20, 100, 101, 102, 103];
    let mtp_ok = vec![10u32, 20, 100, 101, 102, 103, 104];
    let mtp_short = vec![10u32, 20, 100, 101];
    assert_eq!(
        verify_mtp_full_greedy_coverage("p", 2, 4, &plain, &mtp_ok, &[2, 2], &[]).unwrap(),
        4
    );
    assert!(verify_mtp_full_greedy_coverage("p", 2, 4, &plain, &mtp_short, &[2], &[]).is_err());
    // With EOS at index 4 (tok=102): exact length match required.
    let plain_eos = vec![10u32, 20, 100, 101, 102];
    let mtp_eos_ok = vec![10u32, 20, 100, 101, 102];
    let mtp_eos_extra = vec![10u32, 20, 100, 101, 102, 103];
    assert_eq!(
        verify_mtp_full_greedy_coverage("p", 2, 4, &plain_eos, &mtp_eos_ok, &[2, 1], &[102])
            .unwrap(),
        3
    );
    assert!(verify_mtp_full_greedy_coverage(
        "p",
        2,
        4,
        &plain_eos,
        &mtp_eos_extra,
        &[2, 2],
        &[102]
    )
    .is_err());
}

#[test]
fn pfprof_category_maps_all_prefill_operators() {
    assert_eq!(pfprof_category("G:k_stq_k6_mma_m32"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("A:k_stq_h128_pre"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("G:k_stq_egu_gu"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_egu_act"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_edn_rag"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_rtr_bf16_topk_m32"), "2_STQ_MoE");
    assert_eq!(
        pfprof_category("G:k_gdn_prefill_m32_fp32_r4"),
        "3_GDN_Prefill"
    );
    assert_eq!(pfprof_category("G:k_a8_g128_m"), "3_GDN_Prefill");
    assert_eq!(pfprof_category("A:k_attn_step_qsa"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("A:k_ix_topk3"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("X:k_ix_score"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("P:k_ple_spec1_unif"), "5_PLE");
    assert_eq!(pfprof_category("P:k_ple"), "5_PLE");
    assert_eq!(
        pfprof_category("G:k_hc2_nd_a8_mma16"),
        "6_HC2_MTP_Embed_Other"
    );
    assert_eq!(pfprof_category("G:k_hc2_nd_a8_pf"), "6_HC2_MTP_Embed_Other");
    assert_eq!(pfprof_category("X:k_a8_g128_m"), "6_HC2_MTP_Embed_Other");
    assert_eq!(pfprof_category("X:k_a8_mma_pf"), "6_HC2_MTP_Embed_Other");
    assert_eq!(pfprof_category("P:k_a8_mma_pf"), "5_PLE");
    assert_eq!(pfprof_category("G:k_a8_mma_pf"), "3_GDN_Prefill");
    assert_eq!(pfprof_category("A:k_attn_pf_dense"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("A:k_attn_pf_qsa_g"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("A:k_qsa_kvput_pf"), "4_QSA_Attn_Indexer");
    assert_eq!(pfprof_category("G:k_stq_k6_mma_pf"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("G:k_stq_k6_h128_pre"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("G:k_stq_k6_unpack_f16"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("G:k_stq_k6_gemm_f16"), "1_STQ_K6_Dense");
    assert_eq!(pfprof_category("G:k_stq_egu_mma_pf"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_moe_h128_pre_gu"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_moe_h128_pre_dn"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_egu_mma_h"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_stq_edn_mma_h"), "2_STQ_MoE");
    assert_eq!(pfprof_category("G:k_rtr_bf16_mma_pf"), "2_STQ_MoE");
}

#[test]
fn pfprof_chunk_kind_matches_qsa_sparse_boundary() {
    // Default topk=512: sparse iff (p + 1) / 4 > 512, i.e. p >= 2051.
    assert_eq!(pfprof_chunk_kind_with_topk(0, 256, true, 512), "dense");
    assert_eq!(pfprof_chunk_kind_with_topk(1792, 256, true, 512), "dense");
    assert_eq!(pfprof_chunk_kind_with_topk(2048, 3, true, 512), "dense");
    assert_eq!(pfprof_chunk_kind_with_topk(2048, 4, true, 512), "mixed");
    assert_eq!(pfprof_chunk_kind_with_topk(2048, 256, true, 512), "mixed");
    assert_eq!(pfprof_chunk_kind_with_topk(2051, 32, true, 512), "sparse");
    assert_eq!(pfprof_chunk_kind_with_topk(2304, 256, true, 512), "sparse");
    // Q38_QSA=0 forces every chunk dense regardless of position.
    assert_eq!(pfprof_chunk_kind_with_topk(4096, 256, false, 512), "dense");
    assert_eq!(pfprof_chunk_kind_with_topk(2048, 256, false, 512), "dense");
    // Custom Q38_QSA_TOPK=16: sparse iff p >= 67.
    assert_eq!(pfprof_chunk_kind_with_topk(64, 3, true, 16), "dense");
    assert_eq!(pfprof_chunk_kind_with_topk(64, 4, true, 16), "mixed");
    assert_eq!(pfprof_chunk_kind_with_topk(67, 16, true, 16), "sparse");
}

#[test]
fn pfprof_category_maps_wave3_qsa_kernels() {
    // ADR-0003 Wave 3 (exact names, plain and `_kb` copies, with and without a dispatch tag)
    assert_eq!(
        crate::qsa::wave3_msl::WAVE3_KERNELS,
        [
            "k_attn_step_qsa_gsk",
            "k_qsa_gsk_comb",
            "k_qsa_pf_tile_union",
            "k_attn_pf_qsa_union",
        ]
    );
    assert_eq!(
        pfprof_category("A:k_attn_step_qsa_gsk"),
        "4_QSA_Attn_Indexer"
    );
    assert_eq!(pfprof_category("A:k_qsa_gsk_comb"), "4_QSA_Attn_Indexer");
    assert_eq!(
        pfprof_category("A:k_qsa_pf_tile_union"),
        "4_QSA_Attn_Indexer"
    );
    assert_eq!(
        pfprof_category("A:k_attn_pf_qsa_union"),
        "4_QSA_Attn_Indexer"
    );
    assert_eq!(
        pfprof_category("A:k_attn_step_qsa_gsk_kb"),
        "4_QSA_Attn_Indexer"
    );
    assert_eq!(
        pfprof_category("A:k_attn_pf_qsa_union_kb"),
        "4_QSA_Attn_Indexer"
    );
    for n in crate::qsa::wave3_msl::WAVE3_KERNELS {
        assert_eq!(pfprof_category(n), "4_QSA_Attn_Indexer", "{n}");
        assert_eq!(
            pfprof_category(&format!("X:{n}")),
            "4_QSA_Attn_Indexer",
            "{n}"
        );
    }
}
