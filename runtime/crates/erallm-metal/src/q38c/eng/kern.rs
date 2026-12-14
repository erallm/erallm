use super::*;

/// R51 S2: max indirect dispatch classes
pub const IA_N: usize = 64;
impl Kern {
    pub fn pso(&self, k: &str) -> &ComputePipelineState {
        &self.ps[k]
    }
    /// Bind PR-B RAM-resident `ours_unif_strict` trellis-w15 PLE table shards to GPU handles.
    pub fn bind_q4ples1(&mut self, dev: &Device, tbl: &ple::Q4Ples1Table) {
        self.q4ples1 = Some(Q4Ples1Gpu::from_table(dev, tbl));
    }
    /// R51 S2: class (x, y)'s index, registered on first use (base row written; usable from the next k_mact on)
    pub(super) fn ia_class(&self, x: u32, y: u32) -> usize {
        let mut r = self.iareg.lock().unwrap();
        if let Some(j) = r.iter().position(|&c| c == (x, y)) {
            return j;
        }
        assert!(r.len() < IA_N, "R51 S2: more than {IA_N} indirect classes");
        assert!(
            x >= 1 && x <= 65535 && y >= 1 && y <= 64,
            "R51 S2: indirect class ({x}, {y}) out of the k_mact caps"
        );
        let j = r.len();
        unsafe {
            let p = (self.ia.contents() as *mut u32).add(3 * j);
            *p = x;
            *p.add(1) = y;
            *p.add(2) = 1;
        }
        r.push((x, y));
        j
    }
    pub fn new(dev: &Device) -> Kern {
        let cfg = crate::model_cfg::global_cfg();
        let leg125 = cfg.is_125b_legacy();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&library_src(), &opts)
            .unwrap_or_else(|e| panic!("MSL: {e}"));
        let names = [
            "k_hc_norm",
            "k_hcdown",
            "k_bfdot",
            "k_hc_mid",
            "k_hcup",
            "k_hc_out",
            "k_gin",
            "k_gdn_step",
            "k_gdn_norm",
            "k_out6",
            "k_sum6",
            "k_hc_write",
            "k_rsh",
            "k_topk",
            "k_egu",
            "k_exp_act",
            "k_edn",
            "k_sdn",
            "k_moe_out",
            "k_ain",
            "k_attn_step",
            "k_embed",
            "k_ple_emb",
            "k_plekv",
            "k_ple",
            "k_ple_w2",
            "k_lm",
            "k_argmax",
            "k_hc_norm_inj",
            "k_hc_out2",
            "k_sum_write",
            "k_moe_write",
            "k_edn_sdn",
            "k_mtp_in",
            "k_fce",
            "k_fch",
            "k_mtp_fuse",
            "k_rtr_bf16",
            "k_fce_m2",
            "k_accept",
            "k_mtp_sel",
            "k_accept3",
            "k_mtp_sel3",
            "k_draft2",
            "k_acceptx",
            "k_mtp_selx",
            "k_draft2x",
            "k_pldx",
            "k_mtpdyn",
            "k_mact",
            "k_accept1",
            "k_draft_m1",
            "k_gdn_step_m2",
            "k_attn_step_m2",
            "k_rtr",
            "k_edn_sdn_a4",
            "k_attn_step_b",
            "k_attn_step_bb",
            "k_cp32",
            "k_ix_proj",
            "k_ix_post",
            "k_ix_post_pf",
            "k_ix_ring_pf",
            "k_ix_score",
            "k_ix_score_pf",
            "k_ix_topk",
            "k_ix_topk2",
            "k_ix_topk2_g",
            "k_ix_score_m",
            "k_attn_step_qsa",
            "k_attn_step_qsa_bm2",
            "k_ix_post_bm2",
            "k_qsa_kvput_pf",
            "k_attn_pf_dense",
            "k_attn_pf_qsa_g",
        ];
        let mut names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        for m in 4..=MMAX {
            names.push(format!("k_attn_step_m3o{m}"));
        }
        if crate::qsa::qsa_split() > 0 {
            names.push("k_attn_step_qsa_sk".into());
            names.push("k_qsa_comb".into());
        }
        if crate::qsa::topk3_on() {
            names.push("k_ix_topk3".into());
        }
        let gl = crate::qsa::qsa_g_list_for(cfg.qsa_qh, cfg.qsa_kvh);
        if !gl.is_empty() {
            names.push("k_qsa_kvput".into());
            for g in &gl {
                names.push(format!("k_attn_step_qsa_g{g}"));
            }
        }
        for m in 3..=MMAX {
            for k in [
                "k_attn_step",
                "k_hcdown",
                "k_hcup",
                "k_out6",
                "k_gin",
                "k_ain",
                "k_plekv",
                "k_rsh",
            ] {
                names.push(format!("{k}_m{m}"));
            }
        }
        // R77 BF16-router M-token kernels
        for m in 1..=MMAX {
            names.push(shgu_name(m));
            if m > 1 {
                names.push(format!("k_rtr_bf16_m{m}"));
            }
        }
        if kvb_mtp() {
            names.push("k_attn_step_kb".into());
            names.push("k_attn_step_b_kb".into());
            names.push("k_attn_step_qsa_kb".into());
            names.push("k_qsa_kvput_pf_kb".into());
            names.push("k_attn_pf_dense_kb".into());
            names.push("k_attn_pf_qsa_g_kb".into());
            if crate::qsa::qsa_split() > 0 {
                names.push("k_attn_step_qsa_sk_kb".into());
            }
            if !gl.is_empty() {
                names.push("k_qsa_kvput_kb".into());
                for g in &gl {
                    names.push(format!("k_attn_step_qsa_g{g}_kb"));
                }
            }
            for m in 2..=MMAX {
                names.push(format!("k_attn_step_m{m}_kb"));
            }
            for m in 4..=MMAX {
                names.push(format!("k_attn_step_m3o{m}_kb"));
            }
        }
        let mut names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        for k in DENSE {
            for (b, m) in [(8, 2), (4, 1), (4, 2)] {
                names.push(dname(k, b, m));
            }
        }
        names.push("k_gab".into());
        for m in 2..=mscr() {
            names.push(format!("k_gab_m{m}"));
        }
        if leg125 {
            names.push("k_egu_act_fused".into());
            names.push(crate::moe_frt::egu_cfg().name());
            names.push(crate::moe_frt::edn_cfg().name());
            names.push("k_frsum_act".into());
            names.push("k_frsum_act_m".into());
            names.push("k_rtr_topk_36tg".into());
            for m in 2..=mscr() {
                names.push(format!("k_rtr_topk_36tg_m{m}"));
            }
            if moe3_kernels() {
                names.push(crate::moe_frt::egu_f3_name(&crate::moe_frt::egu_f3_cfg()));
                names.push(crate::moe_frt::edn_f3_name(&crate::moe_frt::edn_f3_cfg()));
                if !crate::moe_frt::f3_fmt().is_s4d() {
                    names.extend(crate::moe_f3d::names());
                }
            }
            if crate::moe_frt::moe_mix().is_some() {
                names.extend(crate::moe_frt::mix_names());
            }
            if crate::moe_pe::pe_man().is_some() {
                names.extend(crate::moe_pe::names());
            }
            if crate::moe_bpu::bpu_on() {
                for mt in 1..=MMAX {
                    names.push(crate::moe_bpu::egu_cfg(mt).egu_name());
                    names.push(crate::moe_bpu::edn_cfg(mt).edn_name());
                }
            }
        }
        for m in (MMAX + 1..=bmax()).filter(|&m| m <= 8 || m == bmax()) {
            names.push(dname("k_hcdown", 8, m));
            names.push(dname("k_hcup", 8, m));
        }
        let mut ps: HashMap<String, ComputePipelineState> = names
            .iter()
            .map(|n| {
                (
                    n.clone(),
                    dev.new_compute_pipeline_state_with_function(
                        &lib.get_function(n, None)
                            .unwrap_or_else(|e| panic!("{n}: {e}")),
                    )
                    .unwrap(),
                )
            })
            .collect();
        // route A (Q38_DENSE3): FRT 3-bit kernels of every site shape + the K-slice partial sum
        if leg125 && std::env::var("Q38_DENSE3").is_ok() {
            let cf: Vec<crate::frt::Cfg> = FRT_SITES
                .iter()
                .map(|&(n, k)| crate::frt::cfg_for(k, n, 3))
                .chain(
                    FRT4_SITES
                        .iter()
                        .map(|&(n, k)| crate::frt::cfg_for(k, n, 4)),
                )
                .collect();
            // M = 2 (MTP verify): out_proj reads the K-sliced [slice][token][1024] layout -> the xm = 2 token-stride variants
            let cf: Vec<crate::frt::Cfg> = cf
                .iter()
                .cloned()
                .chain(
                    cf.iter()
                        .filter(|c| c.k == 6144 || c.k == 10240)
                        .flat_map(|c| (2..=MMAX).map(move |xm| crate::frt::Cfg { xm, ..*c })),
                )
                .collect();
            let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
            for c in &cf {
                src += &crate::frt::kernel(c);
            }
            src += &crate::frt::sum_kernel();
            // Q38_BPM=1: BP-SWAR-M kernels (M = 1 and MMAX) of the dense sites K = 2560 / 640 / 6144
            // UD variants: the default one, plus the other when an in-process A/B (Q38_AB_MODES) may switch at runtime
            let uds: &'static [bool] = if std::env::var("Q38_AB_MODES").is_ok() {
                &[true, false]
            } else if crate::bpm::ud_on() {
                &[true]
            } else {
                &[false]
            };
            let bc: Vec<crate::bpm::Bcfg> = if crate::bpm::bpm_on() {
                FRT_SITES
                    .iter()
                    .map(|&(n, k)| (n, k, 3))
                    .chain(FRT4_SITES.iter().map(|&(n, k)| (n, k, 4)))
                    .filter(|&(_, k, _)| k == 2560 || k == 640 || k == 6144)
                    .flat_map(|(n, k, p)| {
                        (1..=MMAX).flat_map(move |mt| {
                            [false, true].into_iter().flat_map(move |f| {
                                uds.iter()
                                    .map(move |&u| crate::bpm::cfg_u(k, n, p, mt, f, u))
                            })
                        })
                    })
                    .filter(|c| c.fits())
                    .collect()
            } else {
                vec![]
            };
            // both KS2 variants (runtime switch); drop the duplicates of the sites without a fold
            let bc: Vec<crate::bpm::Bcfg> = {
                let mut seen = std::collections::HashSet::new();
                bc.into_iter().filter(|c| seen.insert(c.name())).collect()
            };
            for c in &bc {
                src += &crate::bpm::kernel(c);
            }
            let l3 = dev
                .new_library_with_source(&src, &opts)
                .unwrap_or_else(|e| panic!("FRT MSL: {e}"));
            for n in cf
                .iter()
                .map(|c| c.name())
                .chain(bc.iter().map(|c| c.name()))
                .chain(["k_frsum".to_string()])
            {
                ps.insert(
                    n.clone(),
                    dev.new_compute_pipeline_state_with_function(
                        &l3.get_function(&n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        {
            // Q38_HC2M: + the M-token BP-SWAR HC kernels (125B legacy only)
            let hm = leg125 && crate::hc2m::hc2m_on();
            let src = crate::hc2::msl_for(cfg.d, cfg.hc_lr, cfg.eps)
                + &if hm {
                    crate::hc2m::msl(MMAX)
                } else {
                    String::new()
                };
            let lh = dev
                .new_library_with_source(&src, &opts)
                .unwrap_or_else(|e| panic!("HC2 MSL: {e}"));
            let mut hn: Vec<String> = [
                "k_hc2_nd_a8",
                "k_hc2_mo_a8",
                "k_hc2_nd_f4",
                "k_hc2_mo_f4",
                "k_hc2_nd_f3",
                "k_hc2_mo_f3",
            ]
            .map(String::from)
            .to_vec();
            if hm {
                for np in [3, 4] {
                    for mt in 1..=MMAX {
                        hn.push(crate::hc2m::nd_name(np, mt));
                        hn.push(crate::hc2m::mo_name(np, mt));
                    }
                }
            }
            for n in hn {
                let p = dev
                    .new_compute_pipeline_state_with_function(
                        &lh.get_function(&n, None)
                            .unwrap_or_else(|e| panic!("{n}: {e}")),
                    )
                    .unwrap();
                ps.insert(n, p);
            }
        }
        assert!(
            !a8_mma_on() || std::env::var("Q38_FUSE").map(|v| v != "0").unwrap_or(true),
            "Q38_A8_MMA needs the fused path (k_sdn of non-SEP layers is read raw)"
        );
        if leg125 && hc2a8m_on() {
            let lr = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_hc2_a8_sdn_m4.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("HC2A8M MSL: {e}"));
            for n in ["k_hc2_nd_a8_m4", "k_hc2_mo_a8_m4"] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lr.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        if hc2mma_on() {
            // Parameterized self-contained HC2 MMA8 (replaces untracked 2560-hardcoded q38_hc2_a8_mma8.metal).
            let lb = dev
                .new_library_with_source(
                    &crate::hc2m16::msl_mma8_for(cfg.d, cfg.hc_lr, cfg.eps),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("HC2 MMA8 MSL: {e}"));
            for n in [
                crate::hc2m16::ND8,
                crate::hc2m16::MO8,
                crate::hc2m16::ND1,
                crate::hc2m16::MO1,
            ] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
            if leg125 {
                let lb = dev
                    .new_library_with_source(
                        include_str!("../../../shaders/q38_hc2_a8_mma8_v2.metal"),
                        &opts,
                    )
                    .unwrap_or_else(|e| panic!("HC2 MMA8 v2 MSL: {e}"));
                for n in ["k_hc2_nd_a8_mma8_v2", "k_hc2_mo_a8_mma8_v2"] {
                    ps.insert(
                        n.to_string(),
                        dev.new_compute_pipeline_state_with_function(
                            &lb.get_function(n, None).unwrap(),
                        )
                        .unwrap(),
                    );
                }
            }
            if crate::hc2m16::on() && (mscr() > 8 || crate::prefill::prefill_m() > 8) {
                let lb = dev
                    .new_library_with_source(
                        &crate::hc2m16::msl_for(cfg.d, cfg.hc_lr, cfg.eps),
                        &opts,
                    )
                    .unwrap_or_else(|e| panic!("HC2 MMA16 MSL: {e}"));
                for n in [
                    crate::hc2m16::ND,
                    crate::hc2m16::MO,
                    crate::hc2m16::ND_PF,
                    crate::hc2m16::MO_PF,
                ] {
                    ps.insert(
                        n.to_string(),
                        dev.new_compute_pipeline_state_with_function(
                            &lb.get_function(n, None).unwrap(),
                        )
                        .unwrap(),
                    );
                }
            }
        }
        if leg125 && moe_mma4_on() {
            assert_eq!(
                ne(),
                288,
                "Q38_MOE_MMA4: the R45 kernels are built for 288 experts"
            );
            let lb = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_moe_4bit_mma8.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("MMA4 MSL: {e}"));
            for n in [
                "k_moe_mma4_plan",
                "k_moe_mma4_egu_act_b16",
                "k_moe_mma4_sact_m",
                "k_moe_mma4_edn_b16",
            ] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        if leg125 && hc2lean_on() {
            let lb = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_hc2_a8_b8_lean.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("HC2 lean MSL: {e}"));
            for n in ["k_hc2_nd_a8_b8_lean", "k_hc2_mo_a8_b8_lean"] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        if leg125 && bmoe_on() {
            assert_eq!(
                ne(),
                288,
                "Q38_BMOE: the R35 / R44 grouped kernels are built for 288 experts"
            );
            let lb = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_moe_grouped_q38c_b8.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("BMOE MSL: {e}"));
            for n in [
                "k_moe_q38c_group_plan",
                "k_moe_q38c_egu_b16",
                "k_moe_q38c_edn_b16",
            ] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
            let lb = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_moe_b8_bw450.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("BMOE bw450 MSL: {e}"));
            for n in [
                "k_moe_bw450_plan",
                "k_moe_bw450_egu_b16",
                "k_moe_bw450_edn_b16",
            ] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        if leg125 && (hc2b8_on() || bgdn_on()) {
            let lb = dev
                .new_library_with_source(
                    include_str!("../../../shaders/q38_batched_b8_gdn_hc2.metal"),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("B8 MSL: {e}"));
            for n in ["k_hc2_nd_a8_b8", "k_hc2_mo_a8_b8", "k_gdn_step_b8_fp32_r4"] {
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(
                        &lb.get_function(n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        if a8_mma_on() && leg125 {
            let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
            let cs = mma8_cfgs();
            for c in &cs {
                src += &crate::mma8::kernel(c);
            }
            let tks: Vec<crate::mma8::M8> = cs
                .iter()
                .filter(|c| rshtk_on() && crate::mma8::tk_tgs(c).is_some())
                .copied()
                .collect();
            if !tks.is_empty() {
                src += &crate::mma8::tk_helpers();
                for c in &tks {
                    src += &crate::mma8::kernel_tk(c);
                }
            }
            let lm = dev
                .new_library_with_source(&src, &opts)
                .unwrap_or_else(|e| panic!("MMA8 MSL: {e}"));
            for c in &cs {
                let n = c.name();
                ps.insert(
                    n.clone(),
                    dev.new_compute_pipeline_state_with_function(
                        &lm.get_function(&n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
            for c in &tks {
                let n = crate::mma8::tk_name(c);
                ps.insert(
                    n.clone(),
                    dev.new_compute_pipeline_state_with_function(
                        &lm.get_function(&n, None).unwrap(),
                    )
                    .unwrap(),
                );
            }
        }
        // Track 12 / Radar R8 GDN step variants (Q38_GDN): DV-tiled RPW rows per simdgroup, fp32 or fp16 + Weyl-dithered state
        if let Some((v, r1, r2)) = gdn_mode() {
            let lg = dev
                .new_library_with_source(
                    &(crate::gdnw::gdn_weyl_msl(
                        cfg.gdn_kh,
                        cfg.gdn_vh,
                        cfg.gdn_kd,
                        cfg.gdn_vd_head,
                        cfg.eps,
                    ) + &crate::gdnw::gdn_m3_msl(r2)
                        + &crate::gdnw::gdn_m3dc_msl(r2)
                        + &crate::gdnw::gdn_mxdc_all(r2, MMAX)
                        + &crate::gdnw::gdn_m1dc_msl(r1)
                        + &crate::gdnw::gdn_m2bz_msl(r2)
                        + &crate::gdnw::gdn_prefill_m32_msl()),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("GDNW MSL: {e}"));
            for n in [
                format!("k_gdn_step_{v}_r{r1}"),
                format!("k_gdn_step_m2_{v}_r{r2}"),
                format!("k_gdn_step_m3_fp32_r{r2}"),
                format!("k_gdn_step_m3dc_fp32_r{r2}"),
                format!("k_gdn_step_m1dc_fp32_r{r1}"),
                format!("k_gdn_step_m2bz_fp32_r{r2}"),
                "k_gdn_prefill_m32_fp32_r4".to_string(),
                "k_gdn_prefill_pf_fp32_r4".to_string(),
            ]
            .into_iter()
            .chain((4..=MMAX).map(|mc| format!("k_gdn_step_mx{mc}dc_fp32_r{r2}")))
            {
                ps.insert(
                    n.clone(),
                    dev.new_compute_pipeline_state_with_function(
                        &lg.get_function(&n, None)
                            .unwrap_or_else(|e| panic!("{n}: {e}")),
                    )
                    .unwrap(),
                );
            }
        }
        // trellis-w15 STQ Metal 3.2 kernel library (compiled for STQ checkpoints, BF16 PLE, or PLU1 RAM-resident PLE)
        if stq_on() || ple_bf16() || q4ples1() {
            let ls = dev
                .new_library_with_source(&crate::stq_kern::stq_msl_for(cfg), &opts)
                .unwrap_or_else(|e| panic!("STQ MSL: {e}"));
            for n in crate::stq_kern::kernel_names() {
                let f = ls
                    .get_function(&n, None)
                    .unwrap_or_else(|e| panic!("STQ fn {n}: {e}"));
                ps.insert(n, dev.new_compute_pipeline_state_with_function(&f).unwrap());
            }
        }
        // Raw BF16 dense projections (Recipe B trunk / rest_nonexp): small library, always compiled.
        {
            let lb = dev
                .new_library_with_source(&super::bf16d::bf16d_msl(), &opts)
                .unwrap_or_else(|e| panic!("BF16D MSL: {e}"));
            for n in super::bf16d::bf16d_kernel_names() {
                let f = lb
                    .get_function(n, None)
                    .unwrap_or_else(|e| panic!("BF16D fn {n}: {e}"));
                ps.insert(
                    n.to_string(),
                    dev.new_compute_pipeline_state_with_function(&f).unwrap(),
                );
            }
        }
        for (n, p) in &ps {
            if p.max_total_threads_per_threadgroup() < 1024 {
                eprintln!(
                    "note: {n} max threads/TG {}",
                    p.max_total_threads_per_threadgroup()
                );
            }
        }
        let bfold = if leg125 && crate::bpm::bpm_on() {
            let sh = MTLResourceOptions::StorageModeShared;
            let z = vec![0u32; 4096];
            Some((
                dev.new_buffer((4 * 2 * MMAX * cfg.mix_proj_max()) as u64, sh),
                dev.new_buffer_with_data(z.as_ptr() as *const _, 4 * 4096, sh),
            ))
        } else {
            None
        };
        Kern {
            ps,
            bfold,
            fuse: std::env::var("Q38_FUSE").map(|v| v != "0").unwrap_or(true),
            skip: std::env::var("Q38_SKIP")
                .map(|v| v.split(',').map(String::from).collect())
                .unwrap_or_default(),
            mega: None,
            split_m: {
                CONC.store(
                    std::env::var("Q38_CONC").map(|v| v != "0").unwrap_or(false),
                    std::sync::atomic::Ordering::Relaxed,
                );
                std::env::var("Q38_SPLIT_M").is_ok()
            },
            m2grid: std::env::var("Q38_M2_GRID")
                .map(|v| v.parse().unwrap())
                .unwrap_or(80),
            g4: std::env::var("Q38_G4")
                .map(|v| v.parse().unwrap())
                .unwrap_or(80),
            egu_act: std::env::var("Q38_EGU_ACT")
                .map(|v| v != "0")
                .unwrap_or(true),
            rtr_topk: std::env::var("Q38_RTR_TOPK")
                .map(|v| v != "0")
                .unwrap_or(true),
            hc2: hc2_on(),
            gdn: gdn_mode(),
            pcnt: crate::moe_frt::moe_planes().map(|p| {
                dev.new_buffer_with_data(
                    p.as_ptr() as *const _,
                    40,
                    MTLResourceOptions::StorageModeShared,
                )
            }),
            q4ples1: None,
            ia: {
                let b = dev.new_buffer(
                    (12 * IA_N * (MMAX + 2)) as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                unsafe {
                    std::ptr::write_bytes(b.contents() as *mut u8, 0, 12 * IA_N * (MMAX + 2));
                }
                b
            },
            iareg: std::sync::Mutex::new(vec![]),
        }
    }
}
