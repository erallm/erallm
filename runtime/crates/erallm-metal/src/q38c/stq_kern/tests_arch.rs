use super::*;
use crate::stq::{trellis_lut, unpack_tile, TENSOR_CORE_PERM};

#[test]
fn stq_kern_k6_gemv_cfgs_share_one_k_split() {
    // MTP == plain exactness needs the same per-token K chain at M = 1..3 (nks = nsg * tps / 8 equal).
    let nks: Vec<usize> = K6_GEMV_CFGS
        .iter()
        .map(|&(_, nsg, tps)| nsg * tps / 8)
        .collect();
    assert!(
        nks.iter().all(|&k| k == nks[0]),
        "K6 GEMV configs use different K-splits: {nks:?}"
    );
    assert!(
        K6_GEMV_CFGS.iter().all(|&(_, _, tps)| tps <= 4),
        "tps = 8 crashes the validation-instrumented AGX compile"
    );
    let sk_nks: Vec<usize> = K6_SK_CFGS
        .iter()
        .map(|&(_, nsg, tps)| nsg * tps / 8)
        .collect();
    assert!(
        sk_nks.iter().all(|&k| k == sk_nks[0]),
        "K6 SK configs use different K-splits: {sk_nks:?}"
    );
    assert!(K6_SK_CFGS.iter().all(|&(_, _, tps)| tps <= 4));
}

#[test]
fn stq_kern_k6_gemv_msl_structure() {
    let src = stq_msl();
    for &(m, nsg, tps) in &K6_GEMV_CFGS {
        let name = k6_gemv_name(m);
        assert!(kernel_names().contains(&name));
        let start = src.find(&format!("kernel void {name}(")).unwrap();
        let body = &src[start..start + src[start..].find("\n}\n").unwrap()];
        assert!(
            !body.contains("simdgroup_matrix"),
            "{name} must not use simdgroup_matrix"
        );
        assert!(!body.contains("& 1u) != 0u) {\n      return"), "{name}");
        assert!(body.contains("stq_unscaled_n<96u>"));
        assert!(body.contains("stq_h128_simd(xv * sv"));
        // 2 barriers inside K-chunk loop + (2*m - 1) in red epilogue = 2*m + 1
        assert_eq!(
            body.matches("threadgroup_barrier(mem_flags").count(),
            2 * m + 1,
            "{name} barrier count"
        );
        let nks = nsg * tps / 8;
        assert!((m * 512).max(nks * 128) * 4 <= 32 * 1024 && nsg * 32 <= 1024);
        assert_eq!(k6_gemv_threads(m), (nsg * 32) as u64);
    }
    for &(m, nsg, _tps) in &K6_SK_CFGS {
        let name = k6_sk_name(m);
        assert!(kernel_names().contains(&name));
        let start = src.find(&format!("kernel void {name}(")).unwrap();
        let body = &src[start..start + src[start..].find("\n}\n").unwrap()];
        assert!(!body.contains("simdgroup_matrix"));
        assert!(body.contains("stq_unscaled_n<96u>"));
        assert!(body.contains("stq_h128_simd(xv * sv"));
        assert_eq!(k6_sk_threads(m), (nsg * 32) as u64);
    }
    // Check k_stq_egu_gu, k_stq_egu_gu_m1, k_stq_egu_act, k_stq_edn_rag, and k_stq_edn_rag_m1 structure & hard guards
    let gu_start = src.find("kernel void k_stq_egu_gu(").unwrap();
    let gu_body = &src[gu_start..gu_start + src[gu_start..].find("\n}\n").unwrap()];
    assert!(gu_body.contains("z >= 8u) return;"));
    assert!(gu_body.contains("sm4[160]"));
    assert_eq!(gu_body.matches("threadgroup_barrier(mem_flags").count(), 3);
    let gu1_start = src.find("kernel void k_stq_egu_gu_m1(").unwrap();
    let gu1_body = &src[gu1_start..gu1_start + src[gu1_start..].find("\n}\n").unwrap()];
    assert!(gu1_body.contains("z >= 8u) return;"));
    assert!(gu1_body.contains("sm4[80]"));
    assert_eq!(gu1_body.matches("threadgroup_barrier(mem_flags").count(), 3);
    let act_start = src.find("kernel void k_stq_egu_act(").unwrap();
    let act_body = &src[act_start..act_start + src[act_start..].find("\n}\n").unwrap()];
    assert!(act_body.contains("if (sg >= task.count) return;"));
    assert_eq!(act_body.matches("threadgroup_barrier(mem_flags").count(), 0);
    let edn_start = src.find("kernel void k_stq_edn_rag(").unwrap();
    let edn_body = &src[edn_start..edn_start + src[edn_start..].find("\n}\n").unwrap()];
    assert!(edn_body.contains("sm4[160]"));
    assert_eq!(edn_body.matches("threadgroup_barrier(mem_flags").count(), 3);
    let edn1_start = src.find("kernel void k_stq_edn_rag_m1(").unwrap();
    let edn1_body = &src[edn1_start..edn1_start + src[edn1_start..].find("\n}\n").unwrap()];
    assert!(edn1_body.contains("sm4[80]"));
    assert!(edn1_body.contains("task.count != 1u"));
    assert_eq!(
        edn1_body.matches("threadgroup_barrier(mem_flags").count(),
        3
    );
}

#[test]
fn stq_kern_smat_fragment_mapping_matches_tensor_core_perm() {
    // Verify that for every Apple Silicon simdgroup_matrix lane (fm, fn),
    // group g = 4*fm + fn/2 maps its 4 pairs to W^T blocks (n_half = j>>1, k_half = j&1).
    for lane in 0..32usize {
        let qid = lane >> 2;
        let fm = (qid & 4) + ((lane >> 1) & 3);
        let fn_ = (qid & 2) * 2 + (lane & 1) * 2;
        let g = fm * 4 + (fn_ >> 1);
        let expected = [
            (fn_, fm),
            (fn_ + 1, fm),
            (fn_ + 8, fm),
            (fn_ + 9, fm),
            (fn_, fm + 8),
            (fn_ + 1, fm + 8),
            (fn_ + 8, fm + 8),
            (fn_ + 9, fm + 8),
        ];
        for (j, &(k_row, n_col)) in expected.iter().enumerate() {
            let perm = TENSOR_CORE_PERM[g * 8 + j] as usize;
            assert_eq!((perm / 16, perm % 16), (k_row, n_col), "lane={lane} j={j}");
        }
    }
}

#[test]
fn stq_kern_qwen4_35b_trap1_and_q4ples1_msl() {
    let cfg35 = crate::model_cfg::ModelCfg::qwen4_35b();
    let src = stq_msl_for(&cfg35);

    // Dual-arch STQ compile-time constants for Qwen4-35B-A3B.
    assert!(src.contains("STQ_D = 2048u;"));
    assert!(src.contains("STQ_I = 512u;"));
    assert!(src.contains("STQ_SH_I = 512u;"));
    assert!(src.contains("STQ_NUM_EXPERTS = 256u;"));
    assert!(src.contains("STQ_TOPK = 8u;"));
    assert!(src.contains("STQ_PLE_DIM = 2048u;"));
    assert!(src.contains("STQ_PLE_HDIM = 128u;"));

    // Trap #1: NE=256 uses 32 TGs (`done == 32u`), D/4=512u, and stq_topk_256 with ZERO `tid + 256u` read!
    assert!(
        src.contains("done == 32u"),
        "Trap #1: 35B router missing done == 32u"
    );
    assert!(
        src.contains("stq_topk_256"),
        "Trap #1: 35B router must use stq_topk_256"
    );
    assert!(
        src.contains("wr = W + r * 512u"),
        "Trap #1: 35B router missing D/4 = 512u stride"
    );
    assert!(
        !src.contains("done == 64u"),
        "Trap #1: 35B router still contains done == 64u deadlock"
    );
    assert!(
        !src.contains("tid + 256u"),
        "Trap #1: 35B router still contains OOB tid + 256u read"
    );

    // Ragged MoE indirect grid args for D=2048 (16 H128 blocks) / I=512 (4 H128 blocks).
    assert!(src.contains("ia_egu[0] = (n_clamped == 0u) ? 0u : 4u;"));
    assert!(src.contains("ia_egu[2] = (n_clamped == 0u) ? 0u : 8u;"));
    assert!(src.contains("ia_egu[4] = (n_clamped == 0u) ? 0u : 4u;"));
    assert!(src.contains("ia_edn[0] = (n_clamped == 0u) ? 0u : 16u;"));

    // PR-B k_ple_spec1_unif kernel: 0x7FFF mask, scalar register decode (no thread array alloca).
    assert!(src.contains("kernel void k_ple_spec1_unif("));
    assert!(src.contains("const float q0 = stq_ple_spec1_elem("));
    assert!(src.contains("const float q3 = stq_ple_spec1_elem("));
    assert!(
        !src.contains("const float q4 = stq_ple_spec1_elem("),
        "35B ple_head_dim=128 has epl=4"
    );
    assert!(src.contains("STQ_WINDOW_MASK = 0x7FFFu"));

    // Every expected kernel (38 base + 5 M1 + 9 M2 prefill + K6 GEMV m1..m3 + K6 SK m1..m3 + 7 Wave 2)
    // is present in BOTH 35B and 125B MSL.
    let src125 = stq_msl();
    assert_eq!(
        kernel_names().len(),
        52 + K6_GEMV_CFGS.len() + K6_SK_CFGS.len() + WAVE2_KERNELS.len()
    );
    for name in kernel_names() {
        let sig = format!("kernel void {name}(");
        assert!(src.contains(&sig), "35B STQ MSL missing {name}");
        assert!(src125.contains(&sig), "125B STQ MSL missing {name}");
    }
}

#[test]
fn stq_kern_moe_plan_qwen4_35b_ne256_k8() {
    // Pure CPU mirror of `k_stq_moe_plan` parameterized for Qwen4-35B-A3B: NE=256, TOPK=8, i_h128=4, d_h128=16.
    const NE35: usize = 256;
    const TOPK35: usize = 8;
    const MAX_TASKS35: usize = 64;
    const IH128_35: u32 = 4;
    const DH128_35: u32 = 16;

    let run_plan_35b =
        |eid: &[u32], ctl3: u32, cfg: [u32; 4]| -> (Vec<[u32; 4]>, [u32; 3], [u32; 3], u32) {
            let m_max = cfg[0].min(6);
            let m_ctl = if m_max == 0 {
                0
            } else if cfg[1] != 0 && ctl3 != 0 {
                ctl3.min(m_max)
            } else {
                m_max
            };
            let nslots = (m_ctl as usize) * TOPK35;
            let ne = (cfg[2] as usize).min(NE35);
            let mut s_eid = [0xFFFF_FFFFu32; 64];
            for tid in 0..nslots {
                let e = eid[tid];
                s_eid[tid] = if (e as usize) < ne { e } else { 0xFFFF_FFFF };
            }
            let mut nt = [0u32; NE35];
            for tid in 0..ne {
                let c = s_eid[..nslots].iter().filter(|&&e| e == tid as u32).count() as u32;
                nt[tid] = (c + 1) >> 1;
            }
            let mut tasks = vec![[0xDEAD_BEEFu32; 4]; MAX_TASKS35];
            let mut total = 0u32;
            for tid in 0..NE35 {
                let base = total;
                total += nt[tid];
                if nt[tid] > 0 {
                    let mut out_idx = base as usize;
                    let mut pair_cnt = 0u32;
                    let mut first_slot = 0u32;
                    for s in 0..nslots {
                        if s_eid[s] == tid as u32 {
                            if pair_cnt == 0 {
                                first_slot = s as u32;
                                pair_cnt = 1;
                            } else {
                                if out_idx < MAX_TASKS35 {
                                    tasks[out_idx] = [tid as u32, 2, first_slot, s as u32];
                                }
                                out_idx += 1;
                                pair_cnt = 0;
                            }
                        }
                    }
                    if pair_cnt == 1 && out_idx < MAX_TASKS35 {
                        tasks[out_idx] = [tid as u32, 1, first_slot, first_slot];
                    }
                }
            }
            let n_clamped = total.min(MAX_TASKS35 as u32);
            let ia_egu = [if n_clamped == 0 { 0 } else { IH128_35 }, n_clamped, 1];
            let ia_edn = [if n_clamped == 0 { 0 } else { DH128_35 }, n_clamped, 1];
            (tasks, ia_egu, ia_edn, n_clamped)
        };

    // 1. Empty w=0 -> 0 tasks, grid.x = 0.
    let (t0, eg0, ed0, n0) = run_plan_35b(&[0u32; 48], 0, [0, 0, 256, 0]);
    assert_eq!((n0, eg0, ed0), (0, [0, 0, 1], [0, 0, 1]));
    assert_eq!(t0[0][0], 0xDEAD_BEEF);

    // 2. w=1 with 8 identical slots on expert 7 -> 4 pairs (c=2), ia_egu=[4,4,1], ia_edn=[16,4,1].
    let (t1, eg1, ed1, n1) = run_plan_35b(&[7u32; 8], 0, [1, 0, 256, 0]);
    assert_eq!((n1, eg1, ed1), (4, [4, 4, 1], [16, 4, 1]));
    for i in 0..4 {
        assert_eq!(t1[i], [7, 2, (2 * i) as u32, (2 * i + 1) as u32]);
    }

    // 3. Invalid expert IDs (>= 256) skipped without aliasing.
    let inv = [256u32, 300, 511, u32::MAX, 255, 0, 255, 256];
    let (t_inv, eg_inv, ed_inv, n_inv) = run_plan_35b(&inv, 0, [1, 0, 256, 0]);
    assert_eq!((n_inv, eg_inv, ed_inv), (2, [4, 2, 1], [16, 2, 1]));
    assert_eq!(t_inv[0], [0, 1, 5, 5]);
    assert_eq!(t_inv[1], [255, 2, 4, 6]);

    // 4. w=6 with 48 distinct experts (0..48) -> 48 tasks, ia_egu=[4,48,1], ia_edn=[16,48,1].
    let d48: Vec<u32> = (0..48u32).map(|i| (i * 5) % 256).collect();
    let (t48, eg48, ed48, n48) = run_plan_35b(&d48, 0, [6, 0, 256, 0]);
    assert_eq!((n48, eg48, ed48), (48, [4, 48, 1], [16, 48, 1]));
    let mut seen = [false; 48];
    for i in 0..48 {
        assert_eq!(t48[i][1], 1);
        assert_eq!(t48[i][2], t48[i][3]);
        let sl = t48[i][2] as usize;
        assert!(!seen[sl]);
        seen[sl] = true;
        assert_eq!(t48[i][0], d48[sl]);
    }
    assert!(seen.iter().all(|&x| x));
}

#[test]
fn stq_m2_prefill_msl_emits_all_pf_kernels_and_guards() {
    for cfg in [
        crate::model_cfg::ModelCfg::qwen4_35b(),
        crate::model_cfg::ModelCfg::qwen38_125b(),
    ] {
        let src = stq_msl_for(&cfg);
        for kn in [
            "k_stq_h128_pre_pf",
            "k_stq_k6_mma_pf",
            "k_stq_moe_plan_pf",
            "k_stq_egu_mma_pf",
            "k_stq_egu_act_pf",
            "k_stq_edn_mma_pf",
            "k_rtr_bf16_mma_pf",
            "k_rtr_topk_pf",
            "k_a8_mma_pf",
        ] {
            assert!(
                src.contains(&format!("kernel void {kn}(")),
                "arch={}: missing {kn}",
                cfg.model_type
            );
        }
        assert!(src.contains("min(total, STQ_MOE_PF_MAX_TILES)"));
        assert!(src.contains("min(n_tasks_buf[0], STQ_MOE_PF_MAX_TILES)"));
    }
}
