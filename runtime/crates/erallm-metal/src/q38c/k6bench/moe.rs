use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn bench_ragged_moe(
    arch: &str,
    cfg: &ModelCfg,
    reps: usize,
    variants_on: bool,
    dev: &Device,
    q: &CommandQueue,
    lib: &Library,
    pool: &Buffer,
    pool_bytes: usize,
    xb: &Buffer,
    rnd: &mut impl FnMut() -> u64,
) {
    let sh = MTLResourceOptions::StorageModeShared;
    let pso_try =
        |n: &str| dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap());
    let pso = |n: &str| pso_try(n).unwrap();
    let rd = |b: &Buffer, n: usize| -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
    };
    // ---- Ragged MoE `egu` microbench (realistic 80% N=64 + 20% N=80 mix, M=1 all C=1 & M=3 mixed C=1/2) ----
    println!(
        "\nk6bench EGU ragged MoE (arch={arch}, D={}, I={}, NE={}, TOPK={}, 80% N=64 + 20% N=80):",
        cfg.d, cfg.inter, cfg.ne, cfg.topk
    );
    let gu_tiles = (cfg.d / 16) * (cfg.inter / 16);
    // Pack up to cfg.ne experts inside the 1 GiB pool (35B NE=256 ~280 MB; 125B NE=512 ~880 MB -> fits in 1 GiB!).
    let mut metas: Vec<StqExpertMeta> = Vec::with_capacity(cfg.ne);
    let mut u16_off = 0u64;
    for e in 0..cfg.ne {
        let rate_n: u16 = if e % 5 == 0 { 80 } else { 64 };
        let need_u16 = (2 * gu_tiles * rate_n as usize) as u64;
        // Wrap cleanly if pool exhausted (should not happen for 125B/35B: max ~880 MB < 1 GiB)
        if (u16_off + need_u16) * 2 > pool_bytes as u64 {
            u16_off = 0;
        }
        metas.push(StqExpertMeta {
            rate_n,
            group_idx: 0,
            local_e: e as u16,
            _pad: 0,
            trellis_u16_off: u16_off,
            suh_off: (e * 2 * cfg.d) as u64,
            svh_off: (e * 2 * cfg.inter) as u64,
        });
        u16_off += need_u16;
    }
    let su_gu: Vec<u16> = (0..cfg.ne * 2 * cfg.d)
        .map(|_| crate::stq::f32_to_f16(0.75 + (rnd() % 1000) as f32 / 2000.0))
        .collect();
    let sv_gu: Vec<u16> = (0..cfg.ne * 2 * cfg.inter)
        .map(|_| crate::stq::f32_to_f16(0.75 + (rnd() % 1000) as f32 / 2000.0))
        .collect();
    let su_gu_b =
        dev.new_buffer_with_data(su_gu.as_ptr() as *const _, (2 * su_gu.len()) as u64, sh);
    let sv_gu_b =
        dev.new_buffer_with_data(sv_gu.as_ptr() as *const _, (2 * sv_gu.len()) as u64, sh);
    let em_b = dev.new_buffer_with_data(
        metas.as_ptr() as *const _,
        std::mem::size_of_val(metas.as_slice()) as u64,
        sh,
    );
    let metas_dn: Vec<StqExpertMeta> = metas
        .iter()
        .map(|m| StqExpertMeta {
            suh_off: m.svh_off,
            svh_off: m.suh_off,
            ..*m
        })
        .collect();
    let em_dn_b = dev.new_buffer_with_data(
        metas_dn.as_ptr() as *const _,
        std::mem::size_of_val(metas_dn.as_slice()) as u64,
        sh,
    );
    let gu_buf = dev.new_buffer(
        (4 * 6 * cfg.topk * 2 * STQ_EGU_GU_SK * cfg.inter) as u64,
        sh,
    );
    let act_ref_b = dev.new_buffer((4 * 6 * cfg.topk * cfg.inter) as u64, sh);
    let act_got_b = dev.new_buffer((4 * 6 * cfg.topk * cfg.inter) as u64, sh);
    let pd_ref_b = dev.new_buffer((4 * 6 * (cfg.topk + 1) * cfg.d) as u64, sh);
    let pd_got_b = dev.new_buffer((4 * 6 * (cfg.topk + 1) * cfg.d) as u64, sh);
    let eid_b = dev.new_buffer((4 * 6 * cfg.topk) as u64, sh);
    let ctl_b = dev.new_buffer(64, sh);
    let tasks_b = dev.new_buffer((16 * crate::stq_kern::STQ_MOE_PREFILL_MAX_TASKS) as u64, sh);
    let ia_egu_b = dev.new_buffer(32, sh);
    let ia_edn_b = dev.new_buffer(16, sh);
    let ntasks_b = dev.new_buffer(16, sh);

    let p_plan = pso("k_stq_moe_plan");
    let p_rag = pso("k_stq_egu_rag");
    let p_act = pso("k_stq_egu_act");
    let p_edn = pso("k_stq_edn_rag");
    let p_edn_m1 = pso("k_stq_edn_rag_m1");
    let mut egu_cands: Vec<(String, ComputePipelineState, u64)> = vec![
        (
            "k_stq_egu_gu [PROD]".into(),
            pso("k_stq_egu_gu"),
            STQ_EGU_GU_THREADS,
        ),
        (
            "k_stq_egu_gu_m1".into(),
            pso("k_stq_egu_gu_m1"),
            STQ_EGU_GU_THREADS,
        ),
    ];
    if variants_on {
        for nks in [1usize, 2, 4] {
            if nks != STQ_EGU_GU_NKS {
                let vn = format!("k_egu_gu_nks{nks}");
                if let Ok(p) = pso_try(&vn) {
                    let thr = (4 * nks * 32) as u64;
                    if p.max_total_threads_per_threadgroup() >= thr {
                        egu_cands.push((vn, p, thr));
                    }
                }
            }
        }
    }

    // Two realistic routing regimes: M=1 (TOPK distinct experts, all C=1) and M=3 (~40% expert overlap -> mixed C=1 & C=2)
    let egu_reps = reps.min(48);
    let n_sets = 8usize;
    for &(m_mode, lbl) in &[(1usize, "M=1 (C=1)"), (3usize, "M=3 (mixed C=1/2)")] {
        // Pre-generate `n_sets` disjoint expert sets so successive reps touch different regions of the pool
        let mut eid_sets: Vec<Vec<u32>> = Vec::with_capacity(n_sets);
        for si in 0..n_sets {
            let mut v = Vec::with_capacity(m_mode * cfg.topk);
            let base_e = (si * 53) % cfg.ne;
            if m_mode == 1 {
                for k in 0..cfg.topk {
                    v.push(((base_e + k * 7) % cfg.ne) as u32);
                }
            } else {
                // tok0: topk distinct; tok1 shares first 40% with tok0; tok2 shares 30% with tok0 and 20% with tok1
                let shared1 = cfg.topk * 2 / 5;
                let shared2 = cfg.topk * 3 / 10;
                for k in 0..cfg.topk {
                    v.push(((base_e + k * 7) % cfg.ne) as u32);
                }
                for k in 0..shared1 {
                    v.push(v[k]);
                }
                for k in shared1..cfg.topk {
                    v.push(((base_e + 101 + k * 7) % cfg.ne) as u32);
                }
                for k in 0..shared2 {
                    v.push(v[k]);
                }
                for k in shared2..cfg.topk {
                    v.push(((base_e + 211 + k * 7) % cfg.ne) as u32);
                }
            }
            eid_sets.push(v);
        }
        // Build plan for set 0 and run legacy k_stq_egu_rag for reference + timing across rotating sets
        let plan_set = |set_idx: usize| -> usize {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    eid_sets[set_idx].as_ptr(),
                    eid_b.contents() as *mut u32,
                    eid_sets[set_idx].len(),
                );
            }
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&p_plan);
            for (i, b) in [&eid_b, &ctl_b, &tasks_b, &ia_egu_b, &ia_edn_b, &ntasks_b]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_p = [m_mode as u32, 0u32, cfg.ne as u32, 0u32];
            e.set_bytes(6, 16, cfg_p.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(cfg.ne as u64, 1, 1));
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe { *(ntasks_b.contents() as *const u32) as usize }
        };
        let nt0 = plan_set(0);
        // Compute unique expert bytes for set 0
        let mut uniq: Vec<u32> = eid_sets[0].clone();
        uniq.sort_unstable();
        uniq.dedup();
        let egu_bytes: usize = uniq
            .iter()
            .map(|&e| 2 * gu_tiles * metas[e as usize].rate_n as usize * 2)
            .sum();
        // Legacy reference on set 0
        {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&p_rag);
            for (i, b) in [
                pool, &su_gu_b, &sv_gu_b, &em_b, xb, &act_ref_b, &tasks_b, &ntasks_b,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.dispatch_thread_groups_indirect(&ia_egu_b, 16, MTLSize::new(STQ_EGU_THREADS, 1, 1));
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let act_ref = rd(&act_ref_b, m_mode * cfg.topk * cfg.inter);
        // Time legacy k_stq_egu_rag across rotating sets
        let t_rag = {
            let mut tot = 0.0f64;
            for r in 0..egu_reps {
                let _ = plan_set(r % n_sets);
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&p_rag);
                for (i, b) in [
                    pool, &su_gu_b, &sv_gu_b, &em_b, xb, &act_got_b, &tasks_b, &ntasks_b,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.dispatch_thread_groups_indirect(
                    &ia_egu_b,
                    16,
                    MTLSize::new(STQ_EGU_THREADS, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                tot += gpu_us(cb);
            }
            tot / egu_reps as f64
        };
        println!(
            "  {:<18} uniq={:2} tasks={:2} ({:5.2} MB) {:<22} {:7.2} us/call ({:5.1} GB/s)  ref",
            lbl,
            uniq.len(),
            nt0,
            egu_bytes as f64 / 1e6,
            "k_stq_egu_rag (legacy)",
            t_rag,
            egu_bytes as f64 / t_rag / 1e3
        );

        for (name, pgu, thr) in &egu_cands {
            if name.contains("_m1") && m_mode != 1 {
                continue;
            }
            let _ = plan_set(0);
            {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(pgu);
                for (i, b) in [pool, &su_gu_b, &em_b, xb, &gu_buf, &tasks_b, &ntasks_b]
                    .iter()
                    .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.dispatch_thread_groups_indirect(&ia_egu_b, 0, MTLSize::new(*thr, 1, 1));
                e.set_compute_pipeline_state(&p_act);
                for (i, b) in [&sv_gu_b, &em_b, &gu_buf, &act_got_b, &tasks_b, &ntasks_b]
                    .iter()
                    .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.dispatch_thread_groups_indirect(
                    &ia_egu_b,
                    16,
                    MTLSize::new(STQ_EGU_ACT_THREADS, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let act_got = rd(&act_got_b, m_mode * cfg.topk * cfg.inter);
            let re = rel_l2(&act_got, &act_ref);
            assert!(
                act_got.iter().all(|v| v.is_finite()) && re < 1e-4,
                "{name} {lbl}: rel {re:.3e} vs k_stq_egu_rag"
            );
            let t_split = {
                let mut tot = 0.0f64;
                for r in 0..egu_reps {
                    let _ = plan_set(r % n_sets);
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(pgu);
                    for (i, b) in [pool, &su_gu_b, &em_b, xb, &gu_buf, &tasks_b, &ntasks_b]
                        .iter()
                        .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), 0);
                    }
                    e.dispatch_thread_groups_indirect(&ia_egu_b, 0, MTLSize::new(*thr, 1, 1));
                    e.set_compute_pipeline_state(&p_act);
                    for (i, b) in [&sv_gu_b, &em_b, &gu_buf, &act_got_b, &tasks_b, &ntasks_b]
                        .iter()
                        .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), 0);
                    }
                    e.dispatch_thread_groups_indirect(
                        &ia_egu_b,
                        16,
                        MTLSize::new(STQ_EGU_ACT_THREADS, 1, 1),
                    );
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    tot += gpu_us(cb);
                }
                tot / egu_reps as f64
            };
            println!("  {:<18} uniq={:2} tasks={:2} ({:5.2} MB) {:<22} {:7.2} us/call ({:5.1} GB/s)  rel={:.2e}", lbl, uniq.len(), nt0, egu_bytes as f64 / 1e6, name, t_split, egu_bytes as f64 / t_split / 1e3, re);
        }

        // EDN ragged MoE down_proj (half the bytes of EGU): k_stq_edn_rag and k_stq_edn_rag_m1
        let edn_bytes = egu_bytes / 2;
        let _ = plan_set(0);
        {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&p_edn);
            for (i, b) in [
                pool, &sv_gu_b, &su_gu_b, &em_dn_b, &act_ref_b, &pd_ref_b, &tasks_b, &ntasks_b,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.dispatch_thread_groups_indirect(&ia_edn_b, 0, MTLSize::new(STQ_EDN_THREADS, 1, 1));
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let pd_ref = rd(&pd_ref_b, m_mode * (cfg.topk + 1) * cfg.d);
        assert!(
            pd_ref.iter().all(|v| v.is_finite()),
            "k_stq_edn_rag {lbl}: non-finite output"
        );
        let t_edn = {
            let mut tot = 0.0f64;
            for r in 0..egu_reps {
                let _ = plan_set(r % n_sets);
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&p_edn);
                for (i, b) in [
                    pool, &sv_gu_b, &su_gu_b, &em_dn_b, &act_ref_b, &pd_got_b, &tasks_b, &ntasks_b,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.dispatch_thread_groups_indirect(
                    &ia_edn_b,
                    0,
                    MTLSize::new(STQ_EDN_THREADS, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                tot += gpu_us(cb);
            }
            tot / egu_reps as f64
        };
        println!(
            "  {:<18} uniq={:2} tasks={:2} ({:5.2} MB) {:<22} {:7.2} us/call ({:5.1} GB/s)  edn",
            lbl,
            uniq.len(),
            nt0,
            edn_bytes as f64 / 1e6,
            "k_stq_edn_rag [PROD]",
            t_edn,
            edn_bytes as f64 / t_edn / 1e3
        );
        if m_mode == 1 {
            let _ = plan_set(0);
            {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&p_edn_m1);
                for (i, b) in [
                    pool, &sv_gu_b, &su_gu_b, &em_dn_b, &act_ref_b, &pd_got_b, &tasks_b, &ntasks_b,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.dispatch_thread_groups_indirect(
                    &ia_edn_b,
                    0,
                    MTLSize::new(STQ_EDN_THREADS, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let pd_m1 = rd(&pd_got_b, m_mode * (cfg.topk + 1) * cfg.d);
            let mut n_diff = 0usize;
            for k in 0..cfg.topk {
                let s0 = k * cfg.d;
                for i in s0..s0 + cfg.d {
                    if pd_m1[i].to_bits() != pd_ref[i].to_bits() {
                        n_diff += 1;
                    }
                }
            }
            assert_eq!(
                n_diff, 0,
                "k_stq_edn_rag_m1 vs k_stq_edn_rag M=1 bitwise mismatch ({n_diff} elems)"
            );
            let t_edn_m1 = {
                let mut tot = 0.0f64;
                for r in 0..egu_reps {
                    let _ = plan_set(r % n_sets);
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(&p_edn_m1);
                    for (i, b) in [
                        pool, &sv_gu_b, &su_gu_b, &em_dn_b, &act_ref_b, &pd_got_b, &tasks_b,
                        &ntasks_b,
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), 0);
                    }
                    e.dispatch_thread_groups_indirect(
                        &ia_edn_b,
                        0,
                        MTLSize::new(STQ_EDN_THREADS, 1, 1),
                    );
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    tot += gpu_us(cb);
                }
                tot / egu_reps as f64
            };
            println!("  {:<18} uniq={:2} tasks={:2} ({:5.2} MB) {:<22} {:7.2} us/call ({:5.1} GB/s)  bitwise==edn", lbl, uniq.len(), nt0, edn_bytes as f64 / 1e6, "k_stq_edn_rag_m1", t_edn_m1, edn_bytes as f64 / t_edn_m1 / 1e3);
        }
    }
}
