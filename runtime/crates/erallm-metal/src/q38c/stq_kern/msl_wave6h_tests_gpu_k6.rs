//! Live M4 Max Metal GPU 0-ULP parity tests for Wave 6J-2 K6 shared-expert and Split-K residual kernels
//! (split from `msl_wave6h_tests_gpu.rs` to stay well under the 800-line file cap):
//! - Co-scheduled `k_stq_k6_shgu_sk_w6h_m{1,2,3,6}` (`cfg.w = 1` parallel `rtr_topk`) + `k_stq_k6_shdn_sk4_w6h_m*`
//!   + `k_moe_write_w6h(shdn_fused = 1)` vs baseline + masked `ctl[3] = 1` sentinels.
//! - Co-scheduled `k_stq_edn_rag_w6h_m1` (`cfg_sh.y = 1` shared down on `tg.y in {0, 1}`) vs standalone `shdn_sk4`.
//! - Fused `k_stq_k6_red_hc_write_w6h` vs `k_stq_k6_red_h128` + `k_stq_hc_write` (`M = 1, 2, 3, 6` + masked `ctl[3] = 1`).
use super::super::{check_eq_u32, mk_buf, Rng};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::wave6h_cfg::shgu_split_k;
use crate::stq_kern::{k6_gemv_name, k6_sk_name, k6_split_k};
use metal::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_shdn_fused_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    base_lib: &Library,
    w4_lib: &Library,
    w6h_lib: &Library,
    b_x: &Buffer,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    let (d, sh_i, topk, ne) = (cfg.d, cfg.sh_inter, cfg.topk, cfg.ne);
    let nblk = sh_i / 128;
    let sk = shgu_split_k(d, sh_i);
    let w_gu_len = (d / 16) * (sh_i / 16) * 48;
    let w_dn_len = (sh_i / 16) * (d / 16) * 48;
    let mk_u32 = |n: usize, r: &mut Rng| (0..n).map(|_| r.next_u32()).collect::<Vec<_>>();
    let mk_h = |n: usize, r: &mut Rng| {
        (0..n)
            .map(|_| ((r.next_u32() & 0x03FF) | 0x3800) as u16)
            .collect::<Vec<_>>()
    };
    let b_wg = mk_buf(dev, &mk_u32(w_gu_len, rng));
    let b_wu = mk_buf(dev, &mk_u32(w_gu_len, rng));
    let b_wd = mk_buf(dev, &mk_u32(w_dn_len, rng));
    let b_sug = mk_buf(dev, &mk_h(d, rng));
    let b_suu = mk_buf(dev, &mk_h(d, rng));
    let b_svg = mk_buf(dev, &mk_h(sh_i, rng));
    let b_svu = mk_buf(dev, &mk_h(sh_i, rng));
    let b_sud = mk_buf(dev, &mk_h(sh_i, rng));
    let b_svd = mk_buf(dev, &mk_h(d, rng));

    let pso = |lib: &Library, name: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
            .unwrap()
    };
    let ps_red = pso(base_lib, "k_stq_k6_red_h128");
    let ps_sact = pso(base_lib, "k_stq_sact");
    let ps_topk = pso(w6h_lib, "k_rtr_topk_w6h");
    let b_part = dev.new_buffer(
        (2 * 6 * sk * sh_i * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_part_ref = dev.new_buffer(
        (sk * 6 * sh_i * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_rs = dev.new_buffer(
        (6 * 2 * sh_i * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let rtr_scores: Vec<f32> = (0..6 * ne)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) * 4.0 - 2.0)
        .collect();
    let b_rtr_rs = mk_buf(dev, &rtr_scores);
    let b_eid0 = dev.new_buffer((6 * topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ew0 = dev.new_buffer((6 * topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_eid1 = dev.new_buffer((6 * topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ew1 = dev.new_buffer((6 * topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_sact = dev.new_buffer((6 * sh_i * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_sh_part = dev.new_buffer(
        (4 * 6 * d * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let valid_eid: Vec<u32> = (0..6 * topk).map(|i| (i % ne) as u32).collect();
    let b_valid_eid = mk_buf(dev, &valid_eid);
    let ew_v = vec![1.0 / topk as f32; 6 * topk];
    let sgw_v = mk_h(d, rng);
    let inj_v = vec![0.75f32; 6 * 4];
    let b_ew = mk_buf(dev, &ew_v);
    let b_sgw = mk_buf(dev, &sgw_v);
    let b_inj = mk_buf(dev, &inj_v);
    let ps_mw = pso(w6h_lib, "k_moe_write_w6h");

    for mt in [1usize, 2, 3, 6] {
        let pds = topk + 1;
        let init_pd: Vec<f32> = (0..mt * pds * d)
            .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
            .collect();
        let init_h: Vec<f32> = (0..mt * 4 * d)
            .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
            .collect();
        let b_pd0 = mk_buf(dev, &init_pd);
        let b_h0 = mk_buf(dev, &init_h);
        let b_h1 = mk_buf(dev, &init_h);
        let ps_shgu = pso(w6h_lib, &format!("k_stq_k6_shgu_sk_w6h_m{mt}"));
        let ps_shdn = pso(w6h_lib, &format!("k_stq_k6_shdn_sk4_w6h_m{mt}"));
        let lib_m = if mt <= 3 { base_lib } else { w4_lib };
        let ps_sk_ref = pso(lib_m, &k6_sk_name(mt));
        let ps_gemv = pso(lib_m, &k6_gemv_name(mt));

        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        // Standalone k_rtr_topk_w6h reference for co-scheduled shgu_sk + rtr_topk (cfg.w = 1)
        let cfg_rtr = [ne as u32, 0u32, mt as u32, 0u32];
        enc.set_compute_pipeline_state(&ps_topk);
        for (i, b) in [&b_rtr_rs, &b_eid0, &b_ew0, b_ctl].iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_bytes(4, 16, cfg_rtr.as_ptr() as *const _);
        enc.dispatch_thread_groups(MTLSize::new(mt as u64, 1, 1), MTLSize::new(256, 1, 1));

        // Co-scheduled shgu_sk + rtr_topk (`cfg.w = 1`, grid = mt + 2 * nblk * sk)
        enc.set_compute_pipeline_state(&ps_shgu);
        for (i, b) in [
            &b_wg, &b_sug, &b_wu, &b_suu, b_x, &b_part, b_ctl, &b_rtr_rs, &b_eid1, &b_ew1,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let cfg_sk = [sk as u32, 0u32, nblk as u32, 1u32];
        enc.set_bytes(10, 16, cfg_sk.as_ptr() as *const _);
        enc.set_bytes(11, 16, cfg_rtr.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new((mt + 2 * nblk * sk) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );

        // Independent reference (zero shared buffers with shgu_sk):
        // baseline k_stq_k6_sk_m* -> k_stq_k6_red_h128 -> k_stq_sact -> k_stq_k6_gemv_m* -> k_moe_write_w6h(shdn_fused=0)
        let rs_st = (2 * sh_i) as u32;
        for (w_b, su_b, sv_b, col_off) in [
            (&b_wg, &b_sug, &b_svg, 0u32),
            (&b_wu, &b_suu, &b_svu, sh_i as u32),
        ] {
            enc.set_compute_pipeline_state(&ps_sk_ref);
            enc.set_buffer(0, Some(w_b), 0);
            enc.set_buffer(1, Some(b_x), 0);
            enc.set_buffer(2, Some(su_b), 0);
            enc.set_buffer(3, Some(&b_part_ref), 0);
            let sdims = [(d / 16) as u32, (sh_i / 16) as u32, mt as u32, sk as u32];
            let sopts = [0u32, 0u32, d as u32, 0u32];
            enc.set_bytes(4, 16, sdims.as_ptr() as *const _);
            enc.set_bytes(5, 16, sopts.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(nblk as u64, sk as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.set_compute_pipeline_state(&ps_red);
            enc.set_buffer(0, Some(&b_part_ref), 0);
            enc.set_buffer(1, Some(sv_b), 0);
            enc.set_buffer(2, Some(&b_rs), 0);
            let rdims = [sh_i as u32, mt as u32, sk as u32, rs_st];
            let ropts = [col_off, 1u32, 0u32, 0u32];
            enc.set_bytes(3, 16, rdims.as_ptr() as *const _);
            enc.set_bytes(4, 16, ropts.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(nblk as u64, mt as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        }
        enc.set_compute_pipeline_state(&ps_sact);
        enc.set_buffer(0, Some(&b_rs), 0);
        enc.set_buffer(1, Some(&b_sact), 0);
        enc.set_bytes(2, 4, &rs_st as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.sact_tgs() as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(&ps_gemv);
        enc.set_buffer(0, Some(&b_wd), 0);
        enc.set_buffer(1, Some(&b_sact), 0);
        enc.set_buffer(2, Some(&b_sud), 0);
        enc.set_buffer(3, Some(&b_svd), 0);
        enc.set_buffer(4, Some(&b_pd0), 0);
        let gdims = [
            (sh_i / 16) as u32,
            (d / 16) as u32,
            mt as u32,
            (pds * d) as u32,
        ];
        let gopts = [(topk * d) as u32, 1u32, sh_i as u32, 0u32];
        enc.set_bytes(5, 16, gdims.as_ptr() as *const _);
        enc.set_bytes(6, 16, gopts.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, 1, 1),
            MTLSize::new(512, 1, 1),
        );
        enc.set_compute_pipeline_state(&ps_mw);
        for (i, b) in [
            &b_pd0,
            &b_ew,
            &b_sgw,
            b_x,
            &b_inj,
            &b_h0,
            &b_sh_part,
            &b_svd,
            b_ctl,
            &b_valid_eid,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let mw0 = [0u32, 0u32, mt as u32, ne as u32];
        enc.set_bytes(10, 16, mw0.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        // Wave 6J-2 fused shdn_sk4 (D_H128, 2) x 256 -> k_moe_write_w6h(shdn_fused=1)
        enc.set_compute_pipeline_state(&ps_shdn);
        for (i, b) in [&b_wd, &b_sud, &b_part, &b_svg, &b_svu, &b_sh_part, b_ctl]
            .iter()
            .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let cfg_dn = [sk as u32, 0u32, 0u32, 0u32];
        enc.set_bytes(7, 16, cfg_dn.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, 2, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(&ps_mw);
        for (i, b) in [
            &b_pd0,
            &b_ew,
            &b_sgw,
            b_x,
            &b_inj,
            &b_h1,
            &b_sh_part,
            &b_svd,
            b_ctl,
            &b_valid_eid,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let mw1 = [1u32, 0u32, mt as u32, ne as u32];
        enc.set_bytes(10, 16, mw1.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        let e0 = unsafe { std::slice::from_raw_parts(b_eid0.contents() as *const u32, mt * topk) };
        let e1 = unsafe { std::slice::from_raw_parts(b_eid1.contents() as *const u32, mt * topk) };
        assert_eq!(
            e0, e1,
            "{} co-sched shgu+topk eid M={mt} mismatch",
            cfg.model_type
        );
        assert!(e1.iter().any(|&v| v > 0));
        check_eq_u32(
            &b_ew0,
            &b_ew1,
            mt * topk,
            &format!("{} co-sched shgu+topk ew M={mt}", cfg.model_type),
        );
        check_eq_u32(
            &b_h0,
            &b_h1,
            mt * 4 * d,
            &format!("{} fused shgu+shdn_sk4+mw M={mt}", cfg.model_type),
        );
    }

    // Masked M=6, ctl[3]=1: shdn_sk4 writes only row 0, rows 1..5 of h stay untouched sentinels.
    let sentinel = f32::from_bits(0x3F23_4567);
    let mut h_mask = vec![sentinel; 6 * 4 * d];
    let init_pd_m = vec![0.0f32; 6 * (topk + 1) * d];
    for v in &mut h_mask[..4 * d] {
        *v = 0.25;
    }
    let b_pd_m = mk_buf(dev, &init_pd_m);
    let b_hm0 = mk_buf(dev, &h_mask);
    let b_hm1 = mk_buf(dev, &h_mask);
    let b_ctl1 = mk_buf(dev, &[0u32, 0, 0, 1, 0, 0, 0, 0]);
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso(w6h_lib, "k_stq_k6_shgu_sk_w6h_m1"));
    for (i, b) in [
        &b_wg, &b_sug, &b_wu, &b_suu, b_x, &b_part, b_ctl, &b_rtr_rs, &b_eid0, &b_ew0,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let cfg_sk0 = [sk as u32, 0u32, nblk as u32, 0u32];
    let cfg_rtr0 = [0u32; 4];
    enc.set_bytes(10, 16, cfg_sk0.as_ptr() as *const _);
    enc.set_bytes(11, 16, cfg_rtr0.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new((2 * nblk * sk) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.set_compute_pipeline_state(&pso(w6h_lib, "k_stq_k6_shdn_sk4_w6h_m1"));
    for (i, b) in [&b_wd, &b_sud, &b_part, &b_svg, &b_svu, &b_sh_part, b_ctl]
        .iter()
        .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let cfg_dn0 = [sk as u32, 0u32, 0u32, 0u32];
    enc.set_bytes(7, 16, cfg_dn0.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.d_h128() as u64, 2, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.set_compute_pipeline_state(&ps_mw);
    for (i, b) in [
        &b_pd_m,
        &b_ew,
        &b_sgw,
        b_x,
        &b_inj,
        &b_hm0,
        &b_sh_part,
        &b_svd,
        b_ctl,
        &b_valid_eid,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let mw_r0 = [1u32, 0u32, 1u32, ne as u32];
    enc.set_bytes(10, 16, mw_r0.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.d_h128() as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );

    // Masked M=6, ctl[3]=1
    enc.set_compute_pipeline_state(&pso(w6h_lib, "k_stq_k6_shgu_sk_w6h_m6"));
    for (i, b) in [
        &b_wg, &b_sug, &b_wu, &b_suu, b_x, &b_part, &b_ctl1, &b_rtr_rs, &b_eid1, &b_ew1,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let cfg_sk1 = [sk as u32, 1u32, nblk as u32, 0u32];
    enc.set_bytes(10, 16, cfg_sk1.as_ptr() as *const _);
    enc.set_bytes(11, 16, cfg_rtr0.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new((2 * nblk * sk) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.set_compute_pipeline_state(&pso(w6h_lib, "k_stq_k6_shdn_sk4_w6h_m6"));
    for (i, b) in [&b_wd, &b_sud, &b_part, &b_svg, &b_svu, &b_sh_part, &b_ctl1]
        .iter()
        .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let cfg_dn1 = [sk as u32, 1u32, 0u32, 0u32];
    enc.set_bytes(7, 16, cfg_dn1.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.d_h128() as u64, 2, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.set_compute_pipeline_state(&ps_mw);
    for (i, b) in [
        &b_pd_m,
        &b_ew,
        &b_sgw,
        b_x,
        &b_inj,
        &b_hm1,
        &b_sh_part,
        &b_svd,
        &b_ctl1,
        &b_valid_eid,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let mw_r1 = [1u32, 1u32, 6u32, ne as u32];
    enc.set_bytes(10, 16, mw_r1.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.d_h128() as u64, 6, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    check_eq_u32(
        &b_hm0,
        &b_hm1,
        4 * d,
        &format!("{} masked shdn_sk4+mw row0", cfg.model_type),
    );
    let hm1 = unsafe { std::slice::from_raw_parts(b_hm1.contents() as *const u32, 6 * 4 * d) };
    assert!(hm1[4 * d..].iter().all(|&b| b == sentinel.to_bits()));
    eprintln!(
        "W6J2 GPU Co-sched shgu+topk, edn+shdn, shdn_sk4+moe_write {} M=1,2,3,6 + masked: 0-ULP bit-exact",
        cfg.model_type
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_red_hc_write_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    base_lib: &Library,
    w4_lib: &Library,
    w6h_lib: &Library,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    let (d, k_in) = (cfg.d, cfg.gdn_vd());
    let sk = k6_split_k(k_in, d);
    assert!(sk > 1);
    let w_words: Vec<u32> = (0..(k_in / 16) * (d / 16) * 48)
        .map(|_| rng.next_u32())
        .collect();
    let su_h: Vec<u16> = (0..k_in)
        .map(|_| ((rng.next_u32() & 0x03FF) | 0x3800) as u16)
        .collect();
    let sv_h: Vec<u16> = (0..d)
        .map(|_| ((rng.next_u32() & 0x03FF) | 0x3800) as u16)
        .collect();
    let xo_f: Vec<f32> = (0..6 * k_in)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
        .collect();
    let inj_f: Vec<f32> = (0..6 * 4)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) + 0.1)
        .collect();
    let sentinel = f32::from_bits(0x3F45_6789);
    let mut h_init = vec![sentinel; 6 * 4 * d];
    for v in &mut h_init[..4 * d] {
        *v = ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5;
    }

    let b_w = mk_buf(dev, &w_words);
    let b_su = mk_buf(dev, &su_h);
    let b_sv = mk_buf(dev, &sv_h);
    let b_xo = mk_buf(dev, &xo_f);
    let b_inj = mk_buf(dev, &inj_f);
    let b_part = dev.new_buffer(
        (sk * 6 * d * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_br = dev.new_buffer((6 * d * 4) as u64, MTLResourceOptions::StorageModeShared);
    let pso = |lib: &Library, name: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
            .unwrap()
    };
    let ps_red = pso(base_lib, "k_stq_k6_red_h128");
    let ps_hcw = pso(base_lib, "k_stq_hc_write");
    let ps_fused = pso(w6h_lib, "k_stq_k6_red_hc_write_w6h");
    let ps_hcw_w6h = pso(w6h_lib, "k_stq_hc_write_w6h");
    let mut m6_h0 = Vec::new();
    let mut m6_br = Vec::new();

    for mt in [1usize, 2, 3, 6] {
        let mut h_base_init = vec![0.0f32; mt * 4 * d];
        for (i, v) in h_base_init.iter_mut().enumerate() {
            *v = h_init[i % (4 * d)];
        }
        let b_h0 = mk_buf(dev, &h_base_init);
        let b_h1 = mk_buf(dev, &h_base_init);
        let b_h2 = mk_buf(dev, &h_base_init);
        let lib_m = if mt <= 3 { base_lib } else { w4_lib };
        let ps_sk = pso(lib_m, &k6_sk_name(mt));

        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&ps_sk);
        enc.set_buffer(0, Some(&b_w), 0);
        enc.set_buffer(1, Some(&b_xo), 0);
        enc.set_buffer(2, Some(&b_su), 0);
        enc.set_buffer(3, Some(&b_part), 0);
        let sk_dims = [(k_in / 16) as u32, (d / 16) as u32, mt as u32, sk as u32];
        let sk_opts = [0u32, 0u32, k_in as u32, 1u32];
        enc.set_bytes(4, 16, sk_dims.as_ptr() as *const _);
        enc.set_bytes(5, 16, sk_opts.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, sk as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        enc.set_compute_pipeline_state(&ps_red);
        enc.set_buffer(0, Some(&b_part), 0);
        enc.set_buffer(1, Some(&b_sv), 0);
        enc.set_buffer(2, Some(&b_br), 0);
        let rdims = [d as u32, mt as u32, sk as u32, d as u32];
        let ropts = [0u32, 1u32, 0u32, 0u32];
        enc.set_bytes(3, 16, rdims.as_ptr() as *const _);
        enc.set_bytes(4, 16, ropts.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(32, 1, 1),
        );

        enc.set_compute_pipeline_state(&ps_hcw);
        enc.set_buffer(0, Some(&b_h0), 0);
        enc.set_buffer(1, Some(&b_br), 0);
        enc.set_buffer(2, Some(&b_inj), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.h_tgs256() as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        enc.set_compute_pipeline_state(&ps_fused);
        for (i, b) in [&b_part, &b_sv, &b_inj, &b_h1, b_ctl].iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let fdims = [mt as u32, sk as u32, 0u32, 0u32];
        enc.set_bytes(5, 16, fdims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(128, 1, 1),
        );

        // Standalone fallback k_stq_hc_write_w6h (unmasked) vs baseline k_stq_hc_write
        enc.set_compute_pipeline_state(&ps_hcw_w6h);
        for (i, b) in [&b_h2, &b_br, &b_inj, b_ctl].iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let wdims = [mt as u32, 0u32, 0u32, 0u32];
        enc.set_bytes(4, 16, wdims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        check_eq_u32(
            &b_h0,
            &b_h1,
            mt * 4 * d,
            &format!("{} red_hc_write M={mt}", cfg.model_type),
        );
        check_eq_u32(
            &b_h0,
            &b_h2,
            mt * 4 * d,
            &format!("{} hc_write_w6h M={mt}", cfg.model_type),
        );
        if mt == 6 {
            m6_h0 = unsafe { std::slice::from_raw_parts(b_h0.contents() as *const u32, 6 * 4 * d) }
                .to_vec();
            m6_br = unsafe { std::slice::from_raw_parts(b_br.contents() as *const f32, 6 * d) }
                .to_vec();
        }
    }

    // Masked M=6 for ctl[3] in {0 (full width), 1, 3}: BOTH fused red_hc_write AND fallback hc_write_w6h.
    let b_br6 = mk_buf(dev, &m6_br);
    let mut h6_init_base = vec![0.0f32; 6 * 4 * d];
    for (i, v) in h6_init_base.iter_mut().enumerate() {
        *v = h_init[i % (4 * d)];
    }
    for ctl3 in [0usize, 1, 3] {
        let live = if ctl3 == 0 { 6 } else { ctl3 };
        let mut h_masked_init = vec![sentinel; 6 * 4 * d];
        h_masked_init[..live * 4 * d].copy_from_slice(&h6_init_base[..live * 4 * d]);
        let b_hm_fused = mk_buf(dev, &h_masked_init);
        let b_hm_fall = mk_buf(dev, &h_masked_init);
        let b_ctlm = mk_buf(dev, &[0u32, 0, 0, ctl3 as u32, 0, 0, 0, 0]);
        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&ps_fused);
        for (i, b) in [&b_part, &b_sv, &b_inj, &b_hm_fused, &b_ctlm]
            .iter()
            .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let fdims = [6u32, sk as u32, 1u32, 0u32];
        enc.set_bytes(5, 16, fdims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, 6, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&ps_hcw_w6h);
        for (i, b) in [&b_hm_fall, &b_br6, &b_inj, &b_ctlm].iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let wdims = [6u32, 1u32, 0u32, 0u32];
        enc.set_bytes(4, 16, wdims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, 6, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        for (tag, buf) in [("red_hc_write", &b_hm_fused), ("hc_write_w6h", &b_hm_fall)] {
            let hm = unsafe { std::slice::from_raw_parts(buf.contents() as *const u32, 6 * 4 * d) };
            assert_eq!(
                &hm[..live * 4 * d],
                &m6_h0[..live * 4 * d],
                "{} {tag} masked ctl3={ctl3} live rows mismatch",
                cfg.model_type
            );
            if live < 6 {
                assert!(
                    hm[live * 4 * d..].iter().all(|&b| b == sentinel.to_bits()),
                    "{} {tag} masked ctl3={ctl3} inactive rows clobbered",
                    cfg.model_type
                );
            }
        }
    }
    eprintln!(
        "W6J2 GPU red_hc_write + fallback hc_write_w6h {} M=1,2,3,6 + masked ctl[3]=0/1/3: 0-ULP bit-exact",
        cfg.model_type
    );
}
