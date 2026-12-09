//! Live M4 Max Metal GPU 0-ULP parity tests for Wave 6J-2 fused kernels (split from `tests_wave6h_gpu.rs`
//! to stay well under the 800-line file cap):
//! - Direct `M = 1..3` MoE (`k_stq_egu_gu_w6h_m{1..3}` + fused `k_stq_edn_rag_w6h_m{1..3}`) vs baseline
//!   `k_stq_moe_plan` + `k_stq_egu_gu` + `k_stq_egu_act` + `k_stq_edn_rag` (multi-rate + asymmetric + duplicates).
//! - Fused shared down (`k_stq_k6_shgu_sk_w6h_m{1,2,3,6}` + `k_stq_k6_shdn_w6h_m{1,2,3,6}`) vs baseline
//!   `k_stq_k6_red_h128` + `k_stq_sact` + `k_stq_k6_gemv_m*` + masked `ctl[3]=1` sentinels.
//! - Fused `k_stq_k6_red_hc_write_w6h` vs `k_stq_k6_red_h128` + `k_stq_hc_write` (`M=1,2,3,6` + masked `ctl[3]=1`).
use super::{check_eq_u32, mk_buf, Rng};
use crate::model_cfg::ModelCfg;
use crate::stq::StqExpertMeta;
use crate::stq_kern::{
    STQ_EDN_THREADS, STQ_EGU_ACT_THREADS, STQ_EGU_GU_SK, STQ_EGU_GU_THREADS, STQ_RATES,
};
use metal::*;

#[path = "msl_wave6h_tests_gpu_k6.rs"]
mod k6_tests;

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_wave6j2_fused_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    opts: &CompileOptions,
    base_lib: &Library,
    w4_lib: &Library,
    w6h_lib: &Library,
    b_x: &Buffer,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    verify_moe_write_masked_gpu(dev, q, cfg, opts, w6h_lib, rng);
    verify_moe_fused_m123_gpu(dev, q, cfg, base_lib, w6h_lib, b_x, b_ctl, rng);
    k6_tests::verify_shdn_fused_gpu(dev, q, cfg, base_lib, w4_lib, w6h_lib, b_x, b_ctl, rng);
    k6_tests::verify_red_hc_write_gpu(dev, q, cfg, base_lib, w4_lib, w6h_lib, b_ctl, rng);
}

fn verify_moe_write_masked_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    opts: &CompileOptions,
    w6h_lib: &Library,
    rng: &mut Rng,
) {
    let (d, topk, mt) = (cfg.d, cfg.topk, 6usize);
    let h_stride = 4 * d;
    let prod_fuse = crate::fuse::fuse_msl_cfg(
        d,
        cfg.hc,
        topk,
        cfg.inter,
        cfg.gdn_out_nsl(),
        cfg.eps,
        "w6h_noop_edn",
        "w6h_noop_sdn",
    );
    let base_src = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
inline uint nsl(uint t, uint k, uint M) {{ return ((k >> 10) * M + t) * 1024u + (k & 1023u); }}\n\
inline void w6h_noop_edn(device const uchar*, device const uint*, device const uint*, device const float*, device float*, uint, uint, uint, uint) {{}}\n\
inline void w6h_noop_sdn(device const uchar*, device const uint*, device const float*, device float*, uint, uint, uint, uint) {{}}\n\
{prod_fuse}\n"
    );
    let base_lib = dev.new_library_with_source(&base_src, opts).unwrap();
    let base_ps = dev
        .new_compute_pipeline_state_with_function(
            &base_lib.get_function("k_moe_write", None).unwrap(),
        )
        .unwrap();
    let w6h_ps = dev
        .new_compute_pipeline_state_with_function(
            &w6h_lib.get_function("k_moe_write_w6h", None).unwrap(),
        )
        .unwrap();
    let part: Vec<f32> = (0..mt * (topk + 1) * d)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
        .collect();
    let ew = vec![1.0 / topk as f32; mt * topk];
    let sgw: Vec<u16> = (0..d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let x: Vec<f32> = (0..mt * d)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
        .collect();
    let inj = vec![0.75f32; mt * 4];
    let sentinel = f32::from_bits(0x3F12_3456);
    let mut h_init = vec![sentinel; mt * h_stride];
    for v in &mut h_init[..h_stride] {
        *v = ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5;
    }
    let (b_part, b_ew, b_sgw, b_x, b_inj) = (
        mk_buf(dev, &part),
        mk_buf(dev, &ew),
        mk_buf(dev, &sgw),
        mk_buf(dev, &x),
        mk_buf(dev, &inj),
    );
    let (b_h0, b_h1) = (mk_buf(dev, &h_init), mk_buf(dev, &h_init));
    let b_ctl = mk_buf(dev, &[0u32, 0, 0, 1, 0, 0, 0, 0]);
    let valid_eid: Vec<u32> = (0..mt * topk).map(|i| (i % cfg.ne) as u32).collect();
    let b_eid_ok = mk_buf(dev, &valid_eid);
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&base_ps);
    for (i, b) in [&b_part, &b_ew, &b_sgw, &b_x, &b_inj, &b_h0]
        .iter()
        .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.h_tgs256() as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.set_compute_pipeline_state(&w6h_ps);
    for (i, b) in [
        &b_part, &b_ew, &b_sgw, &b_x, &b_inj, &b_h1, &b_part, &b_sgw, &b_ctl, &b_eid_ok,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    let mw_cfg = [0u32, 1u32, mt as u32, cfg.ne as u32];
    enc.set_bytes(10, 16, mw_cfg.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    check_eq_u32(
        &b_h0,
        &b_h1,
        h_stride,
        &format!("{} k_moe_write_w6h row0", cfg.model_type),
    );
    let h1_bits =
        unsafe { std::slice::from_raw_parts(b_h1.contents() as *const u32, mt * h_stride) };
    assert!(h1_bits[h_stride..].iter().all(|&b| b == sentinel.to_bits()));

    // Invalid eid >= ne (both cfg.ne and 0xFFFFFFFF) must contribute 0 even with NaN/1e20 poisoned pd.
    let mut part_clean = part.clone();
    let mut part_poison = part;
    let mut bad_eid = valid_eid;
    let bad_s0 = 1usize.min(topk - 1);
    let bad_s1 = (topk - 1).max(0);
    for t in 0..mt {
        bad_eid[t * topk + bad_s0] = cfg.ne as u32;
        bad_eid[t * topk + bad_s1] = u32::MAX;
        let row_base = t * (topk + 1) * d;
        for c in 0..d {
            part_clean[row_base + bad_s0 * d + c] = 0.0;
            part_clean[row_base + bad_s1 * d + c] = 0.0;
            part_poison[row_base + bad_s0 * d + c] = f32::NAN;
            part_poison[row_base + bad_s1 * d + c] = 1.0e20;
        }
    }
    let b_pc = mk_buf(dev, &part_clean);
    let b_pp = mk_buf(dev, &part_poison);
    let b_eid_bad = mk_buf(dev, &bad_eid);
    for ctl3 in [0usize, 1, 3] {
        let live = if ctl3 == 0 { mt } else { ctl3 };
        let b_hc = mk_buf(dev, &h_init);
        let b_hp = mk_buf(dev, &h_init);
        let b_ctlm = mk_buf(dev, &[0u32, 0, 0, ctl3 as u32, 0, 0, 0, 0]);
        let cb2 = q.new_command_buffer();
        let enc2 = cb2.new_compute_command_encoder();
        enc2.set_compute_pipeline_state(&base_ps);
        for (i, b) in [&b_pc, &b_ew, &b_sgw, &b_x, &b_inj, &b_hc]
            .iter()
            .enumerate()
        {
            enc2.set_buffer(i as u64, Some(b), 0);
        }
        enc2.dispatch_thread_groups(
            MTLSize::new(cfg.h_tgs256() as u64, live as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        enc2.set_compute_pipeline_state(&w6h_ps);
        for (i, b) in [
            &b_pp, &b_ew, &b_sgw, &b_x, &b_inj, &b_hp, &b_pp, &b_sgw, &b_ctlm, &b_eid_bad,
        ]
        .iter()
        .enumerate()
        {
            enc2.set_buffer(i as u64, Some(b), 0);
        }
        enc2.set_bytes(10, 16, mw_cfg.as_ptr() as *const _);
        enc2.dispatch_thread_groups(
            MTLSize::new(cfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        enc2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();
        assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
        check_eq_u32(
            &b_hc,
            &b_hp,
            live * h_stride,
            &format!("{} k_moe_write_w6h bad-eid ctl3={ctl3}", cfg.model_type),
        );
        if live < mt {
            let hp_bits =
                unsafe { std::slice::from_raw_parts(b_hp.contents() as *const u32, mt * h_stride) };
            assert!(hp_bits[live * h_stride..]
                .iter()
                .all(|&b| b == sentinel.to_bits()));
        }
    }
    eprintln!(
        "W6H GPU k_moe_write_w6h {}: 0-ULP + invalid eid>=ne NaN-proof + masked ctl[3]=0/1/3",
        cfg.model_type
    );
}

#[allow(clippy::too_many_arguments)]
fn verify_moe_fused_m123_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    base_lib: &Library,
    w6h_lib: &Library,
    b_x: &Buffer,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    let (d, inter, topk, ne) = (cfg.d, cfg.inter, cfg.topk, cfg.ne);
    let gu_tiles = cfg.d_t16() * cfg.i_t16();
    let dn_tiles = cfg.i_t16() * cfg.d_t16();
    // Build 16 active experts spanning all 9 STQ_RATES with asymmetric gu/dn rates & independent offsets.
    let n_act = 16usize;
    let mut tr_gu: Vec<u16> = Vec::new();
    let mut tr_dn: Vec<u16> = Vec::new();
    let mut em_g = vec![
        StqExpertMeta {
            rate_n: 64,
            group_idx: 0,
            local_e: 0,
            _pad: 0,
            trellis_u16_off: 0,
            suh_off: 0,
            svh_off: 0,
        };
        ne
    ];
    let mut em_d = em_g.clone();
    let mut su_gu_h: Vec<u16> = Vec::new();
    let mut sv_gu_h: Vec<u16> = Vec::new();
    let mut su_dn_h: Vec<u16> = Vec::new();
    let mut sv_dn_h: Vec<u16> = Vec::new();
    let mut rand_h = |len: usize, rng: &mut Rng| -> Vec<u16> {
        (0..len)
            .map(|_| ((rng.next_u32() & 0x03FF) | 0x3800) as u16)
            .collect()
    };
    for e in 0..n_act {
        let rg = STQ_RATES[e % STQ_RATES.len()];
        let rd = STQ_RATES[(e + 3) % STQ_RATES.len()];
        em_g[e] = StqExpertMeta {
            rate_n: rg as u16,
            group_idx: 0,
            local_e: e as u16,
            _pad: 0,
            trellis_u16_off: tr_gu.len() as u64,
            suh_off: su_gu_h.len() as u64,
            svh_off: sv_gu_h.len() as u64,
        };
        em_d[e] = StqExpertMeta {
            rate_n: rd as u16,
            group_idx: 0,
            local_e: e as u16,
            _pad: 0,
            trellis_u16_off: tr_dn.len() as u64,
            suh_off: su_dn_h.len() as u64,
            svh_off: sv_dn_h.len() as u64,
        };
        tr_gu.extend((0..2 * gu_tiles * rg).map(|_| rng.next_u32() as u16));
        tr_dn.extend((0..dn_tiles * rd).map(|_| rng.next_u32() as u16));
        su_gu_h.extend(rand_h(2 * d, rng));
        sv_gu_h.extend(rand_h(2 * inter, rng));
        su_dn_h.extend(rand_h(inter, rng));
        sv_dn_h.extend(rand_h(d, rng));
    }
    let b_tr_gu = mk_buf(dev, &tr_gu);
    let b_tr_dn = mk_buf(dev, &tr_dn);
    let b_su_gu = mk_buf(dev, &su_gu_h);
    let b_sv_gu = mk_buf(dev, &sv_gu_h);
    let b_su_dn = mk_buf(dev, &su_dn_h);
    let b_sv_dn = mk_buf(dev, &sv_dn_h);
    let b_em_g = mk_buf(dev, &em_g);
    let b_em_d = mk_buf(dev, &em_d);

    // Deliberately share experts across tokens 0..5 so pair-grouping tests count==2 AND count==1 tasks!
    let mut eids = Vec::with_capacity(6 * topk);
    for t in 0..6usize {
        for k in 0..topk {
            eids.push(((t * 3 + k) % n_act) as u32);
        }
    }
    let b_eid = mk_buf(dev, &eids);
    let b_tasks0 = dev.new_buffer(64 * 16, MTLResourceOptions::StorageModeShared);
    let b_ia_egu0 = dev.new_buffer(32, MTLResourceOptions::StorageModeShared);
    let b_ia_edn0 = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
    let b_ntasks0 = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
    let b_tasks1 = dev.new_buffer(64 * 16, MTLResourceOptions::StorageModeShared);
    let b_ia_egu1 = dev.new_buffer(32, MTLResourceOptions::StorageModeShared);
    let b_ia_edn1 = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
    let b_ntasks1 = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
    let gu_bytes0 = (6 * topk * 2 * STQ_EGU_GU_SK * inter * 4) as u64;
    let gu_bytes1 = (6 * topk * 2 * 8 * inter * 4) as u64;
    let act_bytes = (6 * topk * inter * 4) as u64;
    let pd_elems = 6 * (topk + 1) * d;
    let b_gu0 = dev.new_buffer(gu_bytes0, MTLResourceOptions::StorageModeShared);
    let b_gu1 = dev.new_buffer(gu_bytes1, MTLResourceOptions::StorageModeShared);
    let b_act = dev.new_buffer(act_bytes, MTLResourceOptions::StorageModeShared);
    let b_pd0 = dev.new_buffer((pd_elems * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_pd1 = dev.new_buffer((pd_elems * 4) as u64, MTLResourceOptions::StorageModeShared);

    let pso = |lib: &Library, name: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
            .unwrap()
    };
    let ps_plan = pso(base_lib, "k_stq_moe_plan");
    let ps_act = pso(base_lib, "k_stq_egu_act");
    let ps_plan_w6h = pso(w6h_lib, "k_stq_moe_plan_w6h");
    let ps_gu_m1 = pso(w6h_lib, "k_stq_egu_gu_w6h_m1");
    let ps_dn_m1 = pso(w6h_lib, "k_stq_edn_rag_w6h_m1");
    let ps_gu_rag = pso(w6h_lib, "k_stq_egu_gu_w6h_rag");
    let sh_i = cfg.sh_inter;
    let sk_sh = super::super::wave6h_cfg::shgu_split_k(d, sh_i);
    let sh_wd: Vec<u32> = (0..(sh_i / 16) * (d / 16) * 48)
        .map(|_| rng.next_u32())
        .collect();
    let sh_part_in: Vec<f32> = (0..2 * 6 * sk_sh * sh_i)
        .map(|_| (((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5) * 2e-4)
        .collect();
    let (b_sh_wd, b_sh_su) = (mk_buf(dev, &sh_wd), mk_buf(dev, &rand_h(sh_i, rng)));
    let (b_sh_svg, b_sh_svu) = (
        mk_buf(dev, &rand_h(sh_i, rng)),
        mk_buf(dev, &rand_h(sh_i, rng)),
    );
    let b_sh_k6p = mk_buf(dev, &sh_part_in);
    let b_sh_ref = dev.new_buffer(
        (4 * 6 * d * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_sh_co = dev.new_buffer(
        (4 * 6 * d * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let mut m1_tok0 = Vec::new();

    for mt in [1usize, 2, 3, 6] {
        let ps_gu_base = pso(
            base_lib,
            if mt == 1 {
                "k_stq_egu_gu_m1"
            } else {
                "k_stq_egu_gu"
            },
        );
        let ps_dn_base = pso(
            base_lib,
            if mt == 1 {
                "k_stq_edn_rag_m1"
            } else {
                "k_stq_edn_rag"
            },
        );

        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&ps_plan);
        for (i, b) in [&b_eid, b_ctl, &b_tasks0, &b_ia_egu0, &b_ia_edn0, &b_ntasks0]
            .iter()
            .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        let pcfg = [mt as u32, 0u32, ne as u32, 0u32];
        enc.set_bytes(6, 16, pcfg.as_ptr() as *const _);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));

        enc.set_compute_pipeline_state(&ps_gu_base);
        for (i, b) in [
            &b_tr_gu, &b_su_gu, &b_em_g, b_x, &b_gu0, &b_tasks0, &b_ntasks0,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.dispatch_thread_groups_indirect(&b_ia_egu0, 0, MTLSize::new(STQ_EGU_GU_THREADS, 1, 1));

        enc.set_compute_pipeline_state(&ps_act);
        for (i, b) in [&b_sv_gu, &b_em_g, &b_gu0, &b_act, &b_tasks0, &b_ntasks0]
            .iter()
            .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.dispatch_thread_groups_indirect(
            &b_ia_egu0,
            16,
            MTLSize::new(STQ_EGU_ACT_THREADS, 1, 1),
        );

        enc.set_compute_pipeline_state(&ps_dn_base);
        for (i, b) in [
            &b_tr_dn, &b_su_dn, &b_sv_dn, &b_em_d, &b_act, &b_pd0, &b_tasks0, &b_ntasks0,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.dispatch_thread_groups_indirect(&b_ia_edn0, 0, MTLSize::new(STQ_EDN_THREADS, 1, 1));

        if mt == 1 {
            enc.set_compute_pipeline_state(&ps_gu_m1);
            for (i, b) in [&b_tr_gu, &b_su_gu, &b_em_g, b_x, &b_gu1, &b_eid]
                .iter()
                .enumerate()
            {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(cfg.i_h128() as u64, topk as u64, 16),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&ps_dn_m1);
            for (i, b) in [
                &b_tr_dn, &b_su_dn, &b_sv_dn, &b_em_d, &b_sv_gu, &b_em_g, &b_gu1, &b_pd1, &b_eid,
                &b_tr_dn, &b_su_dn, &b_gu1, &b_sv_gu, &b_sv_gu, &b_pd1,
            ]
            .iter()
            .enumerate()
            {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_sh0 = [0u32; 4];
            enc.set_bytes(15, 16, cfg_sh0.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(cfg.d_h128() as u64, topk as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            let ps_dn_rag = pso(w6h_lib, "k_stq_edn_rag_w6h_rag");
            let ps_shdn = pso(w6h_lib, &format!("k_stq_k6_shdn_sk4_w6h_m{mt}"));
            enc.set_compute_pipeline_state(&ps_shdn);
            let sdn_b = [
                &b_sh_wd, &b_sh_su, &b_sh_k6p, &b_sh_svg, &b_sh_svu, &b_sh_ref, b_ctl,
            ];
            for (i, b) in sdn_b.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_dn = [sk_sh as u32, 0u32, 0u32, 0u32];
            enc.set_bytes(7, 16, cfg_dn.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(cfg.d_h128() as u64, 2, 1),
                MTLSize::new(256, 1, 1),
            );

            enc.set_compute_pipeline_state(&ps_plan_w6h);
            let pl_b = [&b_eid, b_ctl, &b_tasks1, &b_ia_egu1, &b_ia_edn1, &b_ntasks1];
            for (i, b) in pl_b.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            let pcfg_f = [mt as u32, 0u32, ne as u32, 1u32];
            enc.set_bytes(6, 16, pcfg_f.as_ptr() as *const _);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));

            enc.set_compute_pipeline_state(&ps_gu_rag);
            let gu_b = [
                &b_tr_gu, &b_su_gu, &b_em_g, b_x, &b_gu1, &b_tasks1, &b_ntasks1,
            ];
            for (i, b) in gu_b.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            enc.dispatch_thread_groups_indirect(&b_ia_egu1, 0, MTLSize::new(128, 1, 1));

            enc.set_compute_pipeline_state(&ps_dn_rag);
            let dn_b = [
                &b_tr_dn, &b_su_dn, &b_sv_dn, &b_em_d, &b_sv_gu, &b_em_g, &b_gu1, &b_pd1,
                &b_tasks1, &b_ntasks1, &b_sh_wd, &b_sh_su, &b_sh_k6p, &b_sh_svg, &b_sh_svu,
                &b_sh_co, b_ctl,
            ];
            for (i, b) in dn_b.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_sh1 = [sk_sh as u32, 1u32, mt as u32, 0u32];
            enc.set_bytes(17, 16, cfg_sh1.as_ptr() as *const _);
            enc.dispatch_thread_groups_indirect(&b_ia_edn1, 0, MTLSize::new(256, 1, 1));
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        let s0 = unsafe { std::slice::from_raw_parts(b_pd0.contents() as *const u32, pd_elems) };
        let s1 = unsafe { std::slice::from_raw_parts(b_pd1.contents() as *const u32, pd_elems) };
        let f1 = unsafe { std::slice::from_raw_parts(b_pd1.contents() as *const f32, pd_elems) };
        for t in 0..mt {
            let off = t * (topk + 1) * d;
            let len = topk * d;
            let max_mag = f1[off..off + len].iter().fold(0.0f32, |m, &v| {
                assert!(
                    v.is_finite(),
                    "{} MoE M={mt} tok={t}: non-finite",
                    cfg.model_type
                );
                m.max(v.abs())
            });
            assert!(
                max_mag > 1e-4,
                "{} MoE M={mt} tok={t}: degenerate zero",
                cfg.model_type
            );
            let diffs = (0..len).filter(|&i| s0[off + i] != s1[off + i]).count();
            assert_eq!(
                diffs, 0,
                "{} fused MoE M={mt} tok={t}: {diffs}/{len} bitwise diffs vs baseline",
                cfg.model_type
            );
        }
        if mt == 1 {
            m1_tok0 = s1[..topk * d].to_vec();
            // Full production co-sched grid `(d_h128, topk + 2, 1)` on `k_stq_edn_rag_w6h_m1` (`cfg_sh.y = 1`):
            // verifies BOTH `tg.y in {0, 1}` (shared down) AND `tg.y in 2..topk+2` (shifted expert slots) together!
            let b_pd_co =
                dev.new_buffer((pd_elems * 4) as u64, MTLResourceOptions::StorageModeShared);
            let ps_shdn1 = pso(w6h_lib, "k_stq_k6_shdn_sk4_w6h_m1");
            let cb_co = q.new_command_buffer();
            let enc_co = cb_co.new_compute_command_encoder();
            enc_co.set_compute_pipeline_state(&ps_shdn1);
            let s1_b = [
                &b_sh_wd, &b_sh_su, &b_sh_k6p, &b_sh_svg, &b_sh_svu, &b_sh_ref, b_ctl,
            ];
            for (i, b) in s1_b.iter().enumerate() {
                enc_co.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_dn = [sk_sh as u32, 0u32, 0u32, 0u32];
            enc_co.set_bytes(7, 16, cfg_dn.as_ptr() as *const _);
            enc_co.dispatch_thread_groups(
                MTLSize::new(cfg.d_h128() as u64, 2, 1),
                MTLSize::new(256, 1, 1),
            );
            enc_co.set_compute_pipeline_state(&ps_dn_m1);
            let c1_b = [
                &b_tr_dn, &b_su_dn, &b_sv_dn, &b_em_d, &b_sv_gu, &b_em_g, &b_gu1, &b_pd_co, &b_eid,
                &b_sh_wd, &b_sh_su, &b_sh_k6p, &b_sh_svg, &b_sh_svu, &b_sh_co,
            ];
            for (i, b) in c1_b.iter().enumerate() {
                enc_co.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_sh1 = [sk_sh as u32, 1u32, 0u32, 0u32];
            enc_co.set_bytes(15, 16, cfg_sh1.as_ptr() as *const _);
            enc_co.dispatch_thread_groups(
                MTLSize::new(cfg.d_h128() as u64, (topk + 2) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc_co.end_encoding();
            cb_co.commit();
            cb_co.wait_until_completed();
            assert_eq!(cb_co.status(), MTLCommandBufferStatus::Completed);
            check_eq_u32(
                &b_sh_ref,
                &b_sh_co,
                4 * d,
                &format!("{} co-sched edn+shdn M=1 sh_part", cfg.model_type),
            );
            let pd_co =
                unsafe { std::slice::from_raw_parts(b_pd_co.contents() as *const u32, topk * d) };
            assert_eq!(
                m1_tok0.as_slice(),
                pd_co,
                "{} co-sched edn+shdn M=1 shifted expert slots mismatch",
                cfg.model_type
            );
        } else {
            assert_eq!(
                m1_tok0.as_slice(),
                &s1[..topk * d],
                "{} fused MoE M=1 != M={mt} tok0",
                cfg.model_type
            );
            check_eq_u32(
                &b_sh_ref,
                &b_sh_co,
                4 * mt * d,
                &format!("{} co-sched edn_rag+shdn M={mt} sh_part", cfg.model_type),
            );
        }
        if mt == 3 {
            // Edge case: n_tasks == 0 (all eid invalid) with fuse_sh = 1 must STILL run shared-down!
            let sent0 = f32::from_bits(0x3F77_1122);
            let b_bad_eid = mk_buf(dev, &vec![ne as u32; 3 * topk]);
            let b_pd_z = mk_buf(dev, &vec![sent0; pd_elems]);
            let b_sh_z = mk_buf(dev, &vec![sent0; 4 * 6 * d]);
            let cb_z = q.new_command_buffer();
            let enc_z = cb_z.new_compute_command_encoder();
            enc_z.set_compute_pipeline_state(&ps_plan_w6h);
            for (i, b) in [
                &b_bad_eid, b_ctl, &b_tasks1, &b_ia_egu1, &b_ia_edn1, &b_ntasks1,
            ]
            .iter()
            .enumerate()
            {
                enc_z.set_buffer(i as u64, Some(b), 0);
            }
            let pcfg_z = [3u32, 0u32, ne as u32, 1u32];
            enc_z.set_bytes(6, 16, pcfg_z.as_ptr() as *const _);
            enc_z.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));
            enc_z.set_compute_pipeline_state(&pso(w6h_lib, "k_stq_edn_rag_w6h_rag"));
            let dn_z = [
                &b_tr_dn, &b_su_dn, &b_sv_dn, &b_em_d, &b_sv_gu, &b_em_g, &b_gu1, &b_pd_z,
                &b_tasks1, &b_ntasks1, &b_sh_wd, &b_sh_su, &b_sh_k6p, &b_sh_svg, &b_sh_svu,
                &b_sh_z, b_ctl,
            ];
            for (i, b) in dn_z.iter().enumerate() {
                enc_z.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_shz = [sk_sh as u32, 1u32, 3u32, 0u32];
            enc_z.set_bytes(17, 16, cfg_shz.as_ptr() as *const _);
            enc_z.dispatch_thread_groups_indirect(&b_ia_edn1, 0, MTLSize::new(256, 1, 1));
            enc_z.end_encoding();
            cb_z.commit();
            cb_z.wait_until_completed();
            assert_eq!(cb_z.status(), MTLCommandBufferStatus::Completed);
            let ia = unsafe { std::slice::from_raw_parts(b_ia_edn1.contents() as *const u32, 3) };
            assert_eq!(
                ia,
                &[cfg.d_h128() as u32, 4, 1],
                "n_tasks==0 fuse_sh ia_edn"
            );
            check_eq_u32(
                &b_sh_ref,
                &b_sh_z,
                4 * 3 * d,
                &format!("{} n_tasks==0 sh_part", cfg.model_type),
            );
            let pdz =
                unsafe { std::slice::from_raw_parts(b_pd_z.contents() as *const u32, pd_elems) };
            assert!(pdz.iter().all(|&b| b == sent0.to_bits()));
        }
        if mt == 6 {
            // Masked ragged planner + co-sched MoE+shdn M=6 (ctl[3] in {0, 1, 3}): inactive rows keep sentinels.
            let sentinel = f32::from_bits(0x3F56_789A);
            let ps_dn_rag6 = pso(w6h_lib, "k_stq_edn_rag_w6h_rag");
            let sh_ref6 =
                unsafe { std::slice::from_raw_parts(b_sh_ref.contents() as *const u32, 4 * 6 * d) };
            for ctl3 in [0usize, 1, 3] {
                let live = if ctl3 == 0 { 6 } else { ctl3 };
                let b_gu_m = mk_buf(dev, &vec![f32::NAN; 6 * topk * 2 * 8 * inter]);
                let b_tasks_m = mk_buf(dev, &vec![0xFFFF_FFFFu32; 64 * 4]);
                let b_ia_egu_m = mk_buf(dev, &[0u32; 8]);
                let b_ia_edn_m = mk_buf(dev, &[0u32; 4]);
                let b_ntasks_m = mk_buf(dev, &[0xFFFF_FFFFu32; 4]);
                let b_pd_m = mk_buf(dev, &vec![sentinel; pd_elems]);
                let b_sh_m = mk_buf(dev, &vec![sentinel; 4 * 6 * d]);
                let b_ctlm = mk_buf(dev, &[0u32, 0, 0, ctl3 as u32, 0, 0, 0, 0]);
                let cb_m = q.new_command_buffer();
                let enc_m = cb_m.new_compute_command_encoder();
                enc_m.set_compute_pipeline_state(&ps_plan_w6h);
                let pl_m = [
                    &b_eid,
                    &b_ctlm,
                    &b_tasks_m,
                    &b_ia_egu_m,
                    &b_ia_edn_m,
                    &b_ntasks_m,
                ];
                for (i, b) in pl_m.iter().enumerate() {
                    enc_m.set_buffer(i as u64, Some(b), 0);
                }
                let pcfg_m = [6u32, 1u32, ne as u32, 1u32];
                enc_m.set_bytes(6, 16, pcfg_m.as_ptr() as *const _);
                enc_m.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));
                enc_m.set_compute_pipeline_state(&ps_gu_rag);
                let gu_m = [
                    &b_tr_gu,
                    &b_su_gu,
                    &b_em_g,
                    b_x,
                    &b_gu_m,
                    &b_tasks_m,
                    &b_ntasks_m,
                ];
                for (i, b) in gu_m.iter().enumerate() {
                    enc_m.set_buffer(i as u64, Some(b), 0);
                }
                enc_m.dispatch_thread_groups_indirect(&b_ia_egu_m, 0, MTLSize::new(128, 1, 1));
                enc_m.set_compute_pipeline_state(&ps_dn_rag6);
                let dn_m = [
                    &b_tr_dn,
                    &b_su_dn,
                    &b_sv_dn,
                    &b_em_d,
                    &b_sv_gu,
                    &b_em_g,
                    &b_gu_m,
                    &b_pd_m,
                    &b_tasks_m,
                    &b_ntasks_m,
                    &b_sh_wd,
                    &b_sh_su,
                    &b_sh_k6p,
                    &b_sh_svg,
                    &b_sh_svu,
                    &b_sh_m,
                    &b_ctlm,
                ];
                for (i, b) in dn_m.iter().enumerate() {
                    enc_m.set_buffer(i as u64, Some(b), 0);
                }
                let cfg_shm = [sk_sh as u32, 1u32, 6u32, 1u32];
                enc_m.set_bytes(17, 16, cfg_shm.as_ptr() as *const _);
                enc_m.dispatch_thread_groups_indirect(&b_ia_edn_m, 0, MTLSize::new(256, 1, 1));
                enc_m.end_encoding();
                cb_m.commit();
                cb_m.wait_until_completed();
                assert_eq!(cb_m.status(), MTLCommandBufferStatus::Completed);
                let sm = unsafe {
                    std::slice::from_raw_parts(b_pd_m.contents() as *const u32, pd_elems)
                };
                let shm = unsafe {
                    std::slice::from_raw_parts(b_sh_m.contents() as *const u32, 4 * 6 * d)
                };
                assert_eq!(&shm[..4 * live * d], &sh_ref6[..4 * live * d]);
                if live < 6 {
                    assert!(shm[4 * live * d..].iter().all(|&b| b == sentinel.to_bits()));
                }
                for t in 0..6usize {
                    let off = t * (topk + 1) * d;
                    let len = topk * d;
                    if t < live {
                        assert_eq!(
                            &s0[off..off + len],
                            &sm[off..off + len],
                            "{} masked ragged MoE ctl3={ctl3} tok={t} mismatch",
                            cfg.model_type
                        );
                    } else {
                        assert!(
                            sm[off..off + len].iter().all(|&v| v == sentinel.to_bits()),
                            "{} masked ragged MoE ctl3={ctl3} inactive tok={t} clobbered",
                            cfg.model_type
                        );
                    }
                }
            }
        }
    }
    eprintln!(
        "W6K2 GPU Fused SK=8 MoE+shdn {} M=1,2,3,6 + n_tasks==0 + masked ctl[3]=0/1/3: 0-ULP bit-exact",
        cfg.model_type
    );
}
