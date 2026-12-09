//! Live M4 Max Metal GPU 0-ULP parity tests for ADR-0003 Metal Wave 6H/6I-2 (`ERALLM_METAL_WAVE6_DECODE=1`):
//! - K6 `qkvix` & `qkvz` (`M=1,6`) vs single-pass baseline + `M=1 == M=6`.
//! - 2-stage router + 1-SG register `k_rtr_topk_w6h` vs baseline `k_rtr_bf16_topk_m1` (0-ULP `eid` & `ew`
//!   bits on random logits + exact all-ties + NaN logit in-bounds finite fallback).
//! - Masked `k_moe_write_w6h` (`masked=1, mt=6, ctl[3]=1`) vs baseline `k_moe_write` (0-ULP row 0,
//!   untouched sentinels on inactive rows 1..5).
//! - Unrolled HC2 (`M=1,2,6`) vs baseline `k_hc2_{nd,mo}_a8_m1`.
use super::wave6h_cfg::{
    hc2_mo_tgs, hc2_mo_threads, hc2_nd_tgs, hc2_nd_threads, k6_qkvix_threads, k6_qkvz_threads,
    library,
};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::{k6_gemv_name, stq_msl_for, wave4_k6_library_src};
use metal::*;

#[path = "msl_wave6h_tests_gpu.rs"]
mod ext;

#[path = "tests_wave6h_bench.rs"]
mod bench;
#[path = "tests_wave6h_mma.rs"]
mod mma;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

fn mk_buf<T>(dev: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data);
    let b = dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, bytes)
    };
    b
}

fn mk_pso(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
    dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
        .unwrap()
}

fn check_eq_u32(a: &Buffer, b: &Buffer, len: usize, label: &str) {
    let sa = unsafe { std::slice::from_raw_parts(a.contents() as *const u32, len) };
    let sb = unsafe { std::slice::from_raw_parts(b.contents() as *const u32, len) };
    let fa = unsafe { std::slice::from_raw_parts(a.contents() as *const f32, len) };
    let max_mag = fa.iter().fold(0.0f32, |m, &v| {
        assert!(v.is_finite(), "{label}: non-finite");
        m.max(v.abs())
    });
    assert!(max_mag > 1e-4, "{label}: degenerate zero output");
    let diffs = (0..len).filter(|&i| sa[i] != sb[i]).count();
    assert_eq!(diffs, 0, "{label}: {diffs}/{len} bitwise diffs vs baseline");
}

fn check_rel_f32(a: &Buffer, b: &Buffer, len: usize, max_rel: f32, label: &str) -> f32 {
    let fa = unsafe { std::slice::from_raw_parts(a.contents() as *const f32, len) };
    let fb = unsafe { std::slice::from_raw_parts(b.contents() as *const f32, len) };
    let (mut mag, mut err) = (0.0f32, 0.0f32);
    for i in 0..len {
        assert!(
            fa[i].is_finite() && fb[i].is_finite(),
            "{label}: non-finite at {i}"
        );
        mag = mag.max(fa[i].abs());
        err = err.max((fa[i] - fb[i]).abs());
    }
    assert!(mag > 1e-4, "{label}: degenerate zero output");
    let rel = err / mag;
    assert!(rel < max_rel, "{label}: rel={rel:.3e} >= {max_rel:.3e}");
    rel
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6h_metal_gpu_k6_qkvix_qkvz_0ulp_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut rng = Rng(0xCAFE_BABE);

    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let base_lib = dev
            .new_library_with_source(&stq_msl_for(&cfg), &opts)
            .expect("compile stq.metal");
        let w4_lib = dev
            .new_library_with_source(&wave4_k6_library_src(&cfg), &opts)
            .expect("compile wave4_k6_m6.metal");
        let w6h_lib = dev
            .new_library_with_source(&library(&cfg), &opts)
            .expect("compile wave6h_decode.metal");

        let d = cfg.d;
        let (qastr, qq, qkv, ixd) = (
            cfg.qsa_astr(),
            cfg.qsa_qrows(),
            cfg.qsa_kvrows(),
            cfg.idx_qk_out(),
        );
        let (gproj, gch, gvd) = (cfg.gdn_proj(), cfg.gdn_ch(), cfg.gdn_vd());
        let max_n = qq.max(qkv).max(ixd).max(gch).max(gvd);
        let w_words: Vec<u32> = (0..(d / 16) * (max_n / 16) * 48)
            .map(|_| rng.next_u32())
            .collect();
        let su_h: Vec<u16> = (0..d)
            .map(|_| ((rng.next_u32() & 0x03FF) | 0x3800) as u16)
            .collect();
        let sv_h: Vec<u16> = (0..max_n)
            .map(|_| ((rng.next_u32() & 0x03FF) | 0x3800) as u16)
            .collect();
        let x_f: Vec<f32> = (0..6 * d)
            .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
            .collect();
        let ctl_u: [u32; 8] = [0; 8];
        let b_w = mk_buf(&dev, &w_words);
        let b_su = mk_buf(&dev, &su_h);
        let b_sv = mk_buf(&dev, &sv_h);
        let b_x = mk_buf(&dev, &x_f);
        let b_ctl = mk_buf(&dev, &ctl_u);

        let ab_n = 2 * cfg.gdn_vh;
        let ab_q: Vec<u8> = (0..ab_n * d).map(|_| rng.next_u32() as u8).collect();
        let ab_sb: Vec<u32> = (0..ab_n * (d / 128))
            .map(|_| {
                (((rng.next_u32() & 0x00FF) | 0x3D00) << 16) | ((rng.next_u32() & 0x00FF) | 0x3A00)
            })
            .collect();
        let b_ab_q = mk_buf(&dev, &ab_q);
        let b_ab_sb = mk_buf(&dev, &ab_sb);
        let a8_1_ps = mk_pso(&dev, &base_lib, "k_a8_g128");
        let a8_m_ps = mk_pso(&dev, &base_lib, "k_a8_g128_m");

        let (mut m1_qkv, mut m1_ix, mut m1_gz) = (Vec::new(), Vec::new(), Vec::new());
        for mt in [1usize, 2, 3, 6] {
            let b_y_base = dev.new_buffer(
                (mt * qastr * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let b_ix_base =
                dev.new_buffer((mt * ixd * 4) as u64, MTLResourceOptions::StorageModeShared);
            let b_y_w6h = dev.new_buffer(
                (mt * qastr * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let b_ix_w6h =
                dev.new_buffer((mt * ixd * 4) as u64, MTLResourceOptions::StorageModeShared);
            let lib_for_m = if mt <= 3 { &base_lib } else { &w4_lib };
            let gemv_ps = mk_pso(&dev, lib_for_m, &k6_gemv_name(mt));
            let qkvix_ps = mk_pso(&dev, &w6h_lib, &format!("k_stq_k6_qkvix_w6h_m{mt}"));

            let cb = q.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (n, dst, stride, col_off) in [
                (qq, &b_y_base, qastr, 0usize),
                (qkv, &b_y_base, qastr, qq),
                (qkv, &b_y_base, qastr, qq + qkv),
                (ixd, &b_ix_base, ixd, 0usize),
            ] {
                enc.set_compute_pipeline_state(&gemv_ps);
                enc.set_buffer(0, Some(&b_w), 0);
                enc.set_buffer(1, Some(&b_x), 0);
                enc.set_buffer(2, Some(&b_su), 0);
                enc.set_buffer(3, Some(&b_sv), 0);
                enc.set_buffer(4, Some(dst), 0);
                let dims = [(d / 16) as u32, (n / 16) as u32, mt as u32, stride as u32];
                let opts_u = [col_off as u32, 1, d as u32, 0];
                enc.set_bytes(5, 16, dims.as_ptr() as *const _);
                enc.set_bytes(6, 16, opts_u.as_ptr() as *const _);
                enc.dispatch_thread_groups(
                    MTLSize::new((n / 128) as u64, 1, 1),
                    MTLSize::new(512, 1, 1),
                );
            }
            enc.set_compute_pipeline_state(&qkvix_ps);
            for slot in 0..4u64 {
                enc.set_buffer(slot * 3, Some(&b_w), 0);
                enc.set_buffer(slot * 3 + 1, Some(&b_su), 0);
                enc.set_buffer(slot * 3 + 2, Some(&b_sv), 0);
            }
            enc.set_buffer(12, Some(&b_x), 0);
            enc.set_buffer(13, Some(&b_y_w6h), 0);
            enc.set_buffer(14, Some(&b_ix_w6h), 0);
            enc.set_buffer(15, Some(&b_ctl), 0);
            let desc: [[u32; 4]; 4] = [
                [(qq / 128) as u32, 1, qastr as u32, 0],
                [(qkv / 128) as u32, 1, qastr as u32, qq as u32],
                [(qkv / 128) as u32, 1, qastr as u32, (qq + qkv) as u32],
                [(ixd / 128) as u32, 1 | (1u32 << 16), ixd as u32, 0],
            ];
            let cfg_u: [u32; 4] = [0, 4, 0, 0];
            enc.set_bytes(16, 64, desc.as_ptr() as *const _);
            enc.set_bytes(17, 16, cfg_u.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(((qq + 2 * qkv + ixd) / 128) as u64, 1, 1),
                MTLSize::new(k6_qkvix_threads(mt), 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

            check_eq_u32(
                &b_y_base,
                &b_y_w6h,
                mt * qastr,
                &format!("{} M={mt} qkv", cfg.model_type),
            );
            check_eq_u32(
                &b_ix_base,
                &b_ix_w6h,
                mt * ixd,
                &format!("{} M={mt} ix_qk", cfg.model_type),
            );
            if mt == 1 {
                m1_qkv =
                    unsafe { std::slice::from_raw_parts(b_y_w6h.contents() as *const u32, qastr) }
                        .to_vec();
                m1_ix =
                    unsafe { std::slice::from_raw_parts(b_ix_w6h.contents() as *const u32, ixd) }
                        .to_vec();
            } else {
                let m_qkv =
                    unsafe { std::slice::from_raw_parts(b_y_w6h.contents() as *const u32, qastr) };
                let m_ix =
                    unsafe { std::slice::from_raw_parts(b_ix_w6h.contents() as *const u32, ixd) };
                assert_eq!(m1_qkv.as_slice(), m_qkv, "M=1 != M={mt} tok0 qkv");
                assert_eq!(m1_ix.as_slice(), m_ix, "M=1 != M={mt} tok0 ix_qk");
            }
            eprintln!(
                "W6J2 GPU K6 qkvix {} M={mt}: 0-ULP bit-exact ({} + {} floats)",
                cfg.model_type,
                mt * qastr,
                mt * ixd
            );

            let b_gz_base = dev.new_buffer(
                (mt * gproj * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let b_gz_w6h = dev.new_buffer(
                (mt * gproj * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let qkvz_ps = mk_pso(&dev, &w6h_lib, &format!("k_stq_k6_qkvz_w6h_m{mt}"));
            let cb2 = q.new_command_buffer();
            let enc2 = cb2.new_compute_command_encoder();
            for (n, col_off) in [(gch, 0usize), (gvd, gch)] {
                enc2.set_compute_pipeline_state(&gemv_ps);
                enc2.set_buffer(0, Some(&b_w), 0);
                enc2.set_buffer(1, Some(&b_x), 0);
                enc2.set_buffer(2, Some(&b_su), 0);
                enc2.set_buffer(3, Some(&b_sv), 0);
                enc2.set_buffer(4, Some(&b_gz_base), 0);
                let dims = [(d / 16) as u32, (n / 16) as u32, mt as u32, gproj as u32];
                let opts_u = [col_off as u32, 1, d as u32, 0];
                enc2.set_bytes(5, 16, dims.as_ptr() as *const _);
                enc2.set_bytes(6, 16, opts_u.as_ptr() as *const _);
                enc2.dispatch_thread_groups(
                    MTLSize::new((n / 128) as u64, 1, 1),
                    MTLSize::new(512, 1, 1),
                );
            }
            if mt == 1 {
                enc2.set_compute_pipeline_state(&a8_1_ps);
                enc2.set_buffer(0, Some(&b_ab_q), 0);
                enc2.set_buffer(1, Some(&b_ab_sb), 0);
                enc2.set_buffer(2, Some(&b_x), 0);
                enc2.set_buffer(3, Some(&b_gz_base), 0);
                let adims = [ab_n as u32, d as u32, (gch + gvd) as u32, 0u32];
                enc2.set_bytes(4, 16, adims.as_ptr() as *const _);
                enc2.dispatch_thread_groups(
                    MTLSize::new(ab_n.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            } else {
                enc2.set_compute_pipeline_state(&a8_m_ps);
                enc2.set_buffer(0, Some(&b_ab_q), 0);
                enc2.set_buffer(1, Some(&b_ab_sb), 0);
                enc2.set_buffer(2, Some(&b_x), 0);
                enc2.set_buffer(3, Some(&b_gz_base), 0);
                enc2.set_buffer(4, Some(&b_ctl), 0);
                let adims = [ab_n as u32, d as u32, mt as u32, gproj as u32];
                let aopts = [(gch + gvd) as u32, d as u32, 0u32, 0u32];
                enc2.set_bytes(5, 16, adims.as_ptr() as *const _);
                enc2.set_bytes(6, 16, aopts.as_ptr() as *const _);
                enc2.dispatch_thread_groups(
                    MTLSize::new(ab_n.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            let qz_thr = k6_qkvz_threads(mt);
            let qz_nsg = (qz_thr / 32) as usize;
            enc2.set_compute_pipeline_state(&qkvz_ps);
            for slot in 0..2u64 {
                enc2.set_buffer(slot * 3, Some(&b_w), 0);
                enc2.set_buffer(slot * 3 + 1, Some(&b_su), 0);
                enc2.set_buffer(slot * 3 + 2, Some(&b_sv), 0);
            }
            enc2.set_buffer(6, Some(&b_x), 0);
            enc2.set_buffer(7, Some(&b_gz_w6h), 0);
            enc2.set_buffer(8, Some(&b_ctl), 0);
            enc2.set_buffer(9, Some(&b_ab_q), 0);
            enc2.set_buffer(10, Some(&b_ab_sb), 0);
            let zdesc: [[u32; 4]; 2] = [
                [(gch / 128) as u32, 1, gproj as u32, 0],
                [(gvd / 128) as u32, 1, gproj as u32, gch as u32],
            ];
            let zcfg: [u32; 4] = [0, 2, ab_n as u32, (gch + gvd) as u32];
            enc2.set_bytes(11, 32, zdesc.as_ptr() as *const _);
            enc2.set_bytes(12, 16, zcfg.as_ptr() as *const _);
            enc2.dispatch_thread_groups(
                MTLSize::new(((gch + gvd) / 128 + ab_n.div_ceil(qz_nsg)) as u64, 1, 1),
                MTLSize::new(qz_thr, 1, 1),
            );
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
            check_eq_u32(
                &b_gz_base,
                &b_gz_w6h,
                mt * gproj,
                &format!("{} M={mt} qkvz+ab", cfg.model_type),
            );
            if mt == 1 {
                m1_gz =
                    unsafe { std::slice::from_raw_parts(b_gz_w6h.contents() as *const u32, gproj) }
                        .to_vec();
            } else {
                let m_gz =
                    unsafe { std::slice::from_raw_parts(b_gz_w6h.contents() as *const u32, gproj) };
                assert_eq!(m1_gz.as_slice(), m_gz, "M=1 != M={mt} tok0 qkvz+ab");
            }
            if mt == 6 {
                let sent = f32::from_bits(0x3F34_5678);
                for ctl3 in [0usize, 1, 3] {
                    let live = if ctl3 == 0 { 6 } else { ctl3 };
                    let b_gz_m = mk_buf(&dev, &vec![sent; 6 * gproj]);
                    let b_ctlm = mk_buf(&dev, &[0u32, 0, 0, ctl3 as u32, 0, 0, 0, 0]);
                    let cbm = q.new_command_buffer();
                    let encm = cbm.new_compute_command_encoder();
                    encm.set_compute_pipeline_state(&qkvz_ps);
                    for slot in 0..2u64 {
                        encm.set_buffer(slot * 3, Some(&b_w), 0);
                        encm.set_buffer(slot * 3 + 1, Some(&b_su), 0);
                        encm.set_buffer(slot * 3 + 2, Some(&b_sv), 0);
                    }
                    encm.set_buffer(6, Some(&b_x), 0);
                    encm.set_buffer(7, Some(&b_gz_m), 0);
                    encm.set_buffer(8, Some(&b_ctlm), 0);
                    encm.set_buffer(9, Some(&b_ab_q), 0);
                    encm.set_buffer(10, Some(&b_ab_sb), 0);
                    let zmcfg: [u32; 4] = [1, 2, ab_n as u32, (gch + gvd) as u32];
                    encm.set_bytes(11, 32, zdesc.as_ptr() as *const _);
                    encm.set_bytes(12, 16, zmcfg.as_ptr() as *const _);
                    encm.dispatch_thread_groups(
                        MTLSize::new(((gch + gvd) / 128 + ab_n.div_ceil(qz_nsg)) as u64, 1, 1),
                        MTLSize::new(qz_thr, 1, 1),
                    );
                    encm.end_encoding();
                    cbm.commit();
                    cbm.wait_until_completed();
                    assert_eq!(cbm.status(), MTLCommandBufferStatus::Completed);
                    check_eq_u32(
                        &b_gz_base,
                        &b_gz_m,
                        live * gproj,
                        &format!("{} M=6 masked qkvz+ab ctl3={ctl3}", cfg.model_type),
                    );
                    if live < 6 {
                        let gm = unsafe {
                            std::slice::from_raw_parts(b_gz_m.contents() as *const u32, 6 * gproj)
                        };
                        assert!(gm[live * gproj..].iter().all(|&b| b == sent.to_bits()));
                    }
                }
            }
            eprintln!(
                "W6J2 GPU K6 qkvz+ab {} M={mt}: 0-ULP bit-exact ({} floats, thr={qz_thr})",
                cfg.model_type,
                mt * gproj
            );
        }

        verify_router_and_topk_gpu(&dev, &q, &cfg, &base_lib, &w6h_lib, &b_x, &b_ctl, &mut rng);
        verify_hc2_gpu(&dev, &q, &cfg, &opts, &w6h_lib, &b_ctl, &mut rng);
        ext::verify_wave6j2_fused_gpu(
            &dev, &q, &cfg, &opts, &base_lib, &w4_lib, &w6h_lib, &b_x, &b_ctl, &mut rng,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_router_and_topk_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    base_lib: &Library,
    w6h_lib: &Library,
    b_x: &Buffer,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    let rtr_w: Vec<u16> = (0..cfg.ne * cfg.d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let b_rw = mk_buf(dev, &rtr_w);
    let rs_stride = cfg.ne + 64;
    let b_rs_base = dev.new_buffer(
        (rs_stride * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_rs_w6h = dev.new_buffer(
        (rs_stride * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_eid_base = dev.new_buffer((cfg.topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ew_base = dev.new_buffer((cfg.topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_eid_w6h = dev.new_buffer((cfg.topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ew_w6h = dev.new_buffer((cfg.topk * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ctr = mk_buf(dev, &[0u32; 4]);

    let base_ps = mk_pso(dev, base_lib, "k_rtr_bf16_topk_m1");
    let u4_ps = mk_pso(dev, w6h_lib, "k_rtr_bf16_u4_w6h_m1");
    let topk_ps = mk_pso(dev, w6h_lib, "k_rtr_topk_w6h");

    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let rcfg_base = [rs_stride as u32, 0u32, 0u32, 0u32];
    enc.set_compute_pipeline_state(&base_ps);
    for (i, b) in [
        &b_rw,
        b_x,
        &b_rs_base,
        &b_eid_base,
        &b_ew_base,
        &b_ctr,
        b_ctl,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(7, 16, rcfg_base.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.rtr_tgs() as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );

    let rcfg_w6h = [rs_stride as u32, 0u32, 1u32, 0u32];
    enc.set_compute_pipeline_state(&u4_ps);
    for (i, b) in [&b_rw, b_x, &b_rs_w6h, b_ctl].iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(4, 16, rcfg_w6h.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new(cfg.rtr_tgs() as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );

    enc.set_compute_pipeline_state(&topk_ps);
    for (i, b) in [&b_rs_w6h, &b_eid_w6h, &b_ew_w6h, b_ctl].iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(4, 16, rcfg_w6h.as_ptr() as *const _);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

    check_eq_u32(
        &b_rs_base,
        &b_rs_w6h,
        cfg.ne,
        &format!("{} router rs", cfg.model_type),
    );
    let eb = unsafe { std::slice::from_raw_parts(b_eid_base.contents() as *const u32, cfg.topk) };
    let ew = unsafe { std::slice::from_raw_parts(b_eid_w6h.contents() as *const u32, cfg.topk) };
    assert_eq!(eb, ew, "{} router eid mismatch vs baseline", cfg.model_type);
    check_eq_u32(
        &b_ew_base,
        &b_ew_w6h,
        cfg.topk,
        &format!("{} router ew 0-ULP", cfg.model_type),
    );

    // Row 0: all-ties; Row 1: single NaN logit; Row 2: all-NaN logits (must emit distinct in-bounds IDs & exact uniform weights summing to 1).
    let mut edge_rs = vec![0.25f32; 3 * rs_stride];
    edge_rs[rs_stride + 7] = f32::NAN;
    for v in &mut edge_rs[2 * rs_stride..2 * rs_stride + cfg.ne] {
        *v = f32::NAN;
    }
    let b_ers = mk_buf(dev, &edge_rs);
    let b_eeid = dev.new_buffer(
        (3 * cfg.topk * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_eew = dev.new_buffer(
        (3 * cfg.topk * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let cb2 = q.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(&topk_ps);
    for (i, b) in [&b_ers, &b_eeid, &b_eew, b_ctl].iter().enumerate() {
        enc2.set_buffer(i as u64, Some(b), 0);
    }
    let ecfg = [rs_stride as u32, 0u32, 3u32, 0u32];
    enc2.set_bytes(4, 16, ecfg.as_ptr() as *const _);
    enc2.dispatch_thread_groups(MTLSize::new(3, 1, 1), MTLSize::new(256, 1, 1));
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();
    assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
    let geid = unsafe { std::slice::from_raw_parts(b_eeid.contents() as *const u32, 3 * cfg.topk) };
    let gew = unsafe { std::slice::from_raw_parts(b_eew.contents() as *const f32, 3 * cfg.topk) };
    let uni = 1.0f32 / cfg.topk as f32;
    let want_sum = (0..cfg.topk).fold(0.0f32, |a, _| a + uni);
    for row in 0..3usize {
        let mut seen = std::collections::HashSet::with_capacity(cfg.topk);
        let mut sum = 0.0f32;
        for k in 0..cfg.topk {
            let id = geid[row * cfg.topk + k] as usize;
            let w = gew[row * cfg.topk + k];
            assert!(
                id < cfg.ne,
                "{} edge row={row} OOB eid={id}",
                cfg.model_type
            );
            assert!(
                seen.insert(id),
                "{} edge row={row} duplicate eid={id}",
                cfg.model_type
            );
            assert_eq!(
                id, k,
                "{} edge row={row} expected deterministic id {k}",
                cfg.model_type
            );
            assert_eq!(
                w.to_bits(),
                uni.to_bits(),
                "{} edge row={row} k={k} weight {w} != exact {uni}",
                cfg.model_type
            );
            sum += w;
        }
        assert_eq!(
            sum.to_bits(),
            want_sum.to_bits(),
            "{} edge row={row} weight sum {sum} != exact {want_sum}",
            cfg.model_type
        );
    }
    // Masked M=6, ctl[3]=1: inactive rows 1..5 stay untouched sentinels.
    let sent_u = 0xDEAD_BEEFu32;
    let b_me = mk_buf(dev, &vec![sent_u; 6 * cfg.topk]);
    let b_mw = mk_buf(dev, &vec![f32::from_bits(0x3F12_3456); 6 * cfg.topk]);
    let b_ctl1 = mk_buf(dev, &[0u32, 0, 0, 1, 0, 0, 0, 0]);
    let cb3 = q.new_command_buffer();
    let enc3 = cb3.new_compute_command_encoder();
    enc3.set_compute_pipeline_state(&topk_ps);
    for (i, b) in [&b_rs_w6h, &b_me, &b_mw, &b_ctl1].iter().enumerate() {
        enc3.set_buffer(i as u64, Some(b), 0);
    }
    let mcfg_u = [rs_stride as u32, 1u32, 6u32, 0u32];
    enc3.set_bytes(4, 16, mcfg_u.as_ptr() as *const _);
    enc3.dispatch_thread_groups(MTLSize::new(6, 1, 1), MTLSize::new(256, 1, 1));
    enc3.end_encoding();
    cb3.commit();
    cb3.wait_until_completed();
    let me = unsafe { std::slice::from_raw_parts(b_me.contents() as *const u32, 6 * cfg.topk) };
    let mw = unsafe { std::slice::from_raw_parts(b_mw.contents() as *const u32, 6 * cfg.topk) };
    assert_eq!(&me[..cfg.topk], eb);
    assert!(me[cfg.topk..].iter().all(|&v| v == sent_u));
    assert!(mw[cfg.topk..].iter().all(|&v| v == 0x3F12_3456));
    eprintln!(
        "W6J2 GPU Router+8SG-TopK {} (ne={}, topk={}): 0-ULP bit-exact vs baseline + ties + NaN-safe + masked",
        cfg.model_type, cfg.ne, cfg.topk
    );
}

fn verify_hc2_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    opts: &CompileOptions,
    w6h_lib: &Library,
    b_ctl: &Buffer,
    rng: &mut Rng,
) {
    let (d, fh, low) = (cfg.d, 4 * cfg.d, cfg.hc_lr);
    let hc_lib = dev
        .new_library_with_source(&crate::hc2m16::msl_mma8_for(d, low, cfg.eps), opts)
        .expect("compile hc2 mma8");
    let h_f: Vec<f32> = (0..6 * fh)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
        .collect();
    let wn_u: Vec<u16> = (0..fh)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3F00) as u16)
        .collect();
    let wi_u: Vec<u16> = (0..4 * fh)
        .map(|_| ((rng.next_u32() & 0x80FF) | 0x3B00) as u16)
        .collect();
    let wp_dn: Vec<u32> = (0..(low / 8) * (fh / 32) * 64)
        .map(|_| rng.next_u32())
        .collect();
    let wsb_dn: Vec<u32> = (0..low * (fh / 64))
        .map(|_| {
            (((rng.next_u32() & 0x00FF) | 0x3A00) << 16) | ((rng.next_u32() & 0x00FF) | 0x3A00)
        })
        .collect();
    let wp_up: Vec<u32> = (0..(fh / 8) * (low / 32) * 64)
        .map(|_| rng.next_u32())
        .collect();
    let wsb_up: Vec<u32> = (0..fh * (low / 64))
        .map(|_| {
            (((rng.next_u32() & 0x00FF) | 0x3A00) << 16) | ((rng.next_u32() & 0x00FF) | 0x3A00)
        })
        .collect();
    let (b_h, b_wn, b_wi) = (mk_buf(dev, &h_f), mk_buf(dev, &wn_u), mk_buf(dev, &wi_u));
    let (b_wpd, b_sbd) = (mk_buf(dev, &wp_dn), mk_buf(dev, &wsb_dn));
    let (b_wpu, b_sbu) = (mk_buf(dev, &wp_up), mk_buf(dev, &wsb_up));
    let alloc = |n: usize| dev.new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared);
    let (b_n0, b_blk0, b_p0, b_mix0, b_inj0) = (
        alloc(6 * fh),
        alloc(6 * 64),
        alloc(6 * 16 * low),
        alloc(6 * d),
        alloc(24),
    );
    let (b_n1, b_blk1, b_p1, b_mix1, b_inj1) = (
        alloc(6 * fh),
        alloc(6 * 64),
        alloc(6 * 16 * low),
        alloc(6 * d),
        alloc(24),
    );

    let nd1_ps = mk_pso(dev, &hc_lib, "k_hc2_nd_a8_m1");
    let mo1_ps = mk_pso(dev, &hc_lib, "k_hc2_mo_a8_m1");
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    for t in 0..6u64 {
        enc.set_compute_pipeline_state(&nd1_ps);
        enc.set_buffer(0, Some(&b_h), t * (fh as u64) * 4);
        enc.set_buffer(1, Some(&b_wn), 0);
        enc.set_buffer(2, Some(&b_wi), 0);
        enc.set_buffer(3, Some(&b_wpd), 0);
        enc.set_buffer(4, Some(&b_sbd), 0);
        enc.set_buffer(5, Some(&b_n0), t * (fh as u64) * 4);
        enc.set_buffer(6, Some(&b_blk0), t * 64 * 4);
        enc.set_buffer(7, Some(&b_p0), t * 16 * (low as u64) * 4);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.hc_nd_tgs() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(&mo1_ps);
        enc.set_buffer(0, Some(&b_p0), t * 16 * (low as u64) * 4);
        enc.set_buffer(1, Some(&b_wpu), 0);
        enc.set_buffer(2, Some(&b_sbu), 0);
        enc.set_buffer(3, Some(&b_n0), t * (fh as u64) * 4);
        enc.set_buffer(4, Some(&b_blk0), t * 64 * 4);
        enc.set_buffer(5, Some(&b_mix0), t * (d as u64) * 4);
        enc.set_buffer(6, Some(&b_inj0), t * 4 * 4);
        enc.dispatch_thread_groups(
            MTLSize::new(cfg.hc_mo_tgs() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

    let run_w6h_hc =
        |mt: usize, mask: u32, ctl: &Buffer, out: (&Buffer, &Buffer, &Buffer, &Buffer, &Buffer)| {
            let nd_w = mk_pso(dev, w6h_lib, &format!("k_hc2_nd_a8_w6h_m{mt}"));
            let mo_w = mk_pso(dev, w6h_lib, &format!("k_hc2_mo_a8_w6h_m{mt}"));
            let cb2 = q.new_command_buffer();
            let enc2 = cb2.new_compute_command_encoder();
            enc2.set_compute_pipeline_state(&nd_w);
            for (i, b) in [&b_h, &b_wn, &b_wi, &b_wpd, &b_sbd, out.0, out.1, out.2, ctl]
                .iter()
                .enumerate()
            {
                enc2.set_buffer(i as u64, Some(b), 0);
            }
            enc2.set_bytes(9, 4, &mask as *const u32 as *const _);
            enc2.dispatch_thread_groups(
                MTLSize::new(hc2_nd_tgs(cfg, mt) as u64, 1, 1),
                MTLSize::new(hc2_nd_threads(mt), 1, 1),
            );
            enc2.set_compute_pipeline_state(&mo_w);
            for (i, b) in [out.2, &b_wpu, &b_sbu, out.0, out.1, out.3, out.4, ctl]
                .iter()
                .enumerate()
            {
                enc2.set_buffer(i as u64, Some(b), 0);
            }
            enc2.set_bytes(8, 4, &mask as *const u32 as *const _);
            enc2.dispatch_thread_groups(
                MTLSize::new(hc2_mo_tgs(cfg, mt) as u64, 1, 1),
                MTLSize::new(hc2_mo_threads(mt), 1, 1),
            );
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
        };
    let mut m6_mix_ref: Vec<u32> = Vec::new();
    let mut m1_mix_ref: Vec<u32> = Vec::new();
    let mut m1_inj_ref: Vec<u32> = Vec::new();
    let mut worst_rel = 0.0f32;
    for mt in 1..=6usize {
        run_w6h_hc(mt, 0, b_ctl, (&b_n1, &b_blk1, &b_p1, &b_mix1, &b_inj1));
        worst_rel = worst_rel.max(check_rel_f32(
            &b_mix0,
            &b_mix1,
            mt * d,
            1e-5,
            &format!("{} HC2 M={mt} mix", cfg.model_type),
        ));
        check_rel_f32(
            &b_inj0,
            &b_inj1,
            mt * 4,
            1e-5,
            &format!("{} HC2 M={mt} inj", cfg.model_type),
        );
        let cur = unsafe { std::slice::from_raw_parts(b_mix1.contents() as *const u32, mt * d) };
        let cur_i = unsafe { std::slice::from_raw_parts(b_inj1.contents() as *const u32, mt * 4) };
        if mt == 1 {
            m1_mix_ref = cur.to_vec();
            m1_inj_ref = cur_i.to_vec();
        } else {
            assert_eq!(&cur[..d], &m1_mix_ref[..]);
            assert_eq!(&cur_i[..4], &m1_inj_ref[..]);
        }
        if mt == 6 {
            m6_mix_ref = cur.to_vec();
        }
    }
    let sentinel = f32::from_bits(0x3F67_89AB);
    for ctl3 in [0usize, 1, 3] {
        let live = if ctl3 == 0 { 6 } else { ctl3 };
        let b_n_m = mk_buf(dev, &vec![f32::NAN; 6 * fh]);
        let b_blk_m = mk_buf(dev, &vec![f32::NAN; 6 * 64]);
        let b_p_m = mk_buf(dev, &vec![f32::NAN; 6 * 16 * low]);
        let b_mix_m = mk_buf(dev, &vec![sentinel; 6 * d]);
        let b_inj_m = mk_buf(dev, &vec![sentinel; 24]);
        let b_ctlm = mk_buf(dev, &[0u32, 0, 0, ctl3 as u32, 0, 0, 0, 0]);
        run_w6h_hc(
            6,
            1,
            &b_ctlm,
            (&b_n_m, &b_blk_m, &b_p_m, &b_mix_m, &b_inj_m),
        );
        check_rel_f32(
            &b_mix0,
            &b_mix_m,
            live * d,
            1e-5,
            &format!("{} HC2 m ctl3={ctl3}", cfg.model_type),
        );
        check_rel_f32(
            &b_inj0,
            &b_inj_m,
            live * 4,
            1e-5,
            &format!("{} HC2 m ctl3={ctl3} inj", cfg.model_type),
        );
        let mm = unsafe { std::slice::from_raw_parts(b_mix_m.contents() as *const u32, 6 * d) };
        let im = unsafe { std::slice::from_raw_parts(b_inj_m.contents() as *const u32, 24) };
        assert_eq!(&mm[..live * d], &m6_mix_ref[..live * d]);
        if live < 6 {
            assert!(mm[live * d..].iter().all(|&b| b == sentinel.to_bits()));
            assert!(im[live * 4..].iter().all(|&b| b == sentinel.to_bits()));
        }
    }
    eprintln!(
        "W6K2 GPU HC2 {} M=1..6 unified FP32 MMA8 (max_rel={worst_rel:.3e} < 1e-5, 0-ULP M1==M2..6) + masked ctl[3]=0/1/3 OK",
        cfg.model_type
    );
}
