//! Real Metal GPU parity tests for Wave 6I-1 / 6J-1 FP16-output HC2 MPS prefill and Prof+MPS interleaving.

#[path = "tests_gpu_hc_edge.rs"]
mod hc_edge;

use metal::*;

use super::{
    assert_cb_completed, bind_bufs, buf_from_slice, err_stats, read_f32, try_new_with_mps_ref,
    zbuf, Rng,
};
use crate::hc2m16::wave6_hc::{
    msl_for as w6c_msl_for, DOWN as W6C_DOWN, DOWN_THREADS as W6C_DOWN_TH, MTILE as W6C_MTILE,
    UP as W6C_UP, UP_THREADS as W6C_UP_TH, WR_NORM as W6C_WR_NORM,
    WR_NORM_THREADS as W6C_WR_NORM_TH,
};
use crate::hc2m16::wave6_hc_cfg::HcPfLayout;
use crate::model_cfg::ModelCfg;
use crate::mps_pf::{
    MpsPfScr, K_HC_MIX_INJ, K_HC_SILU, K_HC_UNPACK, K_K6_POST, K_K6_PRE, K_K6_UNPACK,
};

fn pack_mma8(q: &[u8], n: usize, k: usize) -> Vec<[u32; 2]> {
    crate::mma8::repack(q, n, k)
        .chunks_exact(8)
        .map(|c| {
            [
                u32::from_le_bytes(c[..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..].try_into().unwrap()),
            ]
        })
        .collect()
}

fn run_hc2_parity_for_cfg(dev: &Device, q: &CommandQueue, cfg: &ModelCfg, label: &str) {
    let (d, fh, low) = (cfg.d, cfg.h(), cfg.hc_lr);
    let max_m = 512usize;
    let mps = try_new_with_mps_ref(dev, cfg, max_m);
    let (w_f16, inner_f32) = (mps.w_f16.as_ref().unwrap(), mps.inner_f32.as_ref().unwrap());

    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let w6c_lib = dev
        .new_library_with_source(&w6c_msl_for(d, low, cfg.eps), &opts)
        .expect("compile wave6_hc.metal");
    let mk_ps = |name: &str| {
        let f = w6c_lib.get_function(name, None).expect(name);
        dev.new_compute_pipeline_state_with_function(&f)
            .expect(name)
    };
    let ps_wr_norm = mk_ps(W6C_WR_NORM);
    let ps_down = mk_ps(W6C_DOWN);
    let ps_up = mk_ps(W6C_UP);

    let mut rng = Rng(0x61_BC00 ^ (d as u64));
    let wn: Vec<u16> = (0..fh).map(|_| rng.bf16(0.5, 1.5)).collect();
    let wi: Vec<u16> = (0..4 * fh).map(|_| rng.bf16(-0.05, 0.05)).collect();
    let dq: Vec<u8> = (0..low * fh).map(|_| rng.next_u32() as u8).collect();
    let uq: Vec<u8> = (0..fh * low).map(|_| rng.next_u32() as u8).collect();
    let make_sb = |r: &mut Rng, count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| {
                let sc = r.f32(0.001, 0.003);
                let bi = -127.5 * sc * r.f32(0.8, 1.2);
                ((r.bf16(bi, bi) as u32) << 16) | (r.bf16(sc, sc) as u32)
            })
            .collect()
    };
    let dsb = make_sb(&mut rng, low * (fh / 64));
    let usb = make_sb(&mut rng, fh * (low / 64));
    let dwp = pack_mma8(&dq, low, fh);
    let uwp = pack_mma8(&uq, fh, low);

    let (b_wn, b_wi, b_dwp, b_dsb, b_uwp, b_usb) = (
        buf_from_slice(dev, &wn),
        buf_from_slice(dev, &wi),
        buf_from_slice(dev, &dwp),
        buf_from_slice(dev, &dsb),
        buf_from_slice(dev, &uwp),
        buf_from_slice(dev, &usb),
    );
    let h_init: Vec<f32> = (0..max_m * fh).map(|_| rng.f32(-1.2, 1.2)).collect();
    let br_init: Vec<f32> = (0..max_m * d).map(|_| rng.f32(-0.8, 0.8)).collect();
    let pinj_init: Vec<f32> = (0..max_m * 4).map(|_| rng.f32(0.2, 1.8)).collect();
    let (b_br, b_pinj) = (
        buf_from_slice(dev, &br_init),
        buf_from_slice(dev, &pinj_init),
    );

    for &m in &[63usize, 64, 65, 128, 257, 512] {
        for &has_wr in &[false, true] {
            let layout = HcPfLayout::new(d, low, m);
            let (b_h_ref, b_h_mps) = (
                buf_from_slice(dev, &h_init[..m * fh]),
                buf_from_slice(dev, &h_init[..m * fh]),
            );
            let (b_n_ref, b_n_mps) = (
                zbuf(dev, layout.n_bytes as usize),
                zbuf(dev, layout.n_bytes as usize),
            );
            let (b_part_ref, b_part_mps) = (
                zbuf(dev, layout.part_bytes as usize),
                zbuf(dev, layout.part_bytes as usize),
            );
            let (b_blk_ref, b_blk_mps) = (
                zbuf(dev, layout.blk_bytes as usize),
                zbuf(dev, layout.blk_bytes as usize),
            );
            let (b_mixed_ref, b_mixed_mps) = (zbuf(dev, m * d * 4), zbuf(dev, m * d * 4));
            let (b_inj_ref, b_inj_mps) = (zbuf(dev, m * 4 * 4), zbuf(dev, m * 4 * 4));

            let m32 = m as u32;
            let gy = m.div_ceil(W6C_MTILE) as u64;
            let c4 = [m32, has_wr as u32, layout.xg_down_off_f32(), 0u32];

            // 1. Wave 6C reference: wr_norm -> down_h16 -> up_h16
            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&ps_wr_norm);
                bind_bufs(
                    e,
                    &[
                        (&b_h_ref, 0),
                        (&b_br, 0),
                        (&b_pinj, 0),
                        (&b_wn, 0),
                        (&b_wi, 0),
                        (&b_n_ref, 0),
                        (&b_blk_ref, 0),
                    ],
                );
                e.set_bytes(7, 16, c4.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(4, m as u64, 1),
                    MTLSize::new(W6C_WR_NORM_TH as u64, 1, 1),
                );
                e.set_compute_pipeline_state(&ps_down);
                bind_bufs(
                    e,
                    &[
                        (&b_n_ref, 0),
                        (&b_n_ref, layout.xg_down_off),
                        (&b_dwp, 0),
                        (&b_dsb, 0),
                        (&b_part_ref, 0),
                        (&b_part_ref, layout.xg_up_off),
                    ],
                );
                e.set_bytes(6, 4, &m32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((low / 64) as u64, gy, 1),
                    MTLSize::new(W6C_DOWN_TH as u64, 1, 1),
                );
                e.set_compute_pipeline_state(&ps_up);
                bind_bufs(
                    e,
                    &[
                        (&b_part_ref, 0),
                        (&b_part_ref, layout.xg_up_off),
                        (&b_uwp, 0),
                        (&b_usb, 0),
                        (&b_n_ref, 0),
                        (&b_blk_ref, 0),
                        (&b_mixed_ref, 0),
                        (&b_inj_ref, 0),
                    ],
                );
                e.set_bytes(8, 4, &m32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((d / 32) as u64, gy, 1),
                    MTLSize::new(W6C_UP_TH as u64, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_cb_completed(cb, &format!("W6C ref {label} M={m} wr={has_wr}"));
            });

            // 2. Wave 6I-1 / 6J-1 FP16 MPS HC2 on ONE command buffer
            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                {
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(&ps_wr_norm);
                    bind_bufs(
                        e,
                        &[
                            (&b_h_mps, 0),
                            (&b_br, 0),
                            (&b_pinj, 0),
                            (&b_wn, 0),
                            (&b_wi, 0),
                            (&b_n_mps, 0),
                            (&b_blk_mps, 0),
                        ],
                    );
                    e.set_bytes(7, 16, c4.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(4, m as u64, 1),
                        MTLSize::new(W6C_WR_NORM_TH as u64, 1, 1),
                    );
                    e.set_compute_pipeline_state(mps.pipe(K_HC_UNPACK));
                    bind_bufs(e, &[(&b_dwp, 0), (&b_dsb, 0), (w_f16, 0)]);
                    let dims = [low as u32, fh as u32, 0u32, 0u32];
                    e.set_bytes(3, 16, dims.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((fh / 64) as u64, (low / 64) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.end_encoding();
                }
                mps.encode_gemm_nt_f16_f16(
                    cb,
                    (m, low, fh),
                    (&b_n_mps, 0),
                    (w_f16, 0),
                    (inner_f32, 0),
                );
                {
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(mps.pipe(K_HC_SILU));
                    bind_bufs(e, &[(inner_f32, 0), (&b_part_mps, 0)]);
                    e.set_bytes(2, 4, &m32 as *const u32 as *const _);
                    let n8 = (m * low) / 8;
                    e.dispatch_thread_groups(
                        MTLSize::new(n8.div_ceil(256) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.set_compute_pipeline_state(mps.pipe(K_HC_UNPACK));
                    bind_bufs(e, &[(&b_uwp, 0), (&b_usb, 0), (w_f16, 0)]);
                    let dims = [fh as u32, low as u32, 0u32, 0u32];
                    e.set_bytes(3, 16, dims.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((low / 64) as u64, (fh / 64) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.end_encoding();
                }
                mps.encode_gemm_nt_f16_f16(
                    cb,
                    (m, fh, low),
                    (&b_part_mps, 0),
                    (w_f16, 0),
                    (inner_f32, 0),
                );
                {
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(mps.pipe(K_HC_MIX_INJ));
                    bind_bufs(
                        e,
                        &[
                            (inner_f32, 0),
                            (&b_n_mps, 0),
                            (&b_blk_mps, 0),
                            (&b_mixed_mps, 0),
                            (&b_inj_mps, 0),
                        ],
                    );
                    e.set_bytes(5, 4, &m32 as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((d / 4).div_ceil(256) as u64, m as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.end_encoding();
                }
                cb.commit();
                cb.wait_until_completed();
                assert_cb_completed(cb, &format!("W6J HC2 FP16 MPS {label} M={m} wr={has_wr}"));
            });

            let mixed_ref = read_f32(&b_mixed_ref, m * d);
            let mixed_mps = read_f32(&b_mixed_mps, m * d);
            let inj_ref = read_f32(&b_inj_ref, m * 4);
            let inj_mps = read_f32(&b_inj_mps, m * 4);

            let (mix_abs, mix_max, mix_rel, mix_l2) = err_stats(&mixed_mps, &mixed_ref);
            let (inj_abs, inj_max, inj_rel, _) = err_stats(&inj_mps, &inj_ref);
            eprintln!(
                "W6J HC2 FP16 GPU {label:4} d={d} low={low} M={m:3} wr={has_wr:5}: mixed(max={mix_max:.3e} abs={mix_abs:.3e} rel={mix_rel:.3e} l2={mix_l2:.3e}) inj(max={inj_max:.3e} abs={inj_abs:.3e} rel={inj_rel:.3e})"
            );
            assert!(
                mix_max > 1e-2 && inj_max > 1e-2,
                "{label} M={m}: degenerate HC2 output"
            );
            assert!(
                mix_rel < 2e-3 && mix_l2 < 2e-3,
                "{label} M={m} wr={has_wr}: HC2 mixed error out of FP16 tolerance (rel={mix_rel:.3e}, l2={mix_l2:.3e})"
            );
            assert!(
                inj_abs < 1e-6,
                "{label} M={m} wr={has_wr}: HC2 inj mismatch (abs={inj_abs:.3e})"
            );

            // 3. Wave 6J-1 fused HC2 SMAT (K_HC_DOWN_SMAT + K_HC_UP_MIX, zero MPS switch, FP32 before SiLU/sigmoid)
            let b_h_fus = buf_from_slice(&dev, &h_init[..m * fh]);
            let b_n_fus = zbuf(&dev, layout.n_bytes as usize);
            let b_blk_fus = zbuf(&dev, layout.blk_bytes as usize);
            let b_part_fus = zbuf(&dev, layout.part_bytes as usize);
            let b_mixed_fus = zbuf(&dev, m * d * 4);
            let b_inj_fus = zbuf(&dev, m * 4 * 4);
            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&ps_wr_norm);
                bind_bufs(
                    e,
                    &[
                        (&b_h_fus, 0),
                        (&b_br, 0),
                        (&b_pinj, 0),
                        (&b_wn, 0),
                        (&b_wi, 0),
                        (&b_n_fus, 0),
                        (&b_blk_fus, 0),
                    ],
                );
                e.set_bytes(7, 16, c4.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(4, m as u64, 1),
                    MTLSize::new(W6C_WR_NORM_TH as u64, 1, 1),
                );
                let m_tiles = m.div_ceil(32) as u64;
                e.set_compute_pipeline_state(mps.pipe(crate::mps_pf::K_HC_DOWN_SMAT));
                bind_bufs(
                    e,
                    &[
                        (&b_n_fus, 0),
                        (&b_dwp, 0),
                        (&b_dsb, 0),
                        (&b_part_fus, 0),
                        (&mps.xsc_f32, 0),
                    ],
                );
                e.set_bytes(5, 4, &m32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((low / 64) as u64, m_tiles, 1),
                    MTLSize::new(128, 1, 1),
                );
                e.set_compute_pipeline_state(mps.pipe(crate::mps_pf::K_HC_UP_MIX));
                bind_bufs(
                    e,
                    &[
                        (&b_part_fus, 0),
                        (&b_uwp, 0),
                        (&b_usb, 0),
                        (&b_n_fus, 0),
                        (&b_blk_fus, 0),
                        (&b_mixed_fus, 0),
                        (&b_inj_fus, 0),
                        (&mps.xsc_f32, 0),
                    ],
                );
                e.set_bytes(8, 4, &m32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((d / 32) as u64, m_tiles, 1),
                    MTLSize::new(128, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_cb_completed(cb, &format!("W6L HC2 fused {label} M={m} wr={has_wr}"));
            });
            let mixed_fus = read_f32(&b_mixed_fus, m * d);
            let inj_fus = read_f32(&b_inj_fus, m * 4);
            let (fm_abs, _, fm_rel, fm_l2) = err_stats(&mixed_fus, &mixed_ref);
            let (_, _, fmp_rel, fmp_l2) = err_stats(&mixed_fus, &mixed_mps);
            let (fi_abs, _, _, _) = err_stats(&inj_fus, &inj_ref);
            eprintln!(
                "W6L HC2 FUSED    {label:4} d={d} low={low} M={m:3} wr={has_wr:5}: vs_w6c(abs={fm_abs:.3e} rel={fm_rel:.3e} l2={fm_l2:.3e}) vs_unpack(rel={fmp_rel:.3e} l2={fmp_l2:.3e}) inj(abs={fi_abs:.3e})"
            );
            assert!(
                fm_rel < 2e-3 && fm_l2 < 2e-3 && fmp_rel < 2e-3 && fmp_l2 < 2e-3 && fi_abs < 1e-6,
                "{label} M={m} wr={has_wr}: HC2 fused error out of tolerance (rel={fm_rel:.3e}, l2={fm_l2:.3e}, vs_unpack={fmp_rel:.3e}, inj={fi_abs:.3e})"
            );
            // 4. Direct CPU check of `k_hc_w6_wr_norm` outputs (h write-back, xg_down, blkp).
            if m == 64 {
                let h_got = read_f32(&b_h_ref, m * fh);
                let blk_got = read_f32(&b_blk_ref, m * 16);
                let n_raw =
                    unsafe { std::slice::from_raw_parts(b_n_ref.contents() as *const u16, m * fh) };
                let xg_got = unsafe {
                    std::slice::from_raw_parts(
                        (b_n_ref.contents() as *const u8).add(layout.xg_down_off as usize)
                            as *const f32,
                        m * (fh / 64),
                    )
                };
                let (mut xg_err, mut blk_err) = (0.0f32, 0.0f32);
                for t in 0..m {
                    for s in 0..4 {
                        let pi = if has_wr { pinj_init[t * 4 + s] } else { 0.0 };
                        let mut ss = 0.0f64;
                        let mut xv_row = vec![0.0f32; d];
                        for j in 0..d {
                            let idx = t * fh + s * d + j;
                            let exp_h = if has_wr {
                                br_init[t * d + j].mul_add(pi, h_init[idx])
                            } else {
                                h_init[idx]
                            };
                            assert_eq!(
                                h_got[idx].to_bits(),
                                exp_h.to_bits(),
                                "{label} wr_norm h mismatch"
                            );
                            ss += (exp_h as f64) * (exp_h as f64);
                            xv_row[j] = exp_h;
                        }
                        let inv = 1.0f32 / ((ss / d as f64) as f32 + cfg.eps).sqrt();
                        let mut ia = [0.0f64; 4];
                        for g in 0..(d / 64) {
                            let mut gs = 0.0f64;
                            for k in 0..64 {
                                let j = g * 64 + k;
                                let c = s * d + j;
                                let xv = xv_row[j] * inv * f32::from_bits((wn[c] as u32) << 16);
                                gs += crate::stq::f16_to_f32(n_raw[t * fh + c]) as f64;
                                for r in 0..4 {
                                    ia[r] += f32::from_bits((wi[r * fh + c] as u32) << 16) as f64
                                        * xv as f64;
                                }
                            }
                            xg_err = xg_err
                                .max((xg_got[t * (fh / 64) + s * (d / 64) + g] - gs as f32).abs());
                        }
                        for r in 0..4 {
                            blk_err =
                                blk_err.max((blk_got[(t * 4 + s) * 4 + r] - ia[r] as f32).abs());
                        }
                    }
                }
                assert!(
                    xg_err < 1e-4 && blk_err < 1e-4,
                    "{label} wr_norm xg_err={xg_err:e} blk_err={blk_err:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 120 --"]
fn wave6i_metal_gpu_hc2_mps_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    run_hc2_parity_for_cfg(&dev, &q, &ModelCfg::qwen4_35b(), "35B");
    run_hc2_parity_for_cfg(&dev, &q, &ModelCfg::qwen38_125b(), "125B");

    // Subnormal-scale precision guard (sc = 2^-30, byte = 255, bias = 0 -> weight 255*2^-30 = 2.375e-7, nonzero half):
    // verifies fused K_HC_DOWN_SMAT and K_HC_UP_MIX dequantize in FP32 and match K_HC_UNPACK without erasing weights.
    let cfg = ModelCfg::qwen4_35b();
    let (d, fh, low, m) = (cfg.d, cfg.h(), cfg.hc_lr, 64usize);
    let mps = try_new_with_mps_ref(&dev, &cfg, m);
    let (w_f16, inner_f32) = (mps.w_f16.as_ref().unwrap(), mps.inner_f32.as_ref().unwrap());
    let sc_bf16 = (2.0f32.powi(-30).to_bits() >> 16) as u32; // bias = 0 in upper 16 bits
    let b_dwp = buf_from_slice(&dev, &pack_mma8(&vec![255u8; low * fh], low, fh));
    let b_uwp = buf_from_slice(&dev, &pack_mma8(&vec![255u8; fh * low], fh, low));
    let b_dsb = buf_from_slice(&dev, &vec![sc_bf16; low * (fh / 64)]);
    let b_usb = buf_from_slice(&dev, &vec![sc_bf16; fh * (low / 64)]);
    let b_nh = buf_from_slice(&dev, &vec![crate::stq::f32_to_f16(1024.0); m * fh]);
    // Standalone large m_h16=32768.0h & nh=1.0h for UP so subnormal 2^-30 * 255 * 256 * 32768 ~= 2.0 (sigmoid ~= 0.88 vs erased 0.50).
    let b_m_up_in = buf_from_slice(&dev, &vec![crate::stq::f32_to_f16(32_768.0); m * low]);
    let b_nh_up = buf_from_slice(&dev, &vec![crate::stq::f32_to_f16(1.0); m * fh]);
    let b_blk = zbuf(&dev, m * 16 * 4);
    let b_m_fus = zbuf(&dev, m * low * 2);
    let b_m_ref = zbuf(&dev, m * low * 2);
    let b_mix_fus = zbuf(&dev, m * d * 4);
    let b_inj_fus = zbuf(&dev, m * 4 * 4);
    let b_mix_ref = zbuf(&dev, m * d * 4);
    let b_inj_ref = zbuf(&dev, m * 4 * 4);
    let m32 = m as u32;
    let b_msc_ones = buf_from_slice(&dev, &vec![1.0f32; m * (low / 64)]); // per-(token, group) m_sc
    let tg128 = MTLSize::new(128, 1, 1);
    let tg256 = MTLSize::new(256, 1, 1);
    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let mt = m.div_ceil(32) as u64;
        e.set_compute_pipeline_state(mps.pipe(crate::mps_pf::K_HC_DOWN_SMAT));
        bind_bufs(
            e,
            &[
                (&b_nh, 0),
                (&b_dwp, 0),
                (&b_dsb, 0),
                (&b_m_fus, 0),
                (&mps.xsc_f32, 0),
            ],
        );
        e.set_bytes(5, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((low / 64) as u64, mt, 1), tg128);
        e.set_compute_pipeline_state(mps.pipe(crate::mps_pf::K_HC_UP_MIX));
        bind_bufs(
            e,
            &[
                (&b_m_up_in, 0),
                (&b_uwp, 0),
                (&b_usb, 0),
                (&b_nh_up, 0),
                (&b_blk, 0),
                (&b_mix_fus, 0),
                (&b_inj_fus, 0),
                (&b_msc_ones, 0),
            ],
        );
        e.set_bytes(8, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((d / 32) as u64, mt, 1), tg128);
        e.set_compute_pipeline_state(mps.pipe(K_HC_UNPACK));
        bind_bufs(e, &[(&b_dwp, 0), (&b_dsb, 0), (w_f16, 0)]);
        e.set_bytes(3, 16, [low as u32, fh as u32, 0, 0].as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new((fh / 64) as u64, (low / 64) as u64, 1), tg256);
        e.end_encoding();
        mps.encode_gemm_nt_f16_f16(cb, (m, low, fh), (&b_nh, 0), (w_f16, 0), (inner_f32, 0));
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(mps.pipe(K_HC_SILU));
        bind_bufs(e, &[(inner_f32, 0), (&b_m_ref, 0)]);
        e.set_bytes(2, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((m * low / 8).div_ceil(256) as u64, 1, 1),
            tg256,
        );
        e.set_compute_pipeline_state(mps.pipe(K_HC_UNPACK));
        bind_bufs(e, &[(&b_uwp, 0), (&b_usb, 0), (w_f16, 0)]);
        e.set_bytes(3, 16, [fh as u32, low as u32, 0, 0].as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new((low / 64) as u64, (fh / 64) as u64, 1), tg256);
        e.end_encoding();
        mps.encode_gemm_nt_f16_f16(
            cb,
            (m, fh, low),
            (&b_m_up_in, 0),
            (w_f16, 0),
            (inner_f32, 0),
        );
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(mps.pipe(K_HC_MIX_INJ));
        bind_bufs(
            e,
            &[
                (inner_f32, 0),
                (&b_nh_up, 0),
                (&b_blk, 0),
                (&b_mix_ref, 0),
                (&b_inj_ref, 0),
            ],
        );
        e.set_bytes(5, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((d / 4).div_ceil(256) as u64, m as u64, 1),
            tg256,
        );
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, "W6J HC2 subnormal scale 2^-30");
    });
    let rd_f16 = |b: &Buffer, n: usize| -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(b.contents() as *const u16, n) }
            .iter()
            .map(|&h| crate::stq::f16_to_f32(h))
            .collect()
    };
    let (m_fus, m_ref) = (rd_f16(&b_m_fus, m * low), rd_f16(&b_m_ref, m * low));
    let (ma, mr, mrel, _) = err_stats(&m_fus, &m_ref);
    assert!(
        mr > 0.1 && mrel < 2e-3,
        "HC2 down subnormal scale erased: mr={mr:.3e} ma={ma:.3e} rel={mrel:.3e}"
    );
    let (mix_fus, mix_ref) = (read_f32(&b_mix_fus, m * d), read_f32(&b_mix_ref, m * d));
    let (xa, xr, xrel, _) = err_stats(&mix_fus, &mix_ref);
    assert!(
        mix_fus[0] > 0.85 && mix_ref[0] > 0.85 && xrel < 2e-3,
        "HC2 up subnormal scale erased/mismatch: fus0={:.4} ref0={:.4} xr={xr:.3e} xa={xa:.3e} rel={xrel:.3e}",
        mix_fus[0], mix_ref[0]
    );
    eprintln!("W6J HC2 subnormal scale 2^-30: down(max={mr:.3e} rel={mrel:.3e}) up(max={xr:.3e} rel={xrel:.3e})");
    hc_edge::run_hc2_down_overflow_regression(&dev, &q);
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 120 --"]
fn wave6i_metal_gpu_prof_interleaving_smoke() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let cfg = ModelCfg::qwen4_35b();
    let mps = try_new_with_mps_ref(&dev, &cfg, 64);
    let (w_f16, inner_f32) = (mps.w_f16.as_ref().unwrap(), mps.inner_f32.as_ref().unwrap());

    let (m, k, n) = (64usize, 256usize, 128usize);
    let mut rng = Rng(0x61_9900);
    let b_x = buf_from_slice(
        &dev,
        &(0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect::<Vec<_>>(),
    );
    let b_tr = buf_from_slice(
        &dev,
        &(0..(k / 16) * (n / 16) * 96)
            .map(|_| rng.next_u32() as u16)
            .collect::<Vec<_>>(),
    );
    let b_suh = buf_from_slice(
        &dev,
        &(0..k).map(|_| rng.f16(-1.0, 1.0)).collect::<Vec<_>>(),
    );
    let b_svh = buf_from_slice(
        &dev,
        &(0..n).map(|_| rng.f16(-1.0, 1.0)).collect::<Vec<_>>(),
    );
    let (b_xp, b_y) = (zbuf(&dev, m * k * 2), zbuf(&dev, m * n * 4));

    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        let pf = crate::eng::Prof::new(&dev, cb, 64);

        let e1 = pf.next_for_test("G:k_stq_k6_h128_pre_w6i".into());
        e1.set_compute_pipeline_state(mps.pipe(K_K6_PRE));
        bind_bufs(e1, &[(&b_x, 0), (&b_suh, 0), (&b_xp, 0), (&mps.xsc_f32, 0)]);
        let c_pre = [k as u32, m as u32, k as u32, 0u32];
        e1.set_bytes(4, 16, c_pre.as_ptr() as *const _);
        e1.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
        e1.end_encoding();

        let e2 = pf.next_for_test("G:k_stq_k6_unpack_f16_w6i".into());
        e2.set_compute_pipeline_state(mps.pipe(K_K6_UNPACK));
        bind_bufs(e2, &[(&b_tr, 0), (w_f16, 0)]);
        let c_unp = [(k / 16) as u32, (n / 16) as u32, 0u32, (n / 16) as u32];
        e2.set_bytes(2, 16, c_unp.as_ptr() as *const _);
        e2.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, (k / 16) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        e2.end_encoding();

        pf.record_mps_gap("G:k_stq_k6_mps_w6i".into());
        mps.encode_gemm_nt_f16_f32(cb, (m, n, k), (&b_xp, 0), (w_f16, 0), (inner_f32, 0));

        let e3 = pf.next_for_test("G:k_stq_k6_post_h128_w6i".into());
        e3.set_compute_pipeline_state(mps.pipe(K_K6_POST));
        bind_bufs(
            e3,
            &[(inner_f32, 0), (&mps.xsc_f32, 0), (&b_svh, 0), (&b_y, 0)],
        );
        let c_post = [n as u32, m as u32, n as u32, 0u32];
        e3.set_bytes(4, 16, c_post.as_ptr() as *const _);
        e3.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, m.div_ceil(4) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        e3.end_encoding();

        let count = pf.count();
        assert_eq!(count, 3);
        assert!(pf.has_mps_gaps());
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, "W6I Prof+MPS interleaving smoke");

        let dst = zbuf(&dev, 16 * count);
        let rcb = q.new_command_buffer();
        pf.resolve(rcb, count, &dst);
        rcb.commit();
        rcb.wait_until_completed();
        assert_cb_completed(rcb, "W6I Prof+MPS resolve CB");

        let mut names = pf.names.borrow().clone();
        let mut ts = vec![0u64; 2 * count];
        unsafe {
            std::ptr::copy_nonoverlapping(dst.contents() as *const u64, ts.as_mut_ptr(), 2 * count);
        }
        pf.append_mps_gaps(&mut names, &mut ts);
        assert_eq!(
            (names.len(), names[3].as_str()),
            (4, "G:k_stq_k6_mps_w6i[gap_est]")
        );
        assert!(crate::mps_pf::ffi::try_new_private_buffer(&dev, 0, "zero").is_err());
        assert!(crate::mps_pf::ffi::try_new_private_buffer(&dev, 1u64 << 60, "oom").is_err());
        assert!(
            ts[6] > 0 && ts[7] >= ts[6],
            "invalid MPS gap ts: {:?}",
            &ts[6..8]
        );
        let y_max = read_f32(&b_y, m * n)
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(y_max > 1e-2, "degenerate prof smoke y_max={y_max}");
        let ticks = ts[7].saturating_sub(ts[6]);
        eprintln!(
            "W6I Prof+MPS smoke: dispatches={} mps_gap_ticks={ticks} y_max={y_max:.3e}",
            names.len()
        );
    });
}

/// Metal GPU parity test for `k_a8_h16_pf_w6i` (`gs=64` & `gs=128`, non-multiple-of-64 `M` & `N`,
/// non-zero `y_col_off`) against exact FP64 CPU reference.
#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 120 --"]
fn wave6i_metal_gpu_a8_h16_pf_parity() {
    metal::objc::rc::autoreleasepool(|| {
        let dev = Device::system_default().expect("Apple Silicon Metal device");
        let q = dev.new_command_queue();
        let cfg = ModelCfg::qwen4_35b();
        let mps = MpsPfScr::try_new(&dev, &cfg, 512).expect("MpsPfScr 35B");
        for &(label, m, k, n, gs, y_col_off) in &[
            (
                "ab_g128_m64",
                64usize,
                2048usize,
                64usize,
                128usize,
                128usize,
            ),
            ("ab_g128_m257", 257, 2048, 96, 128, 64),
            ("ple_g64_m257", 257, 2048, 320, 64, 0),
        ] {
            let mut rng = Rng(0xA816_0001 ^ (m as u64) ^ ((n as u64) << 16));
            let ng = k / gs;
            let x_stride = k + 64;
            let y_stride = n + y_col_off + 64;
            let qs: Vec<u8> = (0..n * k).map(|_| rng.next_u32() as u8).collect();
            let sb: Vec<u32> = (0..n * ng)
                .map(|_| {
                    let sc = rng.f32(0.002, 0.008);
                    let bi = -127.5 * sc * rng.f32(0.8, 1.2);
                    ((rng.bf16(bi, bi) as u32) << 16) | (rng.bf16(sc, sc) as u32)
                })
                .collect();
            let mut x = vec![0.0f32; m * x_stride];
            for t in 0..m {
                for j in 0..k {
                    x[t * x_stride + j] = rng.f32(-1.5, 1.5);
                }
            }
            let b_q = buf_from_slice(&dev, &qs);
            let b_sb = buf_from_slice(&dev, &sb);
            let b_x = buf_from_slice(&dev, &x);
            let sentinel = -777.25f32;
            let b_y = buf_from_slice(&dev, &vec![sentinel; m * y_stride]);
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(mps.pipe(crate::mps_pf::K_A8_H16_PF));
            bind_bufs(e, &[(&b_q, 0), (&b_sb, 0), (&b_x, 0), (&b_y, 0)]);
            let gs_shift: u32 = if gs == 64 { 6 } else { 7 };
            let dims = [n as u32, k as u32, m as u32, y_stride as u32];
            let opts = [y_col_off as u32, x_stride as u32, gs_shift, 0u32];
            e.set_bytes(4, 16, dims.as_ptr() as *const _);
            e.set_bytes(5, 16, opts.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(64) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_cb_completed(cb, label);
            let got = read_f32(&b_y, m * y_stride);
            let (mut max_abs, mut max_ref) = (0.0f64, 0.0f64);
            for t in 0..m {
                for c in 0..y_col_off {
                    assert_eq!(got[t * y_stride + c].to_bits(), sentinel.to_bits());
                }
                for c in (y_col_off + n)..y_stride {
                    assert_eq!(got[t * y_stride + c].to_bits(), sentinel.to_bits());
                }
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for j in 0..k {
                        let wv = sb[r * ng + j / gs];
                        let sc = f32::from_bits(wv << 16) as f64;
                        let bi = f32::from_bits(wv & 0xFFFF_0000) as f64;
                        let w = (qs[r * k + j] as f64) * sc + bi;
                        acc += w * (x[t * x_stride + j] as f64);
                    }
                    let g = got[t * y_stride + y_col_off + r] as f64;
                    assert!(g.is_finite(), "{label} non-finite at ({t}, {r})");
                    max_abs = max_abs.max((g - acc).abs());
                    max_ref = max_ref.max(acc.abs());
                }
            }
            let max_rel = max_abs / max_ref.max(1e-12);
            eprintln!(
                "W6J-1 A8 H16 GPU {label:13}: max_ref={max_ref:.3e} max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
            );
            assert!(max_ref > 1e-1, "{label}: degenerate ref {max_ref}");
            assert!(max_rel < 2e-3, "{label}: max_rel={max_rel:.3e} >= 2e-3");
        }
    });
}
