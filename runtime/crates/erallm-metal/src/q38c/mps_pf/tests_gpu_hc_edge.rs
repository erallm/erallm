//! Major 3 Metal GPU regression test (Astra R1): internal `m_h16` FP16 overflow between
//! `k_hc_down_smat_w6i` and `k_hc_up_mix_inj_w6i` (35B DOWN row with 8,192 activations of `1.0`,
//! dequantized DOWN weights of `64.0` -> `SiLU(131072)` after `0.25` scale, and zero/small/mixed UP weights).

use metal::*;

use crate::model_cfg::ModelCfg;
use crate::mps_pf::tests_gpu::{
    assert_cb_completed, bind_bufs, buf_from_slice, err_stats, read_f32, zbuf,
};
use crate::mps_pf::{MpsPfScr, K_HC_DOWN_SMAT, K_HC_UP_MIX};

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

pub(super) fn run_hc2_down_overflow_regression(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (d, fh, low, m) = (cfg.d, cfg.h(), cfg.hc_lr, 64usize);
    assert_eq!((d, fh, low), (2048, 8192, 256));
    let mps = MpsPfScr::try_new(dev, &cfg, m).expect("MpsPfScr 35B");
    let bf16 = |x: f32| (x.to_bits() >> 16) as u32;
    let sc1_bf16 = bf16(1.0); // scale=1.0, bias=0.0 -> fma(q, 1.0, 0.0) = float(q)
    let m32 = m as u32;
    let m_tiles = m.div_ceil(32) as u64;
    let tg128 = MTLSize::new(128, 1, 1);

    let b_n1 = buf_from_slice(dev, &vec![crate::stq::f32_to_f16(1.0); m * fh]);
    let b_n0 = zbuf(dev, m * fh * 2);
    let b_blk = zbuf(dev, m * 16 * 4);
    let b_dwp = buf_from_slice(dev, &pack_mma8(&vec![64u8; low * fh], low, fh));
    let b_dsb = buf_from_slice(dev, &vec![sc1_bf16; low * (fh / 64)]);
    let b_part = zbuf(dev, m * low * 2);

    // Case A (Astra exact): 8,192 activations of 1.0, DOWN weights = 64.0 (SiLU(131072)), UP weights = 0.0.
    // Test both nh=0.0 (mixed=0.0 exact) and shared nh=1.0 (up=0 -> sigmoid(0)=0.5 -> mixed=0.5 exact).
    let b_uwp_zero = buf_from_slice(dev, &pack_mma8(&vec![0u8; fh * low], fh, low));
    let b_usb_zero = zbuf(dev, fh * (low / 64) * 4);
    for (tag, b_nh_up, want_mixed) in [("nh0", &b_n0, 0.0f32), ("nh1", &b_n1, 0.5f32)] {
        let b_mix = buf_from_slice(dev, &vec![f32::NAN; m * d]);
        let b_inj = zbuf(dev, m * 4 * 4);
        metal::objc::rc::autoreleasepool(|| {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(mps.pipe(K_HC_DOWN_SMAT));
            bind_bufs(
                e,
                &[
                    (&b_n1, 0),
                    (&b_dwp, 0),
                    (&b_dsb, 0),
                    (&b_part, 0),
                    (&mps.xsc_f32, 0),
                ],
            );
            e.set_bytes(5, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new((low / 64) as u64, m_tiles, 1), tg128);
            e.set_compute_pipeline_state(mps.pipe(K_HC_UP_MIX));
            bind_bufs(
                e,
                &[
                    (&b_part, 0),
                    (&b_uwp_zero, 0),
                    (&b_usb_zero, 0),
                    (b_nh_up, 0),
                    (&b_blk, 0),
                    (&b_mix, 0),
                    (&b_inj, 0),
                    (&mps.xsc_f32, 0),
                ],
            );
            e.set_bytes(8, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new((d / 32) as u64, m_tiles, 1), tg128);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_cb_completed(cb, &format!("Major3 HC2 overflow zero-UP {tag}"));
        });
        let got = read_f32(&b_mix, m * d);
        for (i, &v) in got.iter().enumerate() {
            assert!(
                v.is_finite() && (v - want_mixed).abs() < 1e-6,
                "Major3 zero-UP {tag} idx={i}: got={v} want={want_mixed}"
            );
        }
    }

    // Case B (heterogeneous gg scales + nonzero small UP weights): gg=0 has SiLU(131072) (tile_sc=4.0),
    // gg=1..3 have SiLU(2048) (tile_sc=1.0); UP weight = 2^-24 across all 256 cols -> exact parity vs FP64.
    let mut dq_mix = vec![1u8; low * fh]; // gg=1..3: 8192 * 1 * 0.25 = 2048 -> SiLU(2048) = 2048 (tile_sc=1)
    for r in 0..64 {
        for c in 0..fh {
            dq_mix[r * fh + c] = 64u8; // gg=0: 8192 * 64 * 0.25 = 131072 -> tile_sc=4
        }
    }
    let b_dwp_mix = buf_from_slice(dev, &pack_mma8(&dq_mix, low, fh));
    let w_up = 2.0f32.powi(-24);
    let b_uwp_nz = buf_from_slice(dev, &pack_mma8(&vec![1u8; fh * low], fh, low));
    let b_usb_nz = buf_from_slice(dev, &vec![bf16(w_up); fh * (low / 64)]);
    let b_mix_nz = zbuf(dev, m * d * 4);
    let b_inj_nz = zbuf(dev, m * 4 * 4);
    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(mps.pipe(K_HC_DOWN_SMAT));
        bind_bufs(
            e,
            &[
                (&b_n1, 0),
                (&b_dwp_mix, 0),
                (&b_dsb, 0),
                (&b_part, 0),
                (&mps.xsc_f32, 0),
            ],
        );
        e.set_bytes(5, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((low / 64) as u64, m_tiles, 1), tg128);
        e.set_compute_pipeline_state(mps.pipe(K_HC_UP_MIX));
        bind_bufs(
            e,
            &[
                (&b_part, 0),
                (&b_uwp_nz, 0),
                (&b_usb_nz, 0),
                (&b_n1, 0),
                (&b_blk, 0),
                (&b_mix_nz, 0),
                (&b_inj_nz, 0),
                (&mps.xsc_f32, 0),
            ],
        );
        e.set_bytes(8, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((d / 32) as u64, m_tiles, 1), tg128);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, "Major3 HC2 overflow mixed-scale UP");
    });
    // Exact FP64 reference: up = (64 * 131072 + 192 * 2048) * 2^-24 = (8388608 + 393216) / 16777216 = 0.5234375
    let up_ref = ((64.0f64 * 131_072.0) + (192.0f64 * 2048.0)) * (w_up as f64);
    let mix_ref = (1.0 / (1.0 + (-up_ref).exp())) as f32;
    let got_nz = read_f32(&b_mix_nz, m * d);
    let (ma, mr, mrel, _) = err_stats(&got_nz, &vec![mix_ref; m * d]);
    eprintln!(
        "W6L-1 Major3 HC2 overflow regression: zero-UP=exact(0.0/0.5) mixed-gg(got0={:.6} ref={mix_ref:.6} rel={mrel:.3e})",
        got_nz[0]
    );
    assert!(
        mr > 0.6 && mrel < 1e-3 && ma < 1e-3,
        "Major3 mixed-scale mismatch: got0={} ref={mix_ref} rel={mrel:.3e}",
        got_nz[0]
    );
    run_hc2_group_scale_regression(dev, q);
}

/// Astra R2 Major 1: per-(token, group) FP32 `m_sc` (FH=8192). Even rows: n=32768 -> group 0 = SiLU(2^41)
/// (scale 2^26), group 1 = SiLU(32768) (scale 1.0); odd rows: n=65504 -> group 0 scale 65504*2^11, group 1
/// = SiLU(65504) (scale 65504/32768). UP weight 2^-15 only on column 64 (group 1) -> exact logits 1.0 / 1.999,
/// erased to 0.0 by any FP16 `m_sc[gg] / row_sc` narrowing (2^-26 < FP16 min subnormal).
fn run_hc2_group_scale_regression(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (d, fh, low, m) = (cfg.d, cfg.h(), cfg.hc_lr, 64usize);
    let mps = MpsPfScr::try_new(dev, &cfg, m).expect("MpsPfScr 35B");
    let bf16 = |x: f32| (x.to_bits() >> 16) as u32;
    let (m32, m_tiles, tg128) = (m as u32, m.div_ceil(32) as u64, MTLSize::new(128, 1, 1));
    let n_val = |r: usize| if r % 2 == 0 { 32768.0f32 } else { 65504.0 };
    let n: Vec<u16> = (0..m * fh)
        .map(|i| crate::stq::f32_to_f16(n_val(i / fh)))
        .collect();
    let dq: Vec<u8> = (0..low * fh).map(|i| u8::from(i / fh < 128)).collect();
    let dsb: Vec<u32> = (0..low * (fh / 64))
        .map(|i| match i / (fh / 64) {
            0..=63 => bf16(32768.0),
            64..=127 => bf16(2.0f32.powi(-11)),
            _ => 0,
        })
        .collect();
    let uq: Vec<u8> = (0..fh * low).map(|i| u8::from(i % low == 64)).collect();
    let usb = vec![bf16(2.0f32.powi(-15)); fh * (low / 64)];
    let (b_n, b_nh) = (
        buf_from_slice(dev, &n),
        buf_from_slice(dev, &vec![crate::stq::f32_to_f16(1.0); m * fh]),
    );
    let (b_dwp, b_dsb) = (
        buf_from_slice(dev, &pack_mma8(&dq, low, fh)),
        buf_from_slice(dev, &dsb),
    );
    let (b_uwp, b_usb) = (
        buf_from_slice(dev, &pack_mma8(&uq, fh, low)),
        buf_from_slice(dev, &usb),
    );
    let (b_part, b_blk) = (zbuf(dev, m * low * 2), zbuf(dev, m * 16 * 4));
    let (b_mix, b_inj) = (
        buf_from_slice(dev, &vec![f32::NAN; m * d]),
        zbuf(dev, m * 4 * 4),
    );
    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(mps.pipe(K_HC_DOWN_SMAT));
        bind_bufs(
            e,
            &[
                (&b_n, 0),
                (&b_dwp, 0),
                (&b_dsb, 0),
                (&b_part, 0),
                (&mps.xsc_f32, 0),
            ],
        );
        e.set_bytes(5, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((low / 64) as u64, m_tiles, 1), tg128);
        e.set_compute_pipeline_state(mps.pipe(K_HC_UP_MIX));
        let up = [
            &b_part,
            &b_uwp,
            &b_usb,
            &b_nh,
            &b_blk,
            &b_mix,
            &b_inj,
            &mps.xsc_f32,
        ];
        bind_bufs(e, &up.map(|b| (&**b, 0u64)));
        e.set_bytes(8, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((d / 32) as u64, m_tiles, 1), tg128);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, "R2 Major1 HC2 per-(token, group) m_sc");
    });
    // m_h16 = SiLU / m_sc[r, gg]: groups 0 and 1 both stage exactly 32768 on every row; groups 2..3 stay 0.
    let part = unsafe { std::slice::from_raw_parts(b_part.contents() as *const u16, m * low) };
    for r in 0..m {
        for j in [0usize, 63, 64, 127, 128, 255] {
            let want = if j < 128 { 0x7800u16 } else { 0 };
            assert_eq!(part[r * low + j], want, "R2 Major1 m_h16[{r}, {j}]");
        }
    }
    let sig = |z: f64| (1.0 / (1.0 + (-z).exp())) as f32;
    let (want_even, want_odd) = (sig(1.0), sig(65504.0 / 32768.0));
    let got = read_f32(&b_mix, m * d);
    for (i, &v) in got.iter().enumerate() {
        let want = if (i / d) % 2 == 0 {
            want_even
        } else {
            want_odd
        };
        assert!(
            (v - want).abs() < 2e-6,
            "R2 Major1 group-scale erasure idx={i}: got={v} want={want} (erased -> 0.5)"
        );
    }
    eprintln!(
        "W6L-1 R2 Major1 HC2 per-(token, group) m_sc: even got={:.7} want={want_even:.7} | odd got={:.7} want={want_odd:.7}",
        got[0],
        got[d]
    );
}

fn gpu_cb_ms(cb: &CommandBufferRef) -> f64 {
    use metal::foreign_types::ForeignTypeRef;
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    let obj = cb.as_ptr() as *mut Object;
    let (a, b): (f64, f64) = unsafe { (msg_send![obj, GPUStartTime], msg_send![obj, GPUEndTime]) };
    (b - a) * 1e3
}

#[test]
#[ignore = "Metal GPU timing bench; run under qrun.sh gpu --timeout 120 --"]
fn wave6l1_hc2_smat_gpu_timing() {
    use crate::hc2m16::wave6_hc::{
        msl_for as w6c_msl_for, DOWN as W6C_DOWN, DOWN_THREADS as W6C_DOWN_TH, MTILE as W6C_MTILE,
        UP as W6C_UP, UP_THREADS as W6C_UP_TH,
    };
    use crate::hc2m16::wave6_hc_cfg::HcPfLayout;
    use crate::mps_pf::tests_gpu::Rng;

    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    for (label, cfg, calls_per_step) in [
        ("35B", ModelCfg::qwen4_35b(), 80.0f64),
        ("125B", ModelCfg::qwen38_125b(), 120.0f64),
    ] {
        let (d, fh, low, m) = (cfg.d, cfg.h(), cfg.hc_lr, 4096usize);
        let mps = MpsPfScr::try_new(&dev, &cfg, m).expect("MpsPfScr");
        let w6c_lib = dev
            .new_library_with_source(&w6c_msl_for(d, low, cfg.eps), &opts)
            .unwrap();
        let ps_down_ref = dev
            .new_compute_pipeline_state_with_function(
                &w6c_lib.get_function(W6C_DOWN, None).unwrap(),
            )
            .unwrap();
        let ps_up_ref = dev
            .new_compute_pipeline_state_with_function(&w6c_lib.get_function(W6C_UP, None).unwrap())
            .unwrap();
        let mut rng = Rng(0xBC2_7117 ^ (d as u64));
        let dq: Vec<u8> = (0..low * fh).map(|_| rng.next_u32() as u8).collect();
        let uq: Vec<u8> = (0..fh * low).map(|_| rng.next_u32() as u8).collect();
        let make_sb = |r: &mut Rng, count: usize| -> Vec<u32> {
            (0..count)
                .map(|_| {
                    let sc = r.f32(0.001, 0.003);
                    let bi = -127.5 * sc;
                    ((r.bf16(bi, bi) as u32) << 16) | (r.bf16(sc, sc) as u32)
                })
                .collect()
        };
        let b_dwp = buf_from_slice(&dev, &pack_mma8(&dq, low, fh));
        let b_uwp = buf_from_slice(&dev, &pack_mma8(&uq, fh, low));
        let b_dsb = buf_from_slice(&dev, &make_sb(&mut rng, low * (fh / 64)));
        let b_usb = buf_from_slice(&dev, &make_sb(&mut rng, fh * (low / 64)));
        let layout = HcPfLayout::new(d, low, m);
        let b_n = zbuf(&dev, layout.n_bytes as usize);
        let b_part = zbuf(&dev, layout.part_bytes as usize);
        let b_blk = zbuf(&dev, layout.blk_bytes as usize);
        let (b_mixed, b_inj) = (zbuf(&dev, m * d * 4), zbuf(&dev, m * 4 * 4));
        let m32 = m as u32;
        let run_ref = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let gy = m.div_ceil(W6C_MTILE) as u64;
            e.set_compute_pipeline_state(&ps_down_ref);
            bind_bufs(
                e,
                &[
                    (&b_n, 0),
                    (&b_n, layout.xg_down_off),
                    (&b_dwp, 0),
                    (&b_dsb, 0),
                    (&b_part, 0),
                    (&b_part, layout.xg_up_off),
                ],
            );
            e.set_bytes(6, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((low / 64) as u64, gy, 1),
                MTLSize::new(W6C_DOWN_TH as u64, 1, 1),
            );
            e.set_compute_pipeline_state(&ps_up_ref);
            bind_bufs(
                e,
                &[
                    (&b_part, 0),
                    (&b_part, layout.xg_up_off),
                    (&b_uwp, 0),
                    (&b_usb, 0),
                    (&b_n, 0),
                    (&b_blk, 0),
                    (&b_mixed, 0),
                    (&b_inj, 0),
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
            gpu_cb_ms(cb)
        };
        let run_new = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let mt = m.div_ceil(32) as u64;
            e.set_compute_pipeline_state(mps.pipe(K_HC_DOWN_SMAT));
            bind_bufs(
                e,
                &[
                    (&b_n, 0),
                    (&b_dwp, 0),
                    (&b_dsb, 0),
                    (&b_part, 0),
                    (&mps.xsc_f32, 0),
                ],
            );
            e.set_bytes(5, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((low / 64) as u64, mt, 1),
                MTLSize::new(128, 1, 1),
            );
            e.set_compute_pipeline_state(mps.pipe(K_HC_UP_MIX));
            bind_bufs(
                e,
                &[
                    (&b_part, 0),
                    (&b_uwp, 0),
                    (&b_usb, 0),
                    (&b_n, 0),
                    (&b_blk, 0),
                    (&b_mixed, 0),
                    (&b_inj, 0),
                    (&mps.xsc_f32, 0),
                ],
            );
            e.set_bytes(8, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((d / 32) as u64, mt, 1),
                MTLSize::new(128, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            gpu_cb_ms(cb)
        };
        for _ in 0..3 {
            let _ = run_ref();
            let _ = run_new();
        }
        let (mut tr, mut tn) = (Vec::with_capacity(11), Vec::with_capacity(11));
        for _ in 0..11 {
            tr.push(run_ref());
            tn.push(run_new());
        }
        tr.sort_by(|a, b| a.total_cmp(b));
        tn.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "W6L-1 HC2 timing {label:4} M=4096: w6c={:.3}ms w6l1={:.3}ms ({:.2}x) | {:.0}-call: w6c={:.1}ms w6l1={:.1}ms",
            tr[5], tn[5], tr[5] / tn[5], calls_per_step, tr[5] * calls_per_step, tn[5] * calls_per_step
        );
    }
}
