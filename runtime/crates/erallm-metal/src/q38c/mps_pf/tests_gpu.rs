//! Real Metal GPU parity tests for ADR-0003 Wave 6I-1 (`ERALLM_METAL_WAVE6_MPS_PF=1`):
//! 1. STQ K6 MPS (`k_stq_k6_h128_pre_w6i -> k_stq_k6_unpack_f16_w6i -> MPS -> k_stq_k6_post_h128_w6i`)
//!    vs exact FP64 CPU reference across 35B (`2048x8192`, `2048x4096`, `4096x2048`, `2048x512`)
//!    and 125B (`2560x6144`) shapes, `M in {64, 256, 513}`, `x_ksliced=0/1`, and non-zero `y_col_off`.
//! 2. HC2 MPS (`k_hc_w6_wr_norm -> k_hc_unpack_a8_f16_w6i -> MPS -> k_hc_w6i_silu_h16 ->
//!    k_hc_unpack_a8_f16_w6i -> MPS -> k_hc_w6i_mix_inj`) vs Wave 6C (`k_hc_w6_down_h16` +
//!    `k_hc_w6_up_h16`) across 35B (`d=2048, low=256`) and 125B (`d=2560, low=320`),
//!    `M in {64, 257, 512}`, both `wr=false` and `wr=true`.
//!
//! Marked `#[ignore]` so 0-GPU CI stays 0-GPU; run under `qrun.sh gpu --timeout 120 --`:
//! `cargo test -p erallm-metal --lib mps_pf::tests_gpu -- --ignored --nocapture`.

use metal::foreign_types::ForeignTypeRef;
use metal::objc::runtime::Object;
use metal::objc::{msg_send, sel, sel_impl};
use metal::*;

use super::{k6_use_smat, MpsPfScr, K_K6_POST, K_K6_PRE, K_K6_SMAT, K_K6_UNPACK};
use crate::model_cfg::ModelCfg;
use crate::stq::{f16_to_f32, f32_to_f16, h128_inplace_f64, tiles_inner};

#[path = "tests_gpu_hc.rs"]
mod hc_and_prof;
#[path = "tests_gpu_pre_sg.rs"]
mod pre_sg;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u32() as f32) * (1.0 / (u32::MAX as f32)))
    }
    fn bf16(&mut self, lo: f32, hi: f32) -> u16 {
        (self.f32(lo, hi).to_bits() >> 16) as u16
    }
    fn f16(&mut self, lo: f32, hi: f32) -> u16 {
        f32_to_f16(self.f32(lo, hi))
    }
}

fn buf_from_slice<T: Copy>(dev: &Device, data: &[T]) -> Buffer {
    let n = std::mem::size_of_val(data);
    let b = dev.new_buffer(n.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, n)
    };
    b
}

fn zbuf(dev: &Device, bytes: usize) -> Buffer {
    let n = bytes.max(16);
    let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
    unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, n) };
    b
}

fn bind_bufs(e: &ComputeCommandEncoderRef, bufs: &[(&BufferRef, u64)]) {
    for (i, &(b, o)) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), o);
    }
}

fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    unsafe { std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), len) };
    out
}

fn cb_error_desc(cb: &CommandBufferRef) -> String {
    unsafe {
        let obj = cb.as_ptr() as *mut Object;
        let err: *mut Object = msg_send![obj, error];
        if err.is_null() {
            return "none".to_string();
        }
        let desc: *mut Object = msg_send![err, localizedDescription];
        if desc.is_null() {
            return "unknown NSError".to_string();
        }
        let cstr: *const std::ffi::c_char = msg_send![desc, UTF8String];
        if cstr.is_null() {
            return "non-UTF8 NSError".to_string();
        }
        std::ffi::CStr::from_ptr(cstr)
            .to_string_lossy()
            .into_owned()
    }
}

fn assert_cb_completed(cb: &CommandBufferRef, label: &str) {
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{label}: Metal CB failed: status={:?} error={}",
        cb.status(),
        cb_error_desc(cb)
    );
}

/// Exact FP64 CPU reference for STQ K6 dense matmul:
/// `y[t, o] = (H128(H128(x[t] * suh) @ W_inner)[o]) * svh[o]`.
/// Algebraically identical to `x @ dense_decode_f64(tr, suh, svh, it, ot, 96)`.
fn cpu_k6_ref_f64(
    x: &[f32],
    x_stride: usize,
    tr: &[u16],
    suh: &[u16],
    svh: &[u16],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    use rayon::prelude::*;

    let it = k / 16;
    let ot = n / 16;
    let inner_bits = tiles_inner(tr, it, ot, 96);
    let w_inner: Vec<f64> = inner_bits.iter().map(|&b| f16_to_f32(b) as f64).collect();
    let su: Vec<f64> = suh.iter().map(|&b| f16_to_f32(b) as f64).collect();
    let sv: Vec<f64> = svh.iter().map(|&b| f16_to_f32(b) as f64).collect();

    let mut xh = vec![0.0f64; m * k];
    xh.par_chunks_exact_mut(k).enumerate().for_each(|(t, row)| {
        let xr = &x[t * x_stride..t * x_stride + k];
        for i in 0..k {
            row[i] = xr[i] as f64 * su[i];
        }
        h128_inplace_f64(row);
    });

    // Transpose W_inner [K, N] -> Wt [N, K] for cache-friendly dot products.
    let mut wt = vec![0.0f64; n * k];
    for i in 0..k {
        let src = &w_inner[i * n..(i + 1) * n];
        for o in 0..n {
            wt[o * k + i] = src[o];
        }
    }

    let mut out = vec![0.0f32; m * n];
    out.par_chunks_exact_mut(n)
        .enumerate()
        .for_each(|(t, out_row)| {
            let xr = &xh[t * k..(t + 1) * k];
            let mut row_buf = vec![0.0f64; n];
            for o in 0..n {
                let wr = &wt[o * k..(o + 1) * k];
                let mut acc0 = 0.0f64;
                let mut acc1 = 0.0f64;
                let mut acc2 = 0.0f64;
                let mut acc3 = 0.0f64;
                let mut i = 0;
                while i < k {
                    acc0 += xr[i] * wr[i];
                    acc1 += xr[i + 1] * wr[i + 1];
                    acc2 += xr[i + 2] * wr[i + 2];
                    acc3 += xr[i + 3] * wr[i + 3];
                    i += 4;
                }
                row_buf[o] = (acc0 + acc1) + (acc2 + acc3);
            }
            h128_inplace_f64(&mut row_buf);
            for o in 0..n {
                out_row[o] = (row_buf[o] * sv[o]) as f32;
            }
        });
    out
}

/// Convert row-major `x[m, k]` into K-sliced `[k/1024][m][1024]`.
fn to_ksliced(x: &[f32], x_stride: usize, m: usize, k: usize) -> Vec<f32> {
    assert_eq!(k % 1024, 0);
    let nsl = k / 1024;
    let mut out = vec![0.0f32; nsl * m * 1024];
    for sl in 0..nsl {
        for t in 0..m {
            let dst = (sl * m + t) * 1024;
            let src = t * x_stride + sl * 1024;
            out[dst..dst + 1024].copy_from_slice(&x[src..src + 1024]);
        }
    }
    out
}

/// Run the 4-stage Wave 6I-1 K6 MPS pipeline on one `MTLCommandBuffer` and return `(y, cb_ok)`.
#[allow(clippy::too_many_arguments)]
fn run_k6_mps_gpu(
    dev: &Device,
    q: &CommandQueue,
    mps: &MpsPfScr,
    x_buf: &Buffer,
    x_stride: usize,
    x_ksliced: bool,
    tr_buf: &Buffer,
    suh_buf: &Buffer,
    svh_buf: &Buffer,
    m: usize,
    k: usize,
    n: usize,
    y_stride: usize,
    y_col_off: usize,
    sentinel: f32,
) -> Vec<f32> {
    let xp_buf = zbuf(dev, m * k * 2);
    let y_init = vec![sentinel; m * y_stride];
    let y_buf = buf_from_slice(dev, &y_init);

    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        if k6_use_smat(k, n) {
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(mps.pipe(K_K6_PRE));
            e.set_buffer(0, Some(x_buf), 0);
            e.set_buffer(1, Some(suh_buf), 0);
            e.set_buffer(2, Some(&xp_buf), 0);
            e.set_buffer(3, Some(&mps.xsc_f32), 0);
            let cfg = [k as u32, m as u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(4, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
            e.set_compute_pipeline_state(mps.pipe(K_K6_SMAT));
            e.set_buffer(0, Some(tr_buf), 0);
            e.set_buffer(1, Some(&xp_buf), 0);
            e.set_buffer(2, Some(svh_buf), 0);
            e.set_buffer(3, Some(&mps.xsc_f32), 0);
            e.set_buffer(4, Some(&y_buf), 0);
            let swap = n <= 640;
            let dims = [(k / 16) as u32, (n / 16) as u32, m as u32, y_stride as u32];
            let opts = [y_col_off as u32, swap as u32, 0u32, 0u32];
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            e.set_bytes(6, 16, opts.as_ptr() as *const _);
            let (gx, gy) = if swap {
                (m.div_ceil(64) as u64, (n / 128) as u64)
            } else {
                ((n / 128) as u64, m.div_ceil(64) as u64)
            };
            e.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(256, 1, 1));
            e.end_encoding();
        } else {
            {
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(mps.pipe(K_K6_PRE));
                e.set_buffer(0, Some(x_buf), 0);
                e.set_buffer(1, Some(suh_buf), 0);
                e.set_buffer(2, Some(&xp_buf), 0);
                e.set_buffer(3, Some(&mps.xsc_f32), 0);
                let cfg = [k as u32, m as u32, x_stride as u32, x_ksliced as u32];
                e.set_bytes(4, 16, cfg.as_ptr() as *const _);
                e.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
                let w_f16 = mps.w_f16.as_ref().expect("ref w_f16");
                e.set_compute_pipeline_state(mps.pipe(K_K6_UNPACK));
                e.set_buffer(0, Some(tr_buf), 0);
                e.set_buffer(1, Some(w_f16), 0);
                let dims = [(k / 16) as u32, (n / 16) as u32, 0u32, (n / 16) as u32];
                e.set_bytes(2, 16, dims.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((n / 128) as u64, (k / 16) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.end_encoding();
            }
            let w_f16 = mps.w_f16.as_ref().expect("ref w_f16");
            let inner_f32 = mps.inner_f32.as_ref().expect("ref inner_f32");
            mps.encode_gemm_nt_f16_f32(cb, (m, n, k), (&xp_buf, 0), (w_f16, 0), (inner_f32, 0));
            {
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(mps.pipe(K_K6_POST));
                e.set_buffer(0, Some(inner_f32), 0);
                e.set_buffer(1, Some(&mps.xsc_f32), 0);
                e.set_buffer(2, Some(svh_buf), 0);
                e.set_buffer(3, Some(&y_buf), 0);
                let cfg = [n as u32, m as u32, y_stride as u32, y_col_off as u32];
                e.set_bytes(4, 16, cfg.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((n / 128) as u64, m.div_ceil(4) as u64, 1),
                    MTLSize::new(128, 1, 1),
                );
                e.end_encoding();
            }
        }
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, &format!("K6 hybrid {k}x{n} M={m} ks={x_ksliced}"));
    });
    read_f32(&y_buf, m * y_stride)
}

pub(super) fn try_new_with_mps_ref(dev: &Device, cfg: &ModelCfg, alloc_m: usize) -> MpsPfScr {
    let mut mps = MpsPfScr::try_new(dev, cfg, alloc_m).expect("MpsPfScr::try_new");
    assert!(mps.w_f16.is_none() && mps.inner_f32.is_none() && mps.bufs().len() == 1);
    let plan = super::MpsPfPlan::new(cfg, alloc_m).expect("MpsPfPlan");
    mps.w_f16 = Some(
        super::ffi::try_new_private_buffer(dev, plan.ref_w_f16_bytes.max(16) as u64, "ref_w")
            .expect("ref w_f16"),
    );
    mps.inner_f32 = Some(
        super::ffi::try_new_private_buffer(
            dev,
            plan.ref_inner_f32_bytes.max(16) as u64,
            "ref_inner",
        )
        .expect("ref inner_f32"),
    );
    mps
}

fn err_stats(got: &[f32], reference: &[f32]) -> (f32, f32, f32, f32) {
    assert_eq!(got.len(), reference.len());
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        assert!(
            g.is_finite() && r.is_finite(),
            "non-finite output g={g} r={r}"
        );
        let d = (g - r).abs();
        max_abs = max_abs.max(d);
        max_ref = max_ref.max(r.abs());
        sum_sq_err += (d as f64) * (d as f64);
        sum_sq_ref += (r as f64) * (r as f64);
    }
    let max_rel = max_abs / max_ref.max(1e-12);
    let l2_rel = (sum_sq_err.sqrt() / sum_sq_ref.sqrt().max(1e-12)) as f32;
    (max_abs, max_ref, max_rel, l2_rel)
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 120 --"]
fn wave6i_metal_gpu_k6_mps_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    // Size MpsPfScr using 125B cfg (covers both 35B and 125B dense K6 shapes) at alloc_m=513.
    let mps = try_new_with_mps_ref(&dev, &ModelCfg::qwen38_125b(), 513);

    // Cross-verify our fast factorized CPU reference against `stq::dense_decode_f64` on a 128x128 tile.
    {
        let mut r = Rng(0x61_0001);
        let (m, k, n) = (4usize, 128usize, 128usize);
        let tr: Vec<u16> = (0..(k / 16) * (n / 16) * 96)
            .map(|_| r.next_u32() as u16)
            .collect();
        let suh: Vec<u16> = (0..k).map(|_| r.f16(-1.5, 1.5)).collect();
        let svh: Vec<u16> = (0..n).map(|_| r.f16(-1.5, 1.5)).collect();
        let x: Vec<f32> = (0..m * k).map(|_| r.f32(-1.0, 1.0)).collect();
        let ref_fast = cpu_k6_ref_f64(&x, k, &tr, &suh, &svh, m, k, n);
        let w_full = crate::stq::dense_decode_f64(&tr, &suh, &svh, k / 16, n / 16, 96);
        let mut ref_full = vec![0.0f32; m * n];
        for t in 0..m {
            for o in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += x[t * k + i] as f64 * w_full[i * n + o];
                }
                ref_full[t * n + o] = acc as f32;
            }
        }
        let (ma, _, mr, l2) = err_stats(&ref_fast, &ref_full);
        assert!(
            ma < 1e-5,
            "factorized ref mismatch vs dense_decode_f64: {ma:.3e} rel={mr:.3e} l2={l2:.3e}"
        );
    }

    // Required shapes: large MPS (2048x8192, 2048x4096, 4096x2048, 2560x6144) + small SMAT (2048x512 ks=0/1, 512x2048).
    let shapes: [(&str, usize, usize, usize, bool); 6] = [
        ("35B_2048x8192", 2048, 8192, 256, false),
        ("35B_2048x4096", 2048, 4096, 512, true),
        ("35B_4096x2048", 4096, 2048, 0, true),
        ("35B_2048x512", 2048, 512, 384, true),
        ("35B_512x2048", 512, 2048, 128, false),
        ("125B_2560x6144", 2560, 6144, 128, false),
    ];
    let ms = [64usize, 256, 513];
    let sentinel = -777.25f32;

    for (idx, &(label, k, n, y_col_off, test_ksliced)) in shapes.iter().enumerate() {
        let mut rng = Rng(0x61_A000 + idx as u64 * 997);
        let it = k / 16;
        let ot = n / 16;
        let tr: Vec<u16> = (0..it * ot * 96).map(|_| rng.next_u32() as u16).collect();
        let suh: Vec<u16> = (0..k).map(|_| rng.f16(-1.5, 1.5)).collect();
        let svh: Vec<u16> = (0..n).map(|_| rng.f16(-1.5, 1.5)).collect();
        let tr_buf = buf_from_slice(&dev, &tr);
        let suh_buf = buf_from_slice(&dev, &suh);
        let svh_buf = buf_from_slice(&dev, &svh);

        let max_m = *ms.iter().max().unwrap();
        let x_stride = k + if y_col_off > 0 { 64 } else { 0 };
        let x_all: Vec<f32> = (0..max_m * x_stride).map(|_| rng.f32(-1.5, 1.5)).collect();
        let y_stride = n + y_col_off + if y_col_off > 0 { 128 } else { 0 };

        // Precompute exact CPU reference once for max_m rows; any smaller m is a prefix.
        let ref_all = cpu_k6_ref_f64(&x_all, x_stride, &tr, &suh, &svh, max_m, k, n);

        for &m in &ms {
            let x_buf = buf_from_slice(&dev, &x_all[..m * x_stride]);
            let got_full = run_k6_mps_gpu(
                &dev, &q, &mps, &x_buf, x_stride, false, &tr_buf, &suh_buf, &svh_buf, m, k, n,
                y_stride, y_col_off, sentinel,
            );
            // Extract active slice and assert untouched sentinel guard columns.
            let mut got = Vec::with_capacity(m * n);
            for t in 0..m {
                let row = &got_full[t * y_stride..(t + 1) * y_stride];
                for &v in &row[..y_col_off] {
                    assert_eq!(
                        v.to_bits(),
                        sentinel.to_bits(),
                        "{label} M={m} pre-guard clobbered"
                    );
                }
                for &v in &row[y_col_off + n..] {
                    assert_eq!(
                        v.to_bits(),
                        sentinel.to_bits(),
                        "{label} M={m} post-guard clobbered"
                    );
                }
                got.extend_from_slice(&row[y_col_off..y_col_off + n]);
            }
            let reference = &ref_all[..m * n];
            let (max_abs, max_ref, max_rel, l2_rel) = err_stats(&got, reference);
            eprintln!(
                "W6I K6 GPU {label:15} M={m:3} ks=0 yoff={y_col_off:3}: max_ref={max_ref:.3e} max_abs={max_abs:.3e} max_rel={max_rel:.3e} l2_rel={l2_rel:.3e}"
            );
            assert!(max_ref > 1e-2, "{label} M={m}: degenerate reference");
            assert!(
                max_rel < 2e-3 && l2_rel < 2e-3,
                "{label} M={m}: error out of FP16 tolerance (max_rel={max_rel:.3e}, l2_rel={l2_rel:.3e})"
            );

            if test_ksliced {
                let x_ks = to_ksliced(&x_all, x_stride, m, k);
                let x_ks_buf = buf_from_slice(&dev, &x_ks);
                let got_ks_full = run_k6_mps_gpu(
                    &dev, &q, &mps, &x_ks_buf, k, true, &tr_buf, &suh_buf, &svh_buf, m, k, n,
                    y_stride, y_col_off, sentinel,
                );
                // x_ksliced=1 must match x_ksliced=0 bit-identically (0-ULP).
                for i in 0..got_full.len() {
                    assert_eq!(
                        got_full[i].to_bits(),
                        got_ks_full[i].to_bits(),
                        "{label} M={m}: ksliced=1 vs ksliced=0 bit mismatch at {i}"
                    );
                }
                eprintln!("W6I K6 GPU {label:15} M={m:3} ks=1 yoff={y_col_off:3}: 0-ULP vs ks=0");
            }
        }
    }

    // Extreme finite input overflow guard on small-shape SMAT (128 inputs of 8192.0 + unit suh -> H128 coeff ~92,682 > FP16 max).
    for &(label, k, n) in &[
        ("SMAT_ext_2048x512", 2048usize, 512usize),
        ("SMAT_ext_512x2048", 512, 2048),
    ] {
        assert!(k6_use_smat(k, n));
        let mut rng = Rng(0x61_E000 ^ (k as u64));
        let m = 64usize;
        let tr: Vec<u16> = (0..(k / 16) * (n / 16) * 96)
            .map(|_| rng.next_u32() as u16)
            .collect();
        let suh = vec![crate::stq::f32_to_f16(1.0); k];
        let svh: Vec<u16> = (0..n).map(|_| rng.f16(0.5, 1.5)).collect();
        let mut x = vec![0.0f32; m * k];
        for t in 0..m {
            for j in 0..128 {
                x[t * k + j] = 8192.0;
            }
            for j in 128..k {
                x[t * k + j] = rng.f32(-1.0, 1.0);
            }
        }
        let ref_y = cpu_k6_ref_f64(&x, k, &tr, &suh, &svh, m, k, n);
        let got_y = run_k6_mps_gpu(
            &dev,
            &q,
            &mps,
            &buf_from_slice(&dev, &x),
            k,
            false,
            &buf_from_slice(&dev, &tr),
            &buf_from_slice(&dev, &suh),
            &buf_from_slice(&dev, &svh),
            m,
            k,
            n,
            n,
            0,
            sentinel,
        );
        let (max_abs, max_ref, max_rel, l2_rel) = err_stats(&got_y, &ref_y);
        eprintln!(
            "W6J K6 SMAT extreme {label}: max_ref={max_ref:.3e} max_abs={max_abs:.3e} max_rel={max_rel:.3e} l2_rel={l2_rel:.3e}"
        );
        assert!(max_ref > 1e2 && max_rel < 2e-3 && l2_rel < 2e-3);
    }
}

/// Wave 6K-1 Metal GPU parity test: verify `K_K6_SMAT` cooperative `uint4` TGSM staging on both
/// full (`M = 128`) and tail (`M = 67`) tiles against both FP64 CPU reference and MPS GEMM (`max_rel < 5e-4`).
#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 180 --"]
fn wave6k1_metal_gpu_k6_smat_tgsm_full_and_tail_parity() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let mps = try_new_with_mps_ref(&dev, &ModelCfg::qwen4_35b(), 128);
    let (w_f16, inner_f32) = (mps.w_f16.as_ref().unwrap(), mps.inner_f32.as_ref().unwrap());
    let sentinel = -555.25f32;

    for &(label, k, n, y_col_off) in &[
        ("35B_2048x8192", 2048usize, 8192usize, 128usize),
        ("35B_4096x2048", 4096, 2048, 0),
        ("35B_2048x512", 2048, 512, 256),
    ] {
        assert!(k6_use_smat(k, n));
        let mut rng = Rng(0x6B1_0001 ^ (k as u64) ^ ((n as u64) << 16));
        let (it, ot) = (k / 16, n / 16);
        let tr: Vec<u16> = (0..it * ot * 96).map(|_| rng.next_u32() as u16).collect();
        let suh: Vec<u16> = (0..k).map(|_| rng.f16(-1.5, 1.5)).collect();
        let svh: Vec<u16> = (0..n).map(|_| rng.f16(-1.5, 1.5)).collect();
        let (tr_buf, suh_buf, svh_buf) = (
            buf_from_slice(&dev, &tr),
            buf_from_slice(&dev, &suh),
            buf_from_slice(&dev, &svh),
        );
        let y_stride = n + y_col_off + 64;

        for &m in &[128usize, 67usize] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.5, 1.5)).collect();
            let x_buf = buf_from_slice(&dev, &x);
            let xp_buf = zbuf(&dev, m * k * 2);
            let y_smat_buf = buf_from_slice(&dev, &vec![sentinel; m * y_stride]);
            let y_mps_buf = buf_from_slice(&dev, &vec![sentinel; m * y_stride]);

            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                {
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(mps.pipe(K_K6_PRE));
                    bind_bufs(
                        e,
                        &[(&x_buf, 0), (&suh_buf, 0), (&xp_buf, 0), (&mps.xsc_f32, 0)],
                    );
                    let cfg = [k as u32, m as u32, k as u32, 0u32];
                    e.set_bytes(4, 16, cfg.as_ptr() as *const _);
                    e.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));

                    e.set_compute_pipeline_state(mps.pipe(K_K6_SMAT));
                    bind_bufs(
                        e,
                        &[
                            (&tr_buf, 0),
                            (&xp_buf, 0),
                            (&svh_buf, 0),
                            (&mps.xsc_f32, 0),
                            (&y_smat_buf, 0),
                        ],
                    );
                    let swap = n <= 640;
                    let dims = [it as u32, ot as u32, m as u32, y_stride as u32];
                    let opts = [y_col_off as u32, swap as u32, 0u32, 0u32];
                    e.set_bytes(5, 16, dims.as_ptr() as *const _);
                    e.set_bytes(6, 16, opts.as_ptr() as *const _);
                    let (gx, gy) = if swap {
                        (m.div_ceil(64) as u64, (n / 128) as u64)
                    } else {
                        ((n / 128) as u64, m.div_ceil(64) as u64)
                    };
                    e.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(256, 1, 1));

                    e.set_compute_pipeline_state(mps.pipe(K_K6_UNPACK));
                    bind_bufs(e, &[(&tr_buf, 0), (w_f16, 0)]);
                    let udims = [it as u32, ot as u32, 0u32, ot as u32];
                    e.set_bytes(2, 16, udims.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((n / 128) as u64, it as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.end_encoding();
                }
                mps.encode_gemm_nt_f16_f32(cb, (m, n, k), (&xp_buf, 0), (w_f16, 0), (inner_f32, 0));
                {
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(mps.pipe(K_K6_POST));
                    bind_bufs(
                        e,
                        &[
                            (inner_f32, 0),
                            (&mps.xsc_f32, 0),
                            (&svh_buf, 0),
                            (&y_mps_buf, 0),
                        ],
                    );
                    let pcfg = [n as u32, m as u32, y_stride as u32, y_col_off as u32];
                    e.set_bytes(4, 16, pcfg.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((n / 128) as u64, m.div_ceil(4) as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );
                    e.end_encoding();
                }
                cb.commit();
                cb.wait_until_completed();
                assert_cb_completed(cb, &format!("W6K1 K6 SMAT TGSM {label} M={m}"));
            });

            let smat_full = read_f32(&y_smat_buf, m * y_stride);
            let mps_full = read_f32(&y_mps_buf, m * y_stride);
            let mut smat = Vec::with_capacity(m * n);
            let mut mps_y = Vec::with_capacity(m * n);
            for t in 0..m {
                let rs = &smat_full[t * y_stride..(t + 1) * y_stride];
                let rm = &mps_full[t * y_stride..(t + 1) * y_stride];
                for &v in rs[..y_col_off].iter().chain(&rs[y_col_off + n..]) {
                    assert_eq!(
                        v.to_bits(),
                        sentinel.to_bits(),
                        "{label} M={m} guard clobbered"
                    );
                }
                smat.extend_from_slice(&rs[y_col_off..y_col_off + n]);
                mps_y.extend_from_slice(&rm[y_col_off..y_col_off + n]);
            }
            let cpu_ref = cpu_k6_ref_f64(&x, k, &tr, &suh, &svh, m, k, n);
            let (_, _, rel_cpu, l2_cpu) = err_stats(&smat, &cpu_ref);
            let (_, _, rel_mps, l2_mps) = err_stats(&smat, &mps_y);
            eprintln!(
                "W6K1 K6 SMAT TGSM {label:13} M={m:3}: vs_cpu(max_rel={rel_cpu:.3e} l2={l2_cpu:.3e}) vs_mps(max_rel={rel_mps:.3e} l2={l2_mps:.3e})"
            );
            assert!(
                rel_cpu < 5e-4 && rel_mps < 5e-4,
                "{label} M={m}: TGSM SMAT parity failed (rel_cpu={rel_cpu:.3e}, rel_mps={rel_mps:.3e})"
            );
        }
    }
}
