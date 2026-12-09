//! Real Metal GPU parity test for Wave 6G-1 (`wave6g_gdn_wy.metal` vs baseline `k_gdn_prefill_pf_fp32_r4`).
//! Marked `#[ignore]` so 0-GPU CI stays 0-GPU; run under `qrun.sh gpu --`:
//! `cargo test -p erallm-metal --lib gdn_wy::tests_gpu -- --ignored --nocapture`.

#[path = "tests_gpu_edge.rs"]
mod edge;

use super::{
    wave6g_gdn_wy_library_src, W6gGdnPlan, W6G_BT, W6G_DV, W6G_PIPE_DB, W6G_PREP_KERNEL,
    W6G_RECUR_KERNEL, W6G_THREADS,
};
use crate::model_cfg::ModelCfg;
use metal::*;

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub(super) fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) * (1.0 / (u32::MAX as f32));
        lo + (hi - lo) * u
    }
    pub(super) fn bf16(&mut self, lo: f32, hi: f32) -> u16 {
        (self.f32_range(lo, hi).to_bits() >> 16) as u16
    }
}

pub(super) fn buf_from_slice<T: Copy>(dev: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data).max(16) as u64;
    let b = dev.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u8,
            b.contents() as *mut u8,
            std::mem::size_of_val(data),
        );
    }
    b
}

pub(super) fn zbuf(dev: &Device, bytes: usize) -> Buffer {
    let b = dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::write_bytes(b.contents() as *mut u8, 0, bytes.max(16));
    }
    b
}

pub(super) fn cb_error_desc(cb: &CommandBufferRef) -> String {
    use metal::foreign_types::ForeignTypeRef;
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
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

pub(super) fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), len);
    }
    out
}

fn run_gpu_parity_for_cfg(dev: &Device, q: &CommandQueue, cfg: &ModelCfg, mcs: &[usize]) {
    let (hk, hv, dk, dv) = (cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head);
    let ch = cfg.gdn_ch();
    let gy = cfg.gdn_vd();
    let gproj = cfg.gdn_proj();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);

    let mut base_src = crate::gdnw::gdn_weyl_msl(hk, hv, dk, dv, cfg.eps);
    base_src.push_str(&crate::gdnw::gdn_prefill_m32_msl());
    let base_lib = dev
        .new_library_with_source(&base_src, &opts)
        .expect("compile baseline gdnw");
    let base_fn = base_lib
        .get_function("k_gdn_prefill_pf_fp32_r4", None)
        .expect("k_gdn_prefill_pf_fp32_r4");
    let base_ps = dev
        .new_compute_pipeline_state_with_function(&base_fn)
        .expect("baseline pipeline");

    let wy_src = wave6g_gdn_wy_library_src(cfg);
    let wy_lib = dev
        .new_library_with_source(&wy_src, &opts)
        .expect("compile wave6g_gdn_wy.metal");
    let prep_fn = wy_lib.get_function(W6G_PREP_KERNEL, None).expect("prep fn");
    let recur_fn = wy_lib
        .get_function(W6G_RECUR_KERNEL, None)
        .expect("recur fn");
    let prep_ps = dev
        .new_compute_pipeline_state_with_function(&prep_fn)
        .expect("prep ps");
    let recur_ps = dev
        .new_compute_pipeline_state_with_function(&recur_fn)
        .expect("recur ps");
    assert!(prep_ps.max_total_threads_per_threadgroup() as usize >= W6G_THREADS);
    assert!(recur_ps.max_total_threads_per_threadgroup() as usize >= W6G_THREADS);

    let mut rng = Rng(0x5A17_0000 ^ (hv as u64));
    let cw: Vec<u16> = (0..ch * 4).map(|_| rng.bf16(-0.5, 0.5)).collect();
    let alog: Vec<u16> = (0..hv).map(|_| rng.bf16(-3.0, -0.5)).collect();
    let dtb: Vec<u16> = (0..hv).map(|_| rng.bf16(-1.5, 0.5)).collect();
    let cs_init: Vec<f32> = (0..3 * ch).map(|_| rng.f32_range(-0.4, 0.4)).collect();
    let s_init: Vec<f32> = (0..hv * dv * dk)
        .map(|_| rng.f32_range(-0.15, 0.15))
        .collect();

    let b_cw = buf_from_slice(dev, &cw);
    let b_al = buf_from_slice(dev, &alog);
    let b_dt = buf_from_slice(dev, &dtb);
    let b_cs_init = buf_from_slice(dev, &cs_init);

    let max_mc = *mcs.iter().max().unwrap();
    let proj_all: Vec<f32> = (0..max_mc * gproj)
        .map(|_| rng.f32_range(-0.5, 0.5))
        .collect();
    let b_proj = buf_from_slice(dev, &proj_all);

    let plan_max = W6gGdnPlan::new(hv, dk, dv, max_mc).expect("plan_max");
    let b_u = zbuf(dev, plan_max.u_bytes);
    let b_w = zbuf(dev, plan_max.w_bytes);
    let b_qs = zbuf(dev, plan_max.qs_bytes);
    let b_kd = zbuf(dev, plan_max.kd_bytes);
    let b_mqk = zbuf(dev, plan_max.mqk_bytes);
    let b_glast = zbuf(dev, plan_max.glast_bytes);

    let cs_bytes = 3 * ch * 4;
    let b_cs_a = zbuf(dev, cs_bytes);
    let b_cs_b = zbuf(dev, cs_bytes);
    let b_cs_wy = zbuf(dev, cs_bytes);

    for &mc in mcs {
        let b_s_base = buf_from_slice(dev, &s_init);
        let b_s_wy = buf_from_slice(dev, &s_init);
        let b_y_base = zbuf(dev, mc * gy * 4);
        let b_y_wy = zbuf(dev, mc * gy * 4);

        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        // 1. Baseline k_gdn_prefill_pf_fp32_r4 in 256-row sub-batches.
        enc.set_compute_pipeline_state(&base_ps);
        let mut sub_idx = 0usize;
        let mut r0 = 0usize;
        let mut last_out_is_a = true;
        while r0 < mc {
            let sm = (mc - r0).min(256);
            let (ci, co) = if sub_idx == 0 {
                last_out_is_a = true;
                (&b_cs_init, &b_cs_a)
            } else if last_out_is_a {
                last_out_is_a = false;
                (&b_cs_a, &b_cs_b)
            } else {
                last_out_is_a = true;
                (&b_cs_b, &b_cs_a)
            };
            enc.set_buffer(0, Some(&b_proj), (r0 * gproj * 4) as u64);
            enc.set_buffer(1, Some(&b_cw), 0);
            enc.set_buffer(2, Some(&b_al), 0);
            enc.set_buffer(3, Some(&b_dt), 0);
            enc.set_buffer(4, Some(ci), 0);
            enc.set_buffer(5, Some(co), 0);
            enc.set_buffer(6, Some(&b_s_base), 0);
            enc.set_buffer(7, Some(&b_y_base), (r0 * gy * 4) as u64);
            let sm_u32 = sm as u32;
            enc.set_bytes(8, 4, &sm_u32 as *const u32 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new((hv * dv / 16) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            r0 += sm;
            sub_idx += 1;
        }
        let b_cs_base_final = if last_out_is_a { &b_cs_a } else { &b_cs_b };

        // 2. Wave 6G-1 Chunked WY: prep -> recur over whole chunk mc.
        let mc_u32 = mc as u32;
        let n_chunks = mc.div_ceil(W6G_BT) as u64;
        let tg = MTLSize::new(W6G_THREADS as u64, 1, 1);
        enc.set_compute_pipeline_state(&prep_ps);
        for (i, b) in [
            &b_proj, &b_cw, &b_al, &b_dt, &b_cs_init, &b_cs_wy, &b_u, &b_w, &b_qs, &b_kd, &b_mqk,
            &b_glast,
        ]
        .iter()
        .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_bytes(12, 4, &mc_u32 as *const u32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_chunks, hv as u64, 1), tg);

        enc.set_compute_pipeline_state(&recur_ps);
        for (i, b) in [&b_u, &b_w, &b_qs, &b_kd, &b_mqk, &b_glast, &b_s_wy, &b_y_wy]
            .iter()
            .enumerate()
        {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_bytes(8, 4, &mc_u32 as *const u32 as *const _);
        // Primary Wave 6L-1 grid `(DV / 16, HV, 1)` for all mc >= 1 (including mc == 1).
        let recur_grid = MTLSize::new((W6G_DV / W6G_PIPE_DB) as u64, hv as u64, 1);
        enc.dispatch_thread_groups(recur_grid, tg);

        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "Metal command buffer failed for HV={hv} mc={mc}: status={:?} error={}",
            cb.status(),
            cb_error_desc(cb)
        );

        let y_base = read_f32(&b_y_base, mc * gy);
        let y_wy = read_f32(&b_y_wy, mc * gy);
        let s_base = read_f32(&b_s_base, hv * dv * dk);
        let s_wy = read_f32(&b_s_wy, hv * dv * dk);
        let cs_base = read_f32(b_cs_base_final, 3 * ch);
        let cs_wy = read_f32(&b_cs_wy, 3 * ch);

        let y_max_mag = y_base.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_max_mag = s_base.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            y_max_mag > 1e-4,
            "degenerate zero y output for HV={hv} mc={mc}: max|y|={y_max_mag:.3e}"
        );
        let s_delta_init = s_wy
            .iter()
            .zip(s_init.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            s_delta_init > 1e-4,
            "degenerate unchanged S state for HV={hv} mc={mc}: max|S-S_init|={s_delta_init:.3e}"
        );

        for (i, (&a, &b)) in cs_base.iter().zip(cs_wy.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "cs_out bit mismatch HV={hv} mc={mc} idx={i}: base={a} pipe={b}"
            );
        }
        let max_y = y_base.iter().zip(y_wy.iter()).fold(0.0f32, |m, (&a, &b)| {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite y HV={hv} mc={mc}"
            );
            m.max((a - b).abs())
        });
        let max_s = s_base.iter().zip(s_wy.iter()).fold(0.0f32, |m, (&a, &b)| {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite S HV={hv} mc={mc}"
            );
            m.max((a - b).abs())
        });
        let rel_y = max_y / y_max_mag.max(1e-12);
        let rel_s = max_s / s_max_mag.max(1e-12);
        eprintln!(
            "W6L-1 GDN WY MMA GPU parity HV={hv} mc={mc:4}: max|dy|={max_y:.3e} rel_y={rel_y:.3e} max|dS|={max_s:.3e} rel_s={rel_s:.3e} cs_out=0-ULP"
        );
        assert!(
            rel_y < 2e-3,
            "HV={hv} mc={mc}: rel_y={rel_y:.3e} >= 2e-3 (max_y={max_y:.3e})"
        );
        assert!(
            rel_s < 2e-3,
            "HV={hv} mc={mc}: rel_s={rel_s:.3e} >= 2e-3 (max_s={max_s:.3e})"
        );
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6g_metal_gpu_parity_vs_baseline_35b_and_125b() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let mcs = [1, 3, 12, 31, 32, 33, 64, 257, 1024, 4096];
    run_gpu_parity_for_cfg(&dev, &q, &ModelCfg::qwen4_35b(), &mcs);
    run_gpu_parity_for_cfg(&dev, &q, &ModelCfg::qwen38_125b(), &mcs);
    edge::run_gpu_regressions(&dev, &q);
}
