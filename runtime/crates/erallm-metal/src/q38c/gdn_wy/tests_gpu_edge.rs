//! Wave 6L-1 GDN WY live Metal GPU regressions (Blocker 2, Major 4, Minor 8) and timing bench.

use super::{buf_from_slice, cb_error_desc, read_f32, zbuf, Rng};
use crate::gdn_wy::{
    wave6g_gdn_wy_library_src, W6gGdnPlan, W6G_BT, W6G_DV, W6G_PIPE_DB, W6G_PREP_KERNEL,
    W6G_RECUR_KERNEL, W6G_THREADS,
};
use crate::model_cfg::ModelCfg;
use metal::*;

#[allow(clippy::too_many_arguments)]
fn run_gdn_case_gpu(
    dev: &Device,
    q: &CommandQueue,
    cfg: &ModelCfg,
    mc: usize,
    proj: &[f32],
    cw: &[u16],
    alog: &[u16],
    dtb: &[u16],
    cs_init: &[f32],
    s_init: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hk, hv, dk, dv) = (cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head);
    let (ch, gy, gproj) = (cfg.gdn_ch(), cfg.gdn_vd(), cfg.gdn_proj());
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut base_src = crate::gdnw::gdn_weyl_msl(hk, hv, dk, dv, cfg.eps);
    base_src.push_str(&crate::gdnw::gdn_prefill_m32_msl());
    let base_lib = dev.new_library_with_source(&base_src, &opts).unwrap();
    let base_ps = dev
        .new_compute_pipeline_state_with_function(
            &base_lib
                .get_function("k_gdn_prefill_pf_fp32_r4", None)
                .unwrap(),
        )
        .unwrap();
    let wy_lib = dev
        .new_library_with_source(&wave6g_gdn_wy_library_src(cfg), &opts)
        .unwrap();
    let prep_ps = dev
        .new_compute_pipeline_state_with_function(
            &wy_lib.get_function(W6G_PREP_KERNEL, None).unwrap(),
        )
        .unwrap();
    let recur_ps = dev
        .new_compute_pipeline_state_with_function(
            &wy_lib.get_function(W6G_RECUR_KERNEL, None).unwrap(),
        )
        .unwrap();

    let (b_proj, b_cw, b_al, b_dt, b_cs_in) = (
        buf_from_slice(dev, proj),
        buf_from_slice(dev, cw),
        buf_from_slice(dev, alog),
        buf_from_slice(dev, dtb),
        buf_from_slice(dev, cs_init),
    );
    let (b_s_base, b_s_wy) = (buf_from_slice(dev, s_init), buf_from_slice(dev, s_init));
    let (b_y_base, b_y_wy) = (zbuf(dev, mc * gy * 4), zbuf(dev, mc * gy * 4));
    let (b_cs_base, b_cs_wy) = (zbuf(dev, 3 * ch * 4), zbuf(dev, 3 * ch * 4));
    let plan = W6gGdnPlan::new(hv, dk, dv, mc).unwrap();
    let (b_u, b_w, b_qs, b_kd, b_mqk, b_gl) = (
        zbuf(dev, plan.u_bytes),
        zbuf(dev, plan.w_bytes),
        zbuf(dev, plan.qs_bytes),
        zbuf(dev, plan.kd_bytes),
        zbuf(dev, plan.mqk_bytes),
        zbuf(dev, plan.glast_bytes),
    );

    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    assert!(mc <= 256 && proj.len() == mc * gproj);
    let mc32 = mc as u32;
    enc.set_compute_pipeline_state(&base_ps);
    for (i, b) in [
        &b_proj, &b_cw, &b_al, &b_dt, &b_cs_in, &b_cs_base, &b_s_base, &b_y_base,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(8, 4, &mc32 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new((hv * dv / 16) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );

    let tg = MTLSize::new(W6G_THREADS as u64, 1, 1);
    enc.set_compute_pipeline_state(&prep_ps);
    for (i, b) in [
        &b_proj, &b_cw, &b_al, &b_dt, &b_cs_in, &b_cs_wy, &b_u, &b_w, &b_qs, &b_kd, &b_mqk, &b_gl,
    ]
    .iter()
    .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(12, 4, &mc32 as *const u32 as *const _);
    enc.dispatch_thread_groups(MTLSize::new(mc.div_ceil(W6G_BT) as u64, hv as u64, 1), tg);

    enc.set_compute_pipeline_state(&recur_ps);
    for (i, b) in [&b_u, &b_w, &b_qs, &b_kd, &b_mqk, &b_gl, &b_s_wy, &b_y_wy]
        .iter()
        .enumerate()
    {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(8, 4, &mc32 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        MTLSize::new((W6G_DV / W6G_PIPE_DB) as u64, hv as u64, 1),
        tg,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{}",
        cb_error_desc(cb)
    );
    (
        read_f32(&b_y_base, mc * gy),
        read_f32(&b_y_wy, mc * gy),
        read_f32(&b_s_base, hv * dv * dk),
        read_f32(&b_s_wy, hv * dv * dk),
    )
}

/// Blocker 2, Major 4, and Minor 8 live Metal GPU regressions.
pub(super) fn run_gpu_regressions(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (hk, hv, dk, dv) = (cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head);
    let (key, ch, gy, gproj) = (hk * dk, cfg.gdn_ch(), cfg.gdn_vd(), cfg.gdn_proj());
    let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
    let mut cw_id = vec![0u16; ch * 4];
    for c in 0..ch {
        cw_id[4 * c + 3] = bf16(1.0);
    }

    // 1. Blocker 2 (Astra R1 exact 2-token U / V_new FP16 overflow): mc=2, HV=32, S_init=0,
    // opposite unit keys, both v=32768, gates rounding to 1 -> finite + accurate match vs baseline.
    {
        let mc = 2usize;
        let mut proj = vec![0.0f32; mc * gproj];
        for t in 0..mc {
            let k_val = if t == 0 { 10.0f32 } else { -1.2784645f32 };
            for d in 0..key {
                proj[t * gproj + d] = 1.0;
                proj[t * gproj + key + d] = k_val;
            }
            for d in 0..gy {
                proj[t * gproj + 2 * key + d] = 32768.0;
            }
            for h in 0..hv {
                proj[t * gproj + ch + gy + h] = -50.0;
                proj[t * gproj + ch + gy + hv + h] = 50.0;
            }
        }
        let (yb, yw, sb, sw) = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            mc,
            &proj,
            &cw_id,
            &vec![bf16(0.0); hv],
            &vec![bf16(0.0); hv],
            &vec![0.0; 3 * ch],
            &vec![0.0; hv * dv * dk],
        );
        let (mut dy, mut my, mut ds, mut ms) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (&a, &b) in yb.iter().zip(&yw) {
            assert!(
                a.is_finite() && b.is_finite(),
                "Blocker 2 non-finite y: {a} vs {b}"
            );
            dy = dy.max((a - b).abs());
            my = my.max(a.abs());
        }
        for (&a, &b) in sb.iter().zip(&sw) {
            assert!(
                a.is_finite() && b.is_finite(),
                "Blocker 2 non-finite S: {a} vs {b}"
            );
            ds = ds.max((a - b).abs());
            ms = ms.max(a.abs());
        }
        let (ry, rs) = (dy / my.max(1e-12), ds / ms.max(1e-12));
        eprintln!("W6L-1 GDN Blocker2 2-tok |v|=32768: max|y|={my:.3e} rel_y={ry:.3e} max|S|={ms:.3e} rel_s={rs:.3e}");
        assert!(my > 1e3 && ms > 1e3 && ry < 2e-3 && rs < 2e-3);
    }

    // 1b. Blocker 2 multi-chunk |S| > 32768 guard (mc=34, S_init=40000 -> exercises s_sc > 1 across chunks).
    {
        let mc = 34usize;
        let mut rng = Rng(0xB2_5C34);
        let mut proj = vec![0.0f32; mc * gproj];
        for t in 0..mc {
            for c in 0..2 * key {
                proj[t * gproj + c] = rng.f32_range(-1.0, 1.0);
            }
            for c in 0..gy {
                proj[t * gproj + 2 * key + c] = rng.f32_range(-1000.0, 1000.0);
            }
            for h in 0..hv {
                proj[t * gproj + ch + gy + h] = -10.0;
                proj[t * gproj + ch + gy + hv + h] = 0.0;
            }
        }
        let (yb, yw, sb, sw) = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            mc,
            &proj,
            &cw_id,
            &vec![bf16(-2.0); hv],
            &vec![bf16(0.0); hv],
            &vec![0.0; 3 * ch],
            &vec![40_000.0; hv * dv * dk],
        );
        let (mut dy, mut my, mut ds, mut ms) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (&a, &b) in yb.iter().zip(&yw) {
            assert!(
                a.is_finite() && b.is_finite(),
                "Blocker 2 large-S non-finite y"
            );
            dy = dy.max((a - b).abs());
            my = my.max(a.abs());
        }
        for (&a, &b) in sb.iter().zip(&sw) {
            assert!(
                a.is_finite() && b.is_finite(),
                "Blocker 2 large-S non-finite S"
            );
            ds = ds.max((a - b).abs());
            ms = ms.max(a.abs());
        }
        let (ry, rs) = (dy / my.max(1e-12), ds / ms.max(1e-12));
        eprintln!("W6L-1 GDN Blocker2 large-S mc=34: rel_y={ry:.3e} rel_s={rs:.3e}");
        assert!(my > 1e3 && ms > 1e3 && ry < 2e-3 && rs < 2e-3);
    }

    // 2. Major 4 (Astra R1 exact decay): zero k & v, S_init=1, alog=0, a+dtb=40 -> exp(-40), NOT exp(-30).
    {
        let mut proj = vec![0.0f32; gproj];
        for h in 0..hv {
            proj[ch + gy + h] = 40.0;
        }
        let (_, _, sb, sw) = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            1,
            &proj,
            &vec![0u16; ch * 4],
            &vec![bf16(0.0); hv],
            &vec![bf16(0.0); hv],
            &vec![0.0; 3 * ch],
            &vec![1.0; hv * dv * dk],
        );
        let want = (-40.0f32).exp();
        let max_rel = sw.iter().zip(&sb).fold(0.0f32, |m, (&g, &r)| {
            assert!(g.is_finite());
            m.max((g - r).abs() / want)
        });
        eprintln!("W6L-1 GDN Major4 exp(-40) decay: got={:.6e} ref={:.6e} want={want:.6e} max_rel={max_rel:.3e}", sw[0], sb[0]);
        assert!((sw[0] - want).abs() / want < 1e-5 && max_rel < 1e-5);
    }

    // 2b. Major 4 zero-gate reset (exp(lg) == 0 mid-chunk -> finite exact reset, 0 NaN).
    {
        let mc = 8usize;
        let mut rng = Rng(0x40_0E5E7);
        let mut proj: Vec<f32> = (0..mc * gproj).map(|_| rng.f32_range(-0.6, 0.6)).collect();
        for t in 0..mc {
            for h in 0..hv {
                proj[t * gproj + ch + gy + h] = if t == 2 || t == 5 { 500.0 } else { -1.0 };
            }
        }
        let (yb, yw, sb, sw) = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            mc,
            &proj,
            &cw_id,
            &vec![bf16(6.0); hv],
            &vec![bf16(0.0); hv],
            &vec![0.0; 3 * ch],
            &vec![1.0; hv * dv * dk],
        );
        let (mut dy, mut my, mut ds, mut ms) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (&a, &b) in yb.iter().zip(&yw) {
            assert!(a.is_finite() && b.is_finite(), "Major 4 reset non-finite y");
            dy = dy.max((a - b).abs());
            my = my.max(a.abs());
        }
        for (&a, &b) in sb.iter().zip(&sw) {
            assert!(a.is_finite() && b.is_finite(), "Major 4 reset non-finite S");
            ds = ds.max((a - b).abs());
            ms = ms.max(a.abs());
        }
        let (ry, rs) = (dy / my.max(1e-12), ds / ms.max(1e-12));
        eprintln!("W6L-1 GDN Major4 zero-gate reset: rel_y={ry:.3e} rel_s={rs:.3e}");
        assert!(my > 1e-3 && ms > 1e-3 && ry < 2e-3 && rs < 2e-3);
    }

    // 3. Minor 8 Metal hardware binary16 parity for 65504, 65519, 65520, 65536 (+/-).
    {
        let vals = [
            65504.0f32,
            65519.0,
            65520.0,
            65536.0,
            -65504.0,
            -65520.0,
            -65536.0,
            2.0f32.powi(-24),
            2.0f32.powi(-25),
        ];
        let src = r#"#include <metal_stdlib>
using namespace metal;
kernel void k_f16_chk(device const float* inp [[buffer(0)]], device ushort* out_b [[buffer(1)]],
    device float* out_f [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  half h = half(inp[gid]);
  out_b[gid] = as_type<ushort>(h);
  out_f[gid] = float(h);
}"#;
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev.new_library_with_source(src, &opts).unwrap();
        let ps = dev
            .new_compute_pipeline_state_with_function(&lib.get_function("k_f16_chk", None).unwrap())
            .unwrap();
        let (b_in, b_ob, b_of) = (
            buf_from_slice(dev, &vals),
            zbuf(dev, vals.len() * 2),
            zbuf(dev, vals.len() * 4),
        );
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(&ps);
        e.set_buffer(0, Some(&b_in), 0);
        e.set_buffer(1, Some(&b_ob), 0);
        e.set_buffer(2, Some(&b_of), 0);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(vals.len() as u64, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        let got_b =
            unsafe { std::slice::from_raw_parts(b_ob.contents() as *const u16, vals.len()) };
        let got_f = read_f32(&b_of, vals.len());
        for (i, &x) in vals.iter().enumerate() {
            assert_eq!(
                got_b[i],
                crate::gdn_wy::tests::f32_to_f16_bits(x),
                "f16 bits mismatch for {x}"
            );
            assert_eq!(
                got_f[i].to_bits(),
                crate::gdn_wy::tests::f32_to_f16_rtne(x).to_bits(),
                "f16 val mismatch for {x}"
            );
        }
        eprintln!("W6L-1 Minor8 Metal binary16 parity OK (65504=finite, 65520/65536=+inf)");
    }
    run_gpu_r2_regressions(dev, q);
}

type GdnOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// `(max|y_ref|, rel_y, max|S_ref|, rel_s)` after asserting every baseline / WY output is finite.
fn rel_stats(label: &str, (yb, yw, sb, sw): &GdnOut) -> (f32, f32, f32, f32) {
    let st = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).fold((0.0f32, 0.0f32), |(d, m), (&r, &g)| {
            assert!(
                r.is_finite() && g.is_finite(),
                "{label}: non-finite ref={r} got={g}"
            );
            (d.max((r - g).abs()), m.max(r.abs()))
        })
    };
    let ((dy, my), (ds, ms)) = (st(yb, yw), st(sb, sw));
    (my, dy / my.max(1e-12), ms, ds / ms.max(1e-12))
}

/// Device `exp(x)` with fast-math off (the baseline gate `g = exp(lg)` on this GPU).
fn gpu_exp_probe(dev: &Device, q: &CommandQueue, xs: &[f32]) -> Vec<f32> {
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_exp_probe(device const float* x \
               [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = exp(x[i]); }";
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev.new_library_with_source(src, &opts).unwrap();
    let ps = dev
        .new_compute_pipeline_state_with_function(&lib.get_function("k_exp_probe", None).unwrap())
        .unwrap();
    let (b_x, b_y) = (buf_from_slice(dev, xs), zbuf(dev, xs.len() * 4));
    let cb = q.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    e.set_compute_pipeline_state(&ps);
    e.set_buffer(0, Some(&b_x), 0);
    e.set_buffer(1, Some(&b_y), 0);
    e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(xs.len() as u64, 1, 1));
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    read_f32(&b_y, xs.len())
}

/// Astra R2 Blocker 1, Major 2, and Major 3 live Metal GPU regressions vs `k_gdn_prefill_pf_fp32_r4`.
fn run_gpu_r2_regressions(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (hk, hv, dk, dv) = (cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head);
    let (key, ch, gy, gproj) = (hk * dk, cfg.gdn_ch(), cfg.gdn_vd(), cfg.gdn_proj());
    let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
    let (z_h, z_cs) = (vec![bf16(0.0); hv], vec![0.0f32; 3 * ch]);
    let cw_tap3 = |w: f32| {
        let mut cw = vec![0u16; ch * 4];
        (0..ch).for_each(|c| cw[4 * c + 3] = bf16(w));
        cw
    };
    let gate = |proj: &mut [f32], t: usize, a: f32, b: f32| {
        for h in 0..hv {
            proj[t * gproj + ch + gy + h] = a;
            proj[t * gproj + ch + gy + hv + h] = b;
        }
    };

    // 1. R2 Blocker 1 (Astra exact): Blocker 2 two-token fixture (proj v = 32768) with cw = 2 -> post-conv
    //    vv = 65536 > FP16 max before u_out / v_sc; per-8-row vv_sc staging -> finite + accurate vs baseline.
    {
        let mut proj = vec![0.0f32; 2 * gproj];
        for t in 0..2 {
            let k_val = if t == 0 { 10.0f32 } else { -1.2784645f32 };
            proj[t * gproj..t * gproj + key].fill(1.0);
            proj[t * gproj + key..t * gproj + 2 * key].fill(k_val);
            proj[t * gproj + 2 * key..t * gproj + 2 * key + gy].fill(32768.0);
            gate(&mut proj, t, -50.0, 50.0);
        }
        let s0 = vec![0.0; hv * dv * dk];
        let out = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            2,
            &proj,
            &cw_tap3(2.0),
            &z_h,
            &z_h,
            &z_cs,
            &s0,
        );
        let (my, ry, ms, rs) = rel_stats("R2 Blocker1 cw=2", &out);
        eprintln!("W6L-1 GDN R2 Blocker1 cw=2 vv=65536: max|y|={my:.3e} rel_y={ry:.3e} max|S|={ms:.3e} rel_s={rs:.3e}");
        assert!(my > 1e3 && ms > 1e3 && ry < 2e-3 && rs < 2e-3);
    }

    // 2. R2 Major 2: baseline-exact gate g = exp(lg) on both sides of the Metal FP32 flush boundary
    //    (device probe: exp(-87) normal > 0; exp(-88), exp(-103) flushed to 0).
    let probe = gpu_exp_probe(dev, q, &[-87.0, -88.0, -103.0]);
    assert!(
        probe[0] > 0.0 && probe[1] == 0.0 && probe[2] == 0.0,
        "Metal exp probe {probe:?}"
    );
    for (a, g_dev) in [(87.0f32, probe[0]), (88.0, probe[1]), (103.0, probe[2])] {
        // 2a. mc=1, zero q/k/v, S_init=1e30 -> S = 1e30 * g: 1.6458e-8 retained at -87, exact 0 reset at -88 / -103.
        let mut proj = vec![0.0f32; gproj];
        gate(&mut proj, 0, a, 0.0);
        let s0 = vec![1e30f32; hv * dv * dk];
        let (_, _, sb, sw) = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            1,
            &proj,
            &vec![0u16; ch * 4],
            &z_h,
            &z_h,
            &z_cs,
            &s0,
        );
        let want = 1e30f32 * g_dev;
        for (&r, &g) in sb.iter().zip(&sw) {
            let ok = if want == 0.0 {
                r == 0.0 && g == 0.0
            } else {
                (r - want).abs() <= 1e-5 * want && (g - r).abs() <= 1e-4 * want
            };
            assert!(ok, "R2 Major2 lg=-{a}: base={r:e} wy={g:e} want={want:e}");
        }
        // 2b. mc=8 random fixture with the boundary gate mid-chunk (t=3) -> parity vs baseline.
        let mut rng = Rng(0x52_0E87 ^ a as u64);
        let mut proj: Vec<f32> = (0..8 * gproj).map(|_| rng.f32_range(-0.6, 0.6)).collect();
        (0..8).for_each(|t| gate(&mut proj, t, if t == 3 { a } else { -1.0 }, 0.3));
        let s1 = vec![1.0; hv * dv * dk];
        let out = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            8,
            &proj,
            &cw_tap3(1.0),
            &z_h,
            &z_h,
            &z_cs,
            &s1,
        );
        let (my, ry, ms, rs) = rel_stats("R2 Major2 mid-chunk", &out);
        eprintln!("W6L-1 GDN R2 Major2 lg=-{a}: g_dev={g_dev:e} mc1 S={:e} | mc8 rel_y={ry:.3e} rel_s={rs:.3e}", sw[0]);
        assert!(my > 1e-3 && ms > 1e-3 && ry < 2e-3 && rs < 2e-3);
    }

    // 3. R2 Major 3 (Astra exact): mc=1, lg=-18 (exp(-18) = 1.52e-8 < FP16 min subnormal), beta=1, unit key e_0
    //    per key-head, V=0, S_init=32768 along e_0 -> decayed 4.99e-4 removed (FP32 w_sc), NOT retained by FP16 W.
    {
        let mut proj = vec![0.0f32; gproj];
        (0..hk).for_each(|kh| proj[key + kh * dk] = 1.0);
        gate(&mut proj, 0, 18.0, 50.0);
        let mut s0 = vec![0.0f32; hv * dv * dk];
        (0..hv * dv).for_each(|row| s0[row * dk] = 32768.0);
        let out = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            1,
            &proj,
            &cw_tap3(1.0),
            &z_h,
            &z_h,
            &z_cs,
            &s0,
        );
        let _ = rel_stats("R2 Major3 W decay", &out);
        let (sb, sw) = (&out.2, &out.3);
        let worst = sb
            .iter()
            .zip(sw)
            .fold(0.0f32, |m, (&r, &g)| m.max(g.abs()).max(r.abs()));
        eprintln!("W6L-1 GDN R2 Major3 lg=-18 W decay: S_wy[0]={:e} S_base[0]={:e} max|S|={worst:e} (FP16 W kept 4.99e-4)", sw[0], sb[0]);
        assert!(
            worst < 1e-6,
            "R2 Major3: decayed state retained, max|S|={worst:e}"
        );
    }

    // 4. R3 Major (Astra exact): mc=1, lg=-85, beta=1, unit key e_0, V=0, S_init=1e37 along e_0 -> W row max
    //    exp(-85) = 1.2e-37 makes max|W| / 1024 FP32-subnormal; w_sc floored at FLT_MIN removes the decayed 1.216.
    {
        let mut proj = vec![0.0f32; gproj];
        (0..hk).for_each(|kh| proj[key + kh * dk] = 1.0);
        gate(&mut proj, 0, 85.0, 50.0);
        let mut s0 = vec![0.0f32; hv * dv * dk];
        (0..hv * dv).for_each(|row| s0[row * dk] = 1e37);
        let out = run_gdn_case_gpu(
            dev,
            q,
            &cfg,
            1,
            &proj,
            &cw_tap3(1.0),
            &z_h,
            &z_h,
            &z_cs,
            &s0,
        );
        let (sb, sw) = (&out.2, &out.3);
        let (worst, diff) = sb
            .iter()
            .zip(sw)
            .fold((0.0f32, 0.0f32), |(m, d), (&r, &g)| {
                assert!(
                    r.is_finite() && g.is_finite(),
                    "R3 Major: non-finite state r={r} g={g}"
                );
                (m.max(g.abs()).max(r.abs()), d.max((g - r).abs()))
            });
        eprintln!("W6L-1 GDN R3 Major lg=-85 S0=1e37: S_wy[0]={:e} S_base[0]={:e} max|S|={worst:e} max|dS|={diff:e} (FTZ w_sc kept 1.216)", sw[0], sb[0]);
        // Decayed 1e37 * exp(-85) = 1.216; FP16 W (2^-11 rel) bounds the residue at ~1e-3 * 1.216 vs 1.216 kept.
        assert!(
            worst < 1.5e-3 && diff < 1.5e-3,
            "R3 Major: decayed state retained, max|S|={worst:e} max|dS|={diff:e}"
        );
    }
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
fn wave6l1_gdn_wy_gpu_timing() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    for (label, cfg, n_layers) in [
        ("35B", ModelCfg::qwen4_35b(), 30.0f64),
        ("125B", ModelCfg::qwen38_125b(), 45.0f64),
    ] {
        let (hk, hv, dk, dv, mc) = (
            cfg.gdn_kh,
            cfg.gdn_vh,
            cfg.gdn_kd,
            cfg.gdn_vd_head,
            4096usize,
        );
        let (ch, gy, gproj) = (cfg.gdn_ch(), cfg.gdn_vd(), cfg.gdn_proj());
        let mut base_src = crate::gdnw::gdn_weyl_msl(hk, hv, dk, dv, cfg.eps);
        base_src.push_str(&crate::gdnw::gdn_prefill_m32_msl());
        let base_lib = dev.new_library_with_source(&base_src, &opts).unwrap();
        let base_ps = dev
            .new_compute_pipeline_state_with_function(
                &base_lib
                    .get_function("k_gdn_prefill_pf_fp32_r4", None)
                    .unwrap(),
            )
            .unwrap();
        let wy_lib = dev
            .new_library_with_source(&wave6g_gdn_wy_library_src(&cfg), &opts)
            .unwrap();
        let prep_ps = dev
            .new_compute_pipeline_state_with_function(
                &wy_lib.get_function(W6G_PREP_KERNEL, None).unwrap(),
            )
            .unwrap();
        let recur_ps = dev
            .new_compute_pipeline_state_with_function(
                &wy_lib.get_function(W6G_RECUR_KERNEL, None).unwrap(),
            )
            .unwrap();
        let mut rng = Rng(0x6D_7117 ^ (hv as u64));
        let b_proj = buf_from_slice(
            &dev,
            &(0..mc * gproj)
                .map(|_| rng.f32_range(-0.5, 0.5))
                .collect::<Vec<_>>(),
        );
        let b_cw = buf_from_slice(
            &dev,
            &(0..ch * 4).map(|_| rng.bf16(-0.5, 0.5)).collect::<Vec<_>>(),
        );
        let b_al = buf_from_slice(
            &dev,
            &(0..hv).map(|_| rng.bf16(-3.0, -0.5)).collect::<Vec<_>>(),
        );
        let b_dt = buf_from_slice(
            &dev,
            &(0..hv).map(|_| rng.bf16(-1.5, 0.5)).collect::<Vec<_>>(),
        );
        let (b_cs0, b_cs1, b_s, b_y) = (
            zbuf(&dev, 3 * ch * 4),
            zbuf(&dev, 3 * ch * 4),
            zbuf(&dev, hv * dv * dk * 4),
            zbuf(&dev, mc * gy * 4),
        );
        let plan = W6gGdnPlan::new(hv, dk, dv, mc).unwrap();
        let (b_u, b_w, b_qs, b_kd, b_mqk, b_gl) = (
            zbuf(&dev, plan.u_bytes),
            zbuf(&dev, plan.w_bytes),
            zbuf(&dev, plan.qs_bytes),
            zbuf(&dev, plan.kd_bytes),
            zbuf(&dev, plan.mqk_bytes),
            zbuf(&dev, plan.glast_bytes),
        );
        let run_base = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&base_ps);
            for r0 in (0..mc).step_by(256) {
                let sm = (mc - r0).min(256) as u32;
                let (ci, co) = if (r0 / 256) % 2 == 0 {
                    (&b_cs0, &b_cs1)
                } else {
                    (&b_cs1, &b_cs0)
                };
                for (i, b, o) in [
                    (0, &b_proj, (r0 * gproj * 4) as u64),
                    (1, &b_cw, 0),
                    (2, &b_al, 0),
                    (3, &b_dt, 0),
                    (4, ci, 0),
                    (5, co, 0),
                    (6, &b_s, 0),
                    (7, &b_y, (r0 * gy * 4) as u64),
                ] {
                    e.set_buffer(i, Some(b), o);
                }
                e.set_bytes(8, 4, &sm as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((hv * dv / 16) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            gpu_cb_ms(cb)
        };
        let run_wy = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let (mc32, tg) = (mc as u32, MTLSize::new(W6G_THREADS as u64, 1, 1));
            e.set_compute_pipeline_state(&prep_ps);
            for (i, b) in [
                &b_proj, &b_cw, &b_al, &b_dt, &b_cs0, &b_cs1, &b_u, &b_w, &b_qs, &b_kd, &b_mqk,
                &b_gl,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(12, 4, &mc32 as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new(mc.div_ceil(W6G_BT) as u64, hv as u64, 1), tg);
            e.set_compute_pipeline_state(&recur_ps);
            for (i, b) in [&b_u, &b_w, &b_qs, &b_kd, &b_mqk, &b_gl, &b_s, &b_y]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(8, 4, &mc32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((W6G_DV / W6G_PIPE_DB) as u64, hv as u64, 1),
                tg,
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            gpu_cb_ms(cb)
        };
        for _ in 0..3 {
            let _ = run_base();
            let _ = run_wy();
        }
        let (mut tb, mut tw) = (Vec::with_capacity(11), Vec::with_capacity(11));
        for _ in 0..11 {
            tb.push(run_base());
            tw.push(run_wy());
        }
        tb.sort_by(|a, b| a.total_cmp(b));
        tw.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "W6L-1 GDN timing {label:4} mc=4096: base={:.3}ms wy={:.3}ms ({:.2}x) | {:.0}-layer: base={:.1}ms wy={:.1}ms (scratch={:.1}MB)",
            tb[5], tw[5], tb[5] / tw[5], n_layers, tb[5] * n_layers, tw[5] * n_layers, plan.total_bytes() as f64 / (1024.0 * 1024.0)
        );
    }
}
