use super::*;

/// `q38c mma8bench`: A8 sites: MMA m1 / m3 vs f64 (err) + per-token bit-exactness m1 vs m3, timing MMA m1 / m3 vs metalkern's
/// A8 body m1 / m3 (q38c production M = 1 / M = 3 path, 80 x 256 threads), weights rotated over copies beyond the SLC
pub fn bench() {
    use crate::metalkern::affine::{bodies_source, body_name, AOpts, Aff};
    use metal::*;
    use std::time::Instant;
    let mt = 3usize;
    let sites: Vec<(&str, usize, usize)> = vec![
        ("gin", 16480, 2560),
        ("ain", 13312, 2560),
        ("rsh", crate::eng::rsh(), 2560),
        ("out6 slice", 2560, 1024),
    ];
    let o1 = AOpts {
        rows: 1,
        gs: 64,
        gather: None,
    };
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    src += &bodies_source(&[Aff::A8], &[2560, 1024], &[1, mt], &o1);
    let mut names = vec![];
    for &(_, n, k) in &sites {
        for m in [1, mt] {
            let c = cfg(k, n, m);
            src += &kernel(&c);
            names.push(c.name());
            let w = format!("k_mk8_k{k}_n{n}_m{m}");
            src += &crate::eng::w_plain(&w, &body_name(Aff::A8, k, m, &o1), n);
            names.push(w);
        }
    }
    if std::env::var("Q38_MMA_DUMP").is_ok() {
        std::fs::write("target/ref_audit/q38_mma8.metal", &src).unwrap();
        println!("wrote target/ref_audit/q38_mma8.metal");
        return;
    }
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    if std::env::var("Q38_MMA_COMPILE").is_ok() {
        for n in &names {
            let p = pso(n);
            println!(
                "{n}: maxThreads {} tgmem {}",
                p.max_total_threads_per_threadgroup(),
                p.static_threadgroup_memory_length()
            );
        }
        return;
    }
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let mk = |v: &[u8]| dev.new_buffer_with_data(v.as_ptr() as *const _, v.len() as u64, sh);
    let by = |v: &[f32]| {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec()
    };
    let it: usize = std::env::var("Q38_FRT_IT")
        .map(|v| v.parse().unwrap())
        .unwrap_or(200);
    let tobf = |f: f32| (f.to_bits() >> 16) as u32;
    let bff = |h: u32| f32::from_bits(h << 16) as f64;
    let mut tot = [0f64; 4];
    for &(name, n, k) in &sites {
        let ng = k / 64;
        let qv: Vec<u8> = (0..n * k).map(|_| rnd() as u8).collect();
        let sbv: Vec<u32> = (0..n * ng)
            .map(|_| {
                let sc = 1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0);
                let b = -(120.0 + (rnd() % 16) as f32) * sc;
                tobf(sc) | (tobf(b) << 16)
            })
            .collect();
        let xt: Vec<Vec<f32>> = (0..mt)
            .map(|_| {
                (0..k)
                    .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
                    .collect()
            })
            .collect();
        let yref: Vec<Vec<f64>> = (0..mt)
            .map(|t| {
                (0..n)
                    .map(|r| {
                        (0..k)
                            .map(|j| {
                                let w = sbv[r * ng + j / 64];
                                (bff(w & 0xffff) * qv[r * k + j] as f64 + bff(w >> 16))
                                    * xt[t][j] as f64
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let wp = repack(&qv, n, k);
        let bytes = n * k + 4 * n * ng;
        let copies = if it < 10 {
            1
        } else {
            (256usize << 20).div_ceil(bytes).max(2)
        };
        let qb: Vec<Buffer> = (0..copies).map(|_| mk(&qv)).collect();
        let wb: Vec<Buffer> = (0..copies).map(|_| mk(&wp)).collect();
        let sbb: Vec<Buffer> = (0..copies)
            .map(|_| {
                mk(unsafe { std::slice::from_raw_parts(sbv.as_ptr() as *const u8, sbv.len() * 4) })
            })
            .collect();
        let x3 = mk(&by(&xt.concat()));
        let x1: Vec<Buffer> = (0..mt).map(|t| mk(&by(&xt[t]))).collect();
        let y3 = dev.new_buffer((4 * mt * n) as u64, sh);
        let y1 = dev.new_buffer((4 * n) as u64, sh);
        // kernels: 0 MMA m1, 1 MMA m3, 2 mk m1, 3 mk m3: (pso, tgs, threads, mma?)
        let ks: Vec<(ComputePipelineState, usize, usize, bool)> = vec![
            {
                let c = cfg(k, n, 1);
                (pso(&c.name()), c.tgs(), c.threads(), true)
            },
            {
                let c = cfg(k, n, mt);
                (pso(&c.name()), c.tgs(), c.threads(), true)
            },
            (pso(&format!("k_mk8_k{k}_n{n}_m1")), 80, 256, false),
            (pso(&format!("k_mk8_k{k}_n{n}_m{mt}")), 80, 256, false),
        ];
        let enc = |e: &ComputeCommandEncoderRef,
                   kk: &(ComputePipelineState, usize, usize, bool),
                   xb: &Buffer,
                   yb: &Buffer,
                   i: usize| {
            e.set_compute_pipeline_state(&kk.0);
            e.set_buffer(0, Some(if kk.3 { &wb[i] } else { &qb[i] }), 0);
            e.set_buffer(1, Some(&sbb[i]), 0);
            e.set_buffer(2, Some(xb), 0);
            e.set_buffer(3, Some(yb), 0);
            e.dispatch_thread_groups(
                MTLSize::new(kk.1 as u64, 1, 1),
                MTLSize::new(kk.2 as u64, 1, 1),
            );
        };
        let run1 = |kk: &(ComputePipelineState, usize, usize, bool),
                    xb: &Buffer,
                    yb: &Buffer,
                    m: usize|
         -> Vec<f32> {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            enc(e, kk, xb, yb, 0);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, m * n) }.to_vec()
        };
        let err = |y: &[f32], t: usize, tr: usize| {
            let (mut me, mut mx) = (0f64, 0f64);
            for r in 0..n {
                me = me.max((y[t * n + r] as f64 - yref[tr][r]).abs());
                mx = mx.max(yref[tr][r].abs());
            }
            me / mx
        };
        let mut rep = String::new();
        for (lab, i1, i3) in [("MMA", 0usize, 1usize), ("mk", 2, 3)] {
            let y3v = run1(&ks[i3], &x3, &y3, mt);
            let e3 = (0..mt).map(|t| err(&y3v, t, t)).fold(0f64, f64::max);
            let (mut e1, mut nd) = (0f64, 0usize);
            for t in 0..mt {
                let y1v = run1(&ks[i1], &x1[t], &y1, 1);
                e1 = e1.max(err(&y1v, 0, t));
                nd += (0..n)
                    .filter(|&r| y1v[r].to_bits() != y3v[t * n + r].to_bits())
                    .count();
            }
            write!(rep, " {lab} err {e1:.1e}/{e3:.1e} m1!=m{mt} {nd} |").unwrap();
            if i1 == 0 {
                assert!(
                    e1 < 1e-5 && e3 < 1e-5,
                    "{name}: MMA8 mismatch ({e1:.2e} {e3:.2e})"
                );
            }
        }
        let mut us = [0f64; 4];
        for j in 0..4 {
            let (xb, yb) = if j % 2 == 0 {
                (&x1[0], &y1)
            } else {
                (&x3, &y3)
            };
            let mut ts = vec![];
            for _ in 0..5 {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                for i in 0..it {
                    enc(e, &ks[j], xb, yb, i % copies);
                }
                e.end_encoding();
                let t = Instant::now();
                cb.commit();
                cb.wait_until_completed();
                ts.push(t.elapsed().as_secs_f64() / it as f64);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            us[j] = ts[2] * 1e6;
            tot[j] += us[j];
        }
        let gb = |u: f64| bytes as f64 / u / 1e3;
        println!("{name:10} N{n:6} K{k:5} {:.1} MB{rep}", bytes as f64 / 1e6);
        println!("           MMA m1 {:6.1}us ({:3.0}GB/s) m{mt} {:6.1}us ({:3.0}GB/s) | mk m1 {:6.1}us ({:3.0}GB/s) m{mt} {:6.1}us ({:3.0}GB/s) | m{mt}: MMA/mk {:.2}x  [{}]",
            us[0], gb(us[0]), us[1], gb(us[1]), us[2], gb(us[2]), us[3], gb(us[3]), us[3] / us[1], cfg(k, n, mt).name());
    }
    println!(
        "sum: MMA m1 {:.0} m{mt} {:.0} us | mk m1 {:.0} m{mt} {:.0} us",
        tot[0], tot[1], tot[2], tot[3]
    );
}

/// `q38c mma16chk`: every A8 MMA site at M = 16: one k_mma16 dispatch vs the two <= 8-column k_mma8 chunks (eng.rs
/// mma8_chunk offsets), random codes / scales / x, y prefilled with NaN; pass = all rows written and bitwise equal
pub fn chk16() {
    use metal::*;
    let mt: usize = std::env::var("Q38_MMA16_M")
        .map(|v| v.parse().unwrap())
        .unwrap_or(16);
    let sites: Vec<(usize, usize, usize, usize, usize)> = vec![
        (2560, 16480, 1, 2560, 16480),
        (2560, 13312, 1, 2560, 13312),
        (2560, 12800, 1, 2560, 12800),
        (2560, crate::eng::rsh(), 1, 2560, crate::eng::rsh()),
        (1024, 2560, 6, 1024, 2560),
        (640, 2560, 1, 640, 11 * 2560),
    ];
    let mut src = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
    );
    let mut cf = vec![];
    for &(k, n, ns, xst, yst) in &sites {
        let c16 = cfg_s(k, n, mt, ns, xst, yst);
        assert!(
            c16.mt > 8 && c16.name().starts_with("k_mma16"),
            "Q38_MMA16 off?"
        );
        let ch: Vec<(M8, usize)> = (0..mt)
            .step_by(8)
            .map(|c0| {
                let mut c = cfg_s(k, n, (mt - c0).min(8), ns, xst, yst);
                if ns > 1 {
                    c.ml = mt;
                }
                (c, c0)
            })
            .collect();
        src += &kernel(&c16);
        for (c, _) in &ch {
            if !src.contains(&format!("kernel void {}(", c.name())) {
                src += &kernel(c);
            }
        }
        cf.push((c16, ch));
    }
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let tobf = |f: f32| (f.to_bits() >> 16) as u32;
    let mut bad = 0usize;
    for (c16, ch) in &cf {
        let (k, n, ns, xst, yst) = (c16.k, c16.n, c16.ns, c16.xst, c16.yst);
        let ng = k / 64;
        let qv: Vec<u8> = (0..ns * n * k).map(|_| rnd() as u8).collect();
        let sbv: Vec<u32> = (0..ns * n * ng)
            .map(|_| {
                let sc = 1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0);
                let b = -(120.0 + (rnd() % 16) as f32) * sc;
                tobf(sc) | (tobf(b) << 16)
            })
            .collect();
        let xv: Vec<f32> = (0..ns * mt * xst)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();
        let ylen = ns * mt * yst;
        let wb = dev.new_buffer_with_data(qv.as_ptr() as *const _, qv.len() as u64, sh);
        let sbb = dev.new_buffer_with_data(sbv.as_ptr() as *const _, (4 * sbv.len()) as u64, sh);
        let xb = dev.new_buffer_with_data(xv.as_ptr() as *const _, (4 * xv.len()) as u64, sh);
        let nan = vec![f32::NAN; ylen];
        let mk_y = || dev.new_buffer_with_data(nan.as_ptr() as *const _, (4 * ylen) as u64, sh);
        let (ya, yb) = (mk_y(), mk_y());
        let p16 = pso(&c16.name());
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(&p16);
        e.set_buffer(0, Some(&wb), 0);
        e.set_buffer(1, Some(&sbb), 0);
        e.set_buffer(2, Some(&xb), 0);
        e.set_buffer(3, Some(&ya), 0);
        e.dispatch_thread_groups(
            MTLSize::new(c16.tgs() as u64, 1, 1),
            MTLSize::new(c16.threads() as u64, 1, 1),
        );
        for (c, c0) in ch {
            e.set_compute_pipeline_state(&pso(&c.name()));
            e.set_buffer(0, Some(&wb), 0);
            e.set_buffer(1, Some(&sbb), 0);
            e.set_buffer(2, Some(&xb), (4 * c0 * xst) as u64);
            e.set_buffer(3, Some(&yb), (4 * c0 * yst) as u64);
            e.dispatch_thread_groups(
                MTLSize::new(c.tgs() as u64, 1, 1),
                MTLSize::new(c.threads() as u64, 1, 1),
            );
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let a = unsafe { std::slice::from_raw_parts(ya.contents() as *const f32, ylen) };
        let b = unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, ylen) };
        // written rows: slice s, token t, rows 0..n at (s * mt + t) * yst
        let (mut nd, mut nn) = (0usize, 0usize);
        for s in 0..ns {
            for t in 0..mt {
                for r in 0..n {
                    let i = (s * mt + t) * yst + r;
                    if !a[i].is_finite() || !b[i].is_finite() {
                        nn += 1;
                    } else if a[i].to_bits() != b[i].to_bits() {
                        nd += 1;
                    }
                }
            }
        }
        bad += nd + nn;
        println!(
            "mma16chk {} (tgs {} x {} thr, TG mem {} B) vs {} chunks: diff {nd} unwritten {nn} {}",
            c16.name(),
            c16.tgs(),
            c16.threads(),
            p16.static_threadgroup_memory_length(),
            ch.len(),
            if nd + nn == 0 { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "mma16chk: {}",
        if bad == 0 {
            "ALL PASS (bitwise)"
        } else {
            "FAIL"
        }
    );
}
