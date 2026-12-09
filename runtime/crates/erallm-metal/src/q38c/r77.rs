//! R77 bf16mchk: the BF16-router M-token kernels (k_rtr_bf16_m{M}, k_shgu{_mM}) against the R71 per-token path
//! (k_rtr_bf16 + the k_rsh wrapper, one dispatch pair per token) on random weights, bit for bit, M = 1 .. MMAX.
//! Also times both paths per M (Q38_R77_BENCH=n dispatch rounds; direct dispatch, n <= 1000).
use crate::eng::{library_src, ne, ne_init, rsh, shgu_chunks, shgu_name, MMAX};
use metal::*;

pub fn chk() {
    // the full-model NE (512) unless Q38_R77_NE says otherwise (288 = REAP)
    ne_init(
        std::env::var("Q38_R77_NE")
            .map(|v| v.parse().unwrap())
            .unwrap_or(512),
    );
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&library_src(), &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(
            &lib.get_function(n, None)
                .unwrap_or_else(|e| panic!("{n}: {e}")),
        )
        .unwrap()
    };
    let (ne, ys, d) = (ne(), rsh(), 2560usize);
    let (nsh, rows_old) = (1280usize, rsh());
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let mut unif = |a: f32| {
        let r = rnd();
        ((r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    };
    let tobf = |f: f32| (f.to_bits() >> 16) as u32;
    let sh = MTLResourceOptions::StorageModeShared;
    let nb = |bytes: usize| dev.new_buffer(bytes as u64, sh);
    // BF16 router [NE][2560]; 8-bit shared gate|up rows_old rows (the old wrapper reads 512 rows past the 1280: random too)
    let w: Vec<u16> = (0..ne * d).map(|_| tobf(unif(0.05)) as u16).collect();
    let qs: Vec<u8> = (0..rows_old * d)
        .map(|_| ((unif(1.0) + 1.0) * 127.99) as u8)
        .collect();
    let sb: Vec<u32> = (0..rows_old * d / 64)
        .map(|_| tobf(unif(0.02)) | (tobf(unif(0.5)) << 16))
        .collect();
    let x: Vec<f32> = (0..MMAX * d).map(|_| unif(1.0)).collect();
    let up = |v: &[u8]| {
        let b = nb(v.len());
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut u8, v.len());
        }
        b
    };
    let bytes = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) }.to_vec();
    let (bw, bq, bs, bx) = (
        up(&bytes(w.as_ptr() as _, w.len() * 2)),
        up(&qs),
        up(&bytes(sb.as_ptr() as _, sb.len() * 4)),
        up(&bytes(x.as_ptr() as _, x.len() * 4)),
    );
    let disp = |e: &ComputeCommandEncoderRef,
                k: &ComputePipelineState,
                b: &[(&BufferRef, u64)],
                g: usize| {
        e.set_compute_pipeline_state(k);
        for (i, (bb, o)) in b.iter().enumerate() {
            e.set_buffer(i as u64, Some(bb), *o);
        }
        e.dispatch_thread_groups(MTLSize::new(g as u64, 1, 1), MTLSize::new(256, 1, 1));
    };
    let (k_r1, k_rsh) = (pso("k_rtr_bf16"), pso("k_rsh"));
    // R71 path, token t into its own 2 * rsh() slot (the old wrapper's extra rows land in the slot's second half)
    let old = |m: usize, y: &BufferRef, e: &ComputeCommandEncoderRef| {
        for t in 0..m {
            disp(
                e,
                &k_r1,
                &[
                    (&bw, 0),
                    (&bx, (4 * d * t) as u64),
                    (y, (4 * 2 * ys * t) as u64),
                ],
                ne / 8,
            );
            disp(
                e,
                &k_rsh,
                &[
                    (&bq, 0),
                    (&bs, 0),
                    (&bx, (4 * d * t) as u64),
                    (y, (4 * (2 * ys * t + ne)) as u64),
                ],
                80,
            );
        }
    };
    let ks: Vec<(ComputePipelineState, ComputePipelineState)> = (1..=MMAX)
        .map(|m| {
            (
                if m == 1 {
                    pso("k_rtr_bf16")
                } else {
                    pso(&format!("k_rtr_bf16_m{m}"))
                },
                pso(&shgu_name(m)),
            )
        })
        .collect();
    // the engine's R77 dispatch (router once, shared gate|up in shgu_chunks); parts: 1 = router only, 2 = shared only, 3 = both
    let newp = |m: usize, y: &BufferRef, e: &ComputeCommandEncoderRef, parts: u32| {
        if parts & 1 != 0 {
            disp(e, &ks[m - 1].0, &[(&bw, 0), (&bx, 0), (y, 0)], ne / 8);
        }
        if parts & 2 != 0 {
            for (t0, mc) in shgu_chunks(m) {
                disp(
                    e,
                    &ks[mc - 1].1,
                    &[
                        (&bq, 0),
                        (&bs, 0),
                        (&bx, (4 * d * t0) as u64),
                        (y, (4 * (ys * t0 + ne)) as u64),
                    ],
                    80,
                );
            }
        }
    };
    let new = |m: usize, y: &BufferRef, e: &ComputeCommandEncoderRef| newp(m, y, e, 3);
    let run = |f: &dyn Fn(&ComputeCommandEncoderRef)| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        f(e);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    };
    let yo = nb(4 * 2 * ys * MMAX + 4 * ys);
    unsafe {
        std::ptr::write_bytes(yo.contents() as *mut u8, 0xff, 4 * 2 * ys * MMAX + 4 * ys);
    }
    run(&|e| old(MMAX, &yo, e));
    let ov = unsafe { std::slice::from_raw_parts(yo.contents() as *const u32, 2 * ys * MMAX) };
    // f64 reference of token 0 (router row 0, shared row 0) as a sanity anchor
    let r0: f64 = (0..d)
        .map(|k| f32::from_bits((w[k] as u32) << 16) as f64 * x[k] as f64)
        .sum();
    let s0: f64 = (0..d)
        .map(|k| {
            let g = sb[k / 64];
            (f32::from_bits(g << 16) as f64 * qs[k] as f64 + f32::from_bits(g & 0xffff0000) as f64)
                * x[k] as f64
        })
        .sum();
    println!("bf16mchk old path token 0: router[0] {:.6e} (f64 {r0:.6e}), shared[0] {:.6e} (f64 {s0:.6e})", f32::from_bits(ov[0]), f32::from_bits(ov[ne]));
    let mut bad_all = 0usize;
    for m in 1..=MMAX {
        let yn = nb(4 * ys * m);
        unsafe {
            std::ptr::write_bytes(yn.contents() as *mut u8, 0xff, 4 * ys * m);
        }
        run(&|e| new(m, &yn, e));
        let nv = unsafe { std::slice::from_raw_parts(yn.contents() as *const u32, ys * m) };
        let (mut br, mut bsh, mut nf) = (0usize, 0usize, 0usize);
        for t in 0..m {
            for r in 0..ys {
                let (a, b) = (nv[t * ys + r], ov[2 * ys * t + r]);
                if !f32::from_bits(a).is_finite() {
                    nf += 1;
                }
                if a != b {
                    if r < ne {
                        br += 1
                    } else {
                        bsh += 1
                    }
                }
            }
        }
        bad_all += br + bsh + nf;
        println!("bf16mchk M={m}: router bitwise diffs {br}/{} shared gate|up diffs {bsh}/{} non-finite {nf} {}", ne * m, nsh * m, if br + bsh + nf == 0 { "PASS" } else { "FAIL" });
    }
    let nbench: usize = std::env::var("Q38_R77_BENCH")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0);
    assert!(nbench <= 1000, "Q38_R77_BENCH <= 1000");
    if nbench > 0 {
        let yb = nb(4 * 2 * ys * MMAX + 4 * ys);
        for m in 1..=MMAX {
            let mut tm = |f: &dyn Fn(&ComputeCommandEncoderRef)| {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                for _ in 0..nbench {
                    f(e);
                }
                e.end_encoding();
                let t0 = std::time::Instant::now();
                cb.commit();
                cb.wait_until_completed();
                t0.elapsed().as_secs_f64() * 1e6 / nbench as f64
            };
            let (o, n) = (tm(&|e| old(m, &yb, e)), tm(&|e| new(m, &yb, e)));
            let (o2, n2) = (tm(&|e| old(m, &yb, e)), tm(&|e| new(m, &yb, e)));
            let (o, n) = ((o + o2) / 2.0, (n + n2) / 2.0);
            let (nr, ng) = (tm(&|e| newp(m, &yb, e, 1)), tm(&|e| newp(m, &yb, e, 2)));
            println!("bf16mbench M={m}: old {o:.2} us  new {n:.2} us (router {nr:.2} + shared {ng:.2}, chunks {:?})  (saves {:.2} us per layer-step, x{:.3}; 47 layers: {:.3} ms/step)", shgu_chunks(m), o - n, n / o, 47.0 * (o - n) / 1e3);
        }
    }
    assert!(bad_all == 0, "bf16mchk FAIL");
}
