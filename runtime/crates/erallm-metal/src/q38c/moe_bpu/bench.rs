use super::*;

/// `q38c bpu [shared=3]`: synthetic SEP experts (64 per matrix, beyond the SLC), M = 2 token routings sharing `shared`
/// experts: LUT egu/edn (moe_frt, once per token) vs the expert-union kernels at M = 1 and M = 2 (outputs compared).
pub fn bench(shared: usize) {
    use metal::*;
    use std::time::Instant;
    let ne = 64usize;
    let (lg, ld) = (crate::moe_frt::egu_cfg(), crate::moe_frt::edn_cfg());
    let (g1c, d1c, g2c, d2c) = (egu_cfg(1), edn_cfg(1), egu_cfg(2), edn_cfg(2));
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    src += &crate::moe_frt::gen_egu_frt(&lg);
    src += &crate::moe_frt::gen_edn_frt(&ld);
    for c in [&g1c, &g2c] {
        src += &egu(c);
    }
    for c in [&d1c, &d2c] {
        src += &edn(c);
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
    let mkf =
        |v: &[f32]| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, sh);
    let mku =
        |v: &[u32]| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, sh);
    let tobf = |f: f32| (f.to_bits() >> 16) as u32;
    // SEP planes are random words (any bit pattern is a valid code set); s ~ 1e-2, b ~ -8 s
    let mut sbm = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| {
                let s = 1e-2 * (1.0 + (rnd() % 1000) as f32 / 1000.0);
                tobf(s) | tobf(-7.5 * s) << 16
            })
            .collect()
    };
    let gsb = sbm(ne * (D / 64) * 2 * INTER);
    let dsb = sbm(ne * (INTER / 64) * D);
    let gp: Vec<u32> = (0..ne * (D / 32) * 4 * 2 * INTER)
        .map(|_| rnd() as u32)
        .collect();
    let dp: Vec<u32> = (0..ne * (INTER / 32) * 4 * D)
        .map(|_| rnd() as u32)
        .collect();
    let (gpb, gsbb, dpb, dsbb) = (mku(&gp), mku(&gsb), mku(&dp), mku(&dsb));
    let x: Vec<f32> = (0..2 * D)
        .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    let act: Vec<f32> = (0..2 * 10 * INTER)
        .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    let (xb, ab) = (mkf(&x), mkf(&act));
    let fp = dev.new_buffer((4 * 2 * EGU_PART) as u64, sh);
    let pd = dev.new_buffer((4 * 2 * 11 * D) as u64, sh);
    let it = 100usize;
    // routings: it distinct pairs, token 1 shares `shared` experts with token 0 (at shuffled ranks)
    let eids: Vec<Vec<u32>> = (0..it)
        .map(|_| {
            let mut pool: Vec<u32> = (0..ne as u32).collect();
            for i in (1..pool.len()).rev() {
                let j = (rnd() % (i as u64 + 1)) as usize;
                pool.swap(i, j);
            }
            let a: Vec<u32> = pool[..10].to_vec();
            let mut b: Vec<u32> = a[..shared]
                .iter()
                .cloned()
                .chain(pool[10..20 - shared].iter().cloned())
                .collect();
            for i in (1..10).rev() {
                let j = (rnd() % (i as u64 + 1)) as usize;
                b.swap(i, j);
            }
            a.into_iter().chain(b).collect()
        })
        .collect();
    let eb: Vec<Buffer> = eids.iter().map(|e| mku(e)).collect();
    let (plg, pld, pg1, pd1, pg2, pd2) = (
        pso(&lg.name()),
        pso(&ld.name()),
        pso(&g1c.egu_name()),
        pso(&d1c.edn_name()),
        pso(&g2c.egu_name()),
        pso(&d2c.edn_name()),
    );
    let disp = |e: &ComputeCommandEncoderRef,
                p: &ComputePipelineState,
                bufs: &[(&Buffer, u64)],
                tgs: usize,
                th: usize| {
        e.set_compute_pipeline_state(p);
        for (i, (b, o)) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.dispatch_thread_groups(
            MTLSize::new(tgs as u64, 1, 1),
            MTLSize::new(th as u64, 1, 1),
        );
    };
    // variant 0: LUT per token; 1: union M=1 per token; 2: union M=2
    let enc = |e: &ComputeCommandEncoderRef, v: usize, i: usize| {
        let ebi = &eb[i];
        match v {
            0 | 1 => {
                for t in 0..2u64 {
                    if v == 0 {
                        disp(
                            e,
                            &plg,
                            &[
                                (&gpb, 0),
                                (&gsbb, 0),
                                (&xb, 4 * D as u64 * t),
                                (&fp, 4 * EGU_PART as u64 * t),
                                (ebi, 40 * t),
                            ],
                            lg.tgs(),
                            lg.threads(),
                        );
                        disp(
                            e,
                            &pld,
                            &[
                                (&dpb, 0),
                                (&dsbb, 0),
                                (&ab, 4 * 6400 * t),
                                (&pd, 4 * 11 * D as u64 * t),
                                (ebi, 40 * t),
                            ],
                            ld.tgs(),
                            ld.threads(),
                        );
                    } else {
                        disp(
                            e,
                            &pg1,
                            &[
                                (&gpb, 0),
                                (&gsbb, 0),
                                (&xb, 4 * D as u64 * t),
                                (&fp, 4 * EGU_PART as u64 * t),
                                (ebi, 40 * t),
                            ],
                            g1c.egu_tgs(),
                            g1c.threads(),
                        );
                        disp(
                            e,
                            &pd1,
                            &[
                                (&dpb, 0),
                                (&dsbb, 0),
                                (&ab, 4 * 6400 * t),
                                (&pd, 4 * 11 * D as u64 * t),
                                (ebi, 40 * t),
                            ],
                            d1c.edn_tgs(),
                            d1c.threads(),
                        );
                    }
                }
            }
            _ => {
                disp(
                    e,
                    &pg2,
                    &[(&gpb, 0), (&gsbb, 0), (&xb, 0), (&fp, 0), (ebi, 0)],
                    g2c.egu_tgs(),
                    g2c.threads(),
                );
                disp(
                    e,
                    &pd2,
                    &[(&dpb, 0), (&dsbb, 0), (&ab, 0), (&pd, 0), (ebi, 0)],
                    d2c.edn_tgs(),
                    d2c.threads(),
                );
            }
        }
    };
    let run1 = |v: usize, i: usize| -> (Vec<f32>, Vec<f32>) {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        enc(e, v, i);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        unsafe {
            (
                std::slice::from_raw_parts(fp.contents() as *const f32, 2 * EGU_PART).to_vec(),
                std::slice::from_raw_parts(pd.contents() as *const f32, 2 * 11 * D).to_vec(),
            )
        }
    };
    let (rf, rd) = run1(0, 0);
    let rel = |a: &[f32], b: &[f32], idx: &dyn Fn(usize) -> bool| {
        let (mut me, mut mx) = (0f64, 0f64);
        for i in 0..a.len() {
            if idx(i) {
                me = me.max((a[i] - b[i]).abs() as f64);
                mx = mx.max(b[i].abs() as f64);
            }
        }
        me / mx
    };
    let pdv = |i: usize| (i % (11 * D)) < 10 * D;
    for v in [1, 2] {
        let (f, d) = run1(v, 0);
        println!(
            "variant {v} vs LUT: egu partial rel err {:.1e}, edn rel err {:.1e}",
            rel(&f, &rf, &|_| true),
            rel(&d, &rd, &pdv)
        );
    }
    let (f1, d1) = run1(1, 0);
    let (f2, d2) = run1(2, 0);
    println!(
        "union M=2 vs M=1 bit-identical: egu {} edn {}",
        f1.iter().zip(&f2).all(|(a, b)| a.to_bits() == b.to_bits()),
        d1.iter()
            .zip(&d2)
            .enumerate()
            .all(|(i, (a, b))| !pdv(i) || a.to_bits() == b.to_bits())
    );
    let names = ["LUT 2x M=1  ", "union 2x M=1", "union M=2   "];
    let mut us = [0f64; 3];
    for v in 0..3 {
        let mut ts = vec![];
        for _ in 0..5 {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            for i in 0..it {
                enc(e, v, i);
            }
            e.end_encoding();
            let t = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            ts.push(t.elapsed().as_secs_f64() / it as f64);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        us[v] = ts[2] * 1e6;
        println!(
            "{} egu+edn for 2 tokens ({shared} shared experts): {:7.1} us",
            names[v], us[v]
        );
    }
    println!(
        "union M=2 vs LUT per token: {:.2}x  (ideal bytes ratio {:.2}x)",
        us[0] / us[2],
        20.0 / (20 - shared) as f64
    );
}
