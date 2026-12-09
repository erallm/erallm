use super::*;

/// `q38c bpm`: every M = 2 site: BP-SWAR-M vs the f64 reference (both tokens), then timing of one BP-SWAR-M dispatch vs the
/// per-token FRT loop (2 x frt (+ frsum); weights rotated over copies beyond the SLC). Q38_FRT_P=4: FRT4a sites.
pub fn bench() {
    use crate::frt::{cfg_for, f2h, fwht, h2f, pack, pack4};
    use metal::*;
    use std::time::Instant;
    let np: usize = std::env::var("Q38_FRT_P")
        .map(|v| v.parse().unwrap())
        .unwrap_or(3);
    let mt: usize = std::env::var("Q38_BPM_MT")
        .map(|v| v.parse().unwrap())
        .unwrap_or(2);
    let sites: Vec<(&str, usize, usize)> = if np == 4 {
        vec![
            ("gin pad", 16512, 2560),
            ("ain qkv", 13312, 2560),
            ("ple kv", 12800, 2560),
            ("out6/o", 2560, 6144),
            ("shexp gu", 1280, 2560),
            ("shexp dn", 2560, 640),
        ]
    } else {
        vec![
            ("gin qkvz", 16384, 2560),
            ("ain qkv", 13312, 2560),
            ("out6/o", 2560, 6144),
            ("shexp gu", 1280, 2560),
            ("shexp dn", 2560, 640),
        ]
    };
    let bcs: Vec<Bcfg> = sites.iter().map(|&(_, n, k)| cfg(k, n, np, mt)).collect();
    let fcs: Vec<crate::frt::Cfg> = sites
        .iter()
        .map(|&(_, n, k)| {
            let c = cfg_for(k, n, np);
            if k == 6144 {
                crate::frt::Cfg { xm: mt, ..c }
            } else {
                c
            }
        })
        .collect();
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    for c in &bcs {
        src += &kernel(c);
    }
    for c in &fcs {
        src += &crate::frt::kernel(c);
    }
    src += &crate::frt::sum_kernel();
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
    let psum = pso("k_frsum");
    let mut z = 0x2545F4914F6CDD1Du64;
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
    let (mut tb, mut tf) = (0.0, 0.0);
    for (((name, n, k), c), fc) in sites.iter().zip(&bcs).zip(&fcs) {
        let (n, k) = (*n, *k);
        let sliced = k == 6144;
        // tokens' x in the plain [t][K] layout; the K-sliced copy for out6
        let xt: Vec<Vec<f32>> = (0..mt)
            .map(|_| {
                (0..k)
                    .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
                    .collect()
            })
            .collect();
        let sgv: Vec<f32> = (0..k)
            .map(|_| if rnd() & 1 == 1 { 1.0 } else { -1.0 })
            .collect();
        let sgv_pre = sgv.clone();
        let xraw = xt.clone();
        // pre-rotated activations for the Q38_BPM_PREROT kernels (the per-token FRT loop then sees rotated x: timing only)
        let xt: Vec<Vec<f32>> = if np == 3 && c.hb == 0 {
            xt.iter()
                .map(|x| {
                    let mut r: Vec<f64> = (0..k).map(|i| (x[i] * sgv_pre[i]) as f64).collect();
                    for b in r.chunks_mut(128) {
                        fwht(b);
                    }
                    r.iter().map(|&v| v as f32).collect()
                })
                .collect()
        } else {
            xt
        };
        let xl: Vec<f32> = if sliced {
            let mut v = vec![0f32; mt * k];
            for t in 0..mt {
                for i in 0..k {
                    v[(i / 1024) * mt * 1024 + t * 1024 + i % 1024] = xt[t][i];
                }
            }
            v
        } else {
            xt.concat()
        };

        let (pl, dd, yref): (Vec<u32>, Vec<u8>, Vec<Vec<f64>>) = if np == 4 {
            let qw: Vec<u32> = (0..n * k / 8).map(|_| rnd() as u32).collect();
            let tobf = |f: f32| (f.to_bits() >> 16) as u16;
            let bff = |h: u16| f32::from_bits((h as u32) << 16) as f64;
            let sc: Vec<u16> = (0..n * k / 64)
                .map(|_| tobf(1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0)))
                .collect();
            let bi: Vec<u16> = sc
                .iter()
                .map(|&h| {
                    tobf(-(7.5 + (rnd() % 100) as f32 / 100.0) * f32::from_bits((h as u32) << 16))
                })
                .collect();
            let yr = (0..mt)
                .map(|t| {
                    (0..n)
                        .map(|r| {
                            (0..k)
                                .map(|j| {
                                    let qv = (qw[(r * k + j) / 8] >> (4 * (j % 8))) & 15;
                                    let g = r * (k / 64) + j / 64;
                                    (bff(sc[g]) * qv as f64 + bff(bi[g])) * xt[t][j] as f64
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let (p, sb) = pack4(&qw, &sc, &bi, n, k);
            (
                p,
                unsafe { std::slice::from_raw_parts(sb.as_ptr() as *const u8, sb.len() * 4) }
                    .to_vec(),
                yr,
            )
        } else {
            let codes: Vec<u8> = (0..n * k).map(|_| (rnd() % 8) as u8).collect();
            let dh: Vec<u16> = (0..n * k / c.gs)
                .map(|_| f2h(1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0)))
                .collect();
            let yr = (0..mt)
                .map(|t| {
                    let mut xr: Vec<f64> = (0..k).map(|i| (xraw[t][i] * sgv[i]) as f64).collect();
                    for b in xr.chunks_mut(128) {
                        fwht(b);
                    }
                    (0..n)
                        .map(|r| {
                            (0..k)
                                .map(|j| {
                                    36.0 * h2f(dh[r * (k / c.gs) + j / c.gs]) as f64
                                        * (codes[r * k + j] as f64 - 3.5)
                                        * xr[j]
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let (p, d) = pack(&codes, &dh, n, k, c.gs);
            (
                p,
                unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 2) }
                    .to_vec(),
                yr,
            )
        };
        let bytes = pl.len() * 4 + dd.len();
        let it: usize = std::env::var("Q38_FRT_IT")
            .map(|v| v.parse().unwrap())
            .unwrap_or(200);
        let copies = if it < 10 {
            1
        } else {
            (256usize << 20).div_ceil(bytes).max(2)
        };
        let pb: Vec<Buffer> = (0..copies)
            .map(|_| {
                mk(unsafe { std::slice::from_raw_parts(pl.as_ptr() as *const u8, pl.len() * 4) })
            })
            .collect();
        let db: Vec<Buffer> = (0..copies).map(|_| mk(&dd)).collect();
        let xb = mk(&by(&xl));
        let sgb = mk(&by(&sgv));
        let ys = if sliced { 6 * mt * n } else { mt * n };
        let yb = dev.new_buffer((4 * ys) as u64, sh);
        let part = dev.new_buffer((4 * fc.ks * n) as u64, sh);
        let st: [u32; 4] = if sliced {
            [1024, (mt * 1024) as u32, n as u32, (mt * n) as u32]
        } else {
            [k as u32, 0, n as u32, 0]
        };
        let pbm = pso(&c.name());
        let pfr = pso(&fc.name());
        let enc_b = |e: &ComputeCommandEncoderRef, i: usize| {
            e.set_compute_pipeline_state(&pbm);
            e.set_buffer(0, Some(&pb[i]), 0);
            e.set_buffer(1, Some(&db[i]), 0);
            e.set_buffer(2, Some(&xb), 0);
            e.set_buffer(3, Some(&yb), 0);
            e.set_buffer(4, Some(&sgb), 0);
            e.set_bytes(5, 16, st.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(c.tgs() as u64, 1, 1),
                MTLSize::new(c.threads() as u64, 1, 1),
            );
        };
        // the q38c per-token FRT loop (eng.rs dense, M > 1)
        let nk = [n as u32, fc.ks as u32];
        let enc_f = |e: &ComputeCommandEncoderRef, i: usize| {
            for t in 0..mt as u64 {
                e.set_compute_pipeline_state(&pfr);
                e.set_buffer(0, Some(&pb[i]), 0);
                e.set_buffer(1, Some(&db[i]), 0);
                e.set_buffer(4, Some(&sgb), 0);
                if sliced {
                    e.set_buffer(2, Some(&xb), 4 * 1024 * t);
                    e.set_buffer(3, Some(&yb), 4 * n as u64 * t);
                } else {
                    e.set_buffer(2, Some(&xb), 4 * k as u64 * t);
                    e.set_buffer(
                        3,
                        Some(if fc.ks == 1 { &yb } else { &part }),
                        if fc.ks == 1 { 4 * n as u64 * t } else { 0 },
                    );
                }
                e.dispatch_thread_groups(
                    MTLSize::new(fc.tgs() as u64, 1, 1),
                    MTLSize::new(fc.threads() as u64, 1, 1),
                );
                if !sliced && fc.ks > 1 {
                    e.set_compute_pipeline_state(&psum);
                    e.set_buffer(0, Some(&part), 0);
                    e.set_buffer(1, Some(&yb), 4 * n as u64 * t);
                    e.set_bytes(2, 8, nk.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(256) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
            }
        };
        let read = |yb: &Buffer| -> Vec<Vec<f32>> {
            let y: &[f32] = unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, ys) };
            (0..mt)
                .map(|t| {
                    (0..n)
                        .map(|r| {
                            if sliced {
                                (0..6).map(|sl| y[(sl * mt + t) * n + r]).sum()
                            } else {
                                y[t * n + r]
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let mut errs = vec![];
        for enc in [&enc_b as &dyn Fn(&ComputeCommandEncoderRef, usize), &enc_f] {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            enc(e, 0);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let y = read(&yb);
            let (mut me, mut mx) = (0f64, 0f64);
            for t in 0..mt {
                for r in 0..c.nv {
                    me = me.max((y[t][r] as f64 - yref[t][r]).abs());
                    mx = mx.max(yref[t][r].abs());
                }
            }
            errs.push(me / mx);
        }
        let mut us = vec![];
        for enc in [&enc_b as &dyn Fn(&ComputeCommandEncoderRef, usize), &enc_f] {
            let mut ts = vec![];
            for _ in 0..5 {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                for i in 0..it {
                    enc(e, i % copies);
                }
                e.end_encoding();
                let t = Instant::now();
                cb.commit();
                cb.wait_until_completed();
                ts.push(t.elapsed().as_secs_f64() / it as f64);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            us.push(ts[2] * 1e6);
        }
        tb += us[0];
        tf += us[1];
        println!("{name:9} N{n:6} K{k:6} {:34} err bpm {:.1e} frt {:.1e} | bpm {:6.1} us {:4.0} GB/s | frt x{mt} {:6.1} us | {:.2}x",
            c.name(), errs[0], errs[1], us[0], bytes as f64 / us[0] / 1e3, us[1], us[1] / us[0]);
        assert!(
            errs[0] < if c.half || c.hx { 3e-3 } else { 1e-5 },
            "{name}: BP-SWAR-M mismatch"
        );
    }
    println!(
        "sum of site times: bpm {tb:.0} us vs per-token frt {tf:.0} us ({:.2}x)",
        tf / tb
    );
}
