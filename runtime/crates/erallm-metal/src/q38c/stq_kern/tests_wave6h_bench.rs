//! Live M4 Max Metal GPU microbench (ignored) for the Wave 6L-2 dense K6 decode kernels on real 35B / 125B shapes:
//! per-dispatch GPU us of `k_stq_k6_{qkvz,qkvix,shgu_sk}_w6h_m{M}`, split-K `gdn.out` stage 1, and `k_plekv_w6h_m{M}`.
//! Weights live in a 640 MiB random pool; every dispatch reads a different region so the SLC cannot serve repeats.
//! env: `Q38_W6L2_ARCH` (`35b` | `125b`, default `35b`), `Q38_W6L2_REPS` (default 24).
use super::{mk_buf, Rng};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::wave6h_cfg::{
    self, k6_mma_name, k6_mma_threads, k6_qkvix_threads, k6_qkvz_threads, library, shgu_split_k,
    K6Kind,
};
use crate::stq_kern::{k6_sk_name, k6_sk_threads, k6_split_k, stq_msl_for, wave4_k6_library_src};
use metal::*;

fn gpu_us(cb: &CommandBufferRef) -> f64 {
    use metal::objc::{msg_send, sel, sel_impl};
    let (a, b): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
    (b - a) * 1e6
}

/// Mean GPU us per dispatch over `reps` serial dispatches (after one warm-up command buffer).
fn time_disp(q: &CommandQueue, reps: usize, f: &dyn Fn(&ComputeCommandEncoderRef, usize)) -> f64 {
    let mut best = f64::MAX;
    for round in 0..4 {
        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let n = if round == 0 { 2 } else { reps };
        for r in 0..n {
            f(enc, r + round * reps);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        if round > 0 {
            best = best.min(gpu_us(cb) / n as f64);
        }
    }
    best
}

/// Byte offset of the weight region for dispatch `r` (each region `need` bytes, 16 KiB aligned).
fn pool_off(r: usize, need: usize, pool: usize) -> u64 {
    let span = (need + 16383) & !16383;
    let slots = (pool / span).max(1);
    ((r * 7 + 3) % slots * span) as u64
}

#[test]
#[ignore = "Metal GPU microbench; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_decode_microbench() {
    let arch = std::env::var("Q38_W6L2_ARCH").unwrap_or_else(|_| "35b".into());
    let cfg = ModelCfg::from_arch_flag(&arch).unwrap();
    let reps: usize = std::env::var("Q38_W6L2_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let w6h_lib = dev
        .new_library_with_source(&library(&cfg), &opts)
        .expect("compile wave6h_decode.metal");
    let base_lib = dev
        .new_library_with_source(&stq_msl_for(&cfg), &opts)
        .expect("compile stq.metal");
    let w4_lib = dev
        .new_library_with_source(&wave4_k6_library_src(&cfg), &opts)
        .expect("compile wave4_k6_m6.metal");
    crate::model_cfg::init_global_cfg(cfg.clone());
    let eng_lib = dev
        .new_library_with_source(&crate::eng::library_src(), &opts)
        .expect("compile eng library");
    let pool_bytes = 640usize << 20;
    let mut rng = Rng(0x5EED_0001);
    let pool_v: Vec<u32> = (0..pool_bytes / 4).map(|_| rng.next_u32()).collect();
    let b_pool = mk_buf(&dev, &pool_v);
    drop(pool_v);
    let d = cfg.d;
    let mk_h = |n: usize, r: &mut Rng| {
        (0..n)
            .map(|_| ((r.next_u32() & 0x03FF) | 0x3800) as u16)
            .collect::<Vec<_>>()
    };
    let big = 8 * d
        .max(cfg.gdn_vd())
        .max(cfg.qsa_out_dim())
        .max(cfg.gdn_proj());
    let b_su = mk_buf(&dev, &mk_h(big, &mut rng));
    let b_sv = mk_buf(&dev, &mk_h(big, &mut rng));
    let x_f: Vec<f32> = (0..big)
        .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5)
        .collect();
    let b_x = mk_buf(&dev, &x_f);
    let b_y = dev.new_buffer((big * 8 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ix = dev.new_buffer((big * 4) as u64, MTLResourceOptions::StorageModeShared);
    let b_ctl = mk_buf(&dev, &[0u32; 8]);
    let ab_n = 2 * cfg.gdn_vh;
    let b_abq = mk_buf(&dev, &vec![0x5Au8; ab_n * d]);
    let b_absb = mk_buf(&dev, &vec![0x3C00_3A00u32; ab_n * (d / 128)]);
    let (gproj, gch, gvd) = (cfg.gdn_proj(), cfg.gdn_ch(), cfg.gdn_vd());
    let (qastr, qq, qkv, ixd) = (
        cfg.qsa_astr(),
        cfg.qsa_qrows(),
        cfg.qsa_kvrows(),
        cfg.idx_qk_out(),
    );
    let k6b = |n: usize, k: usize| n * k * 3 / 4;
    eprintln!("W6L2 bench arch={arch} reps={reps}");
    // Pass 0 warms the GPU clock (results discarded); pass 1 reports.
    for (pass, mt) in (0..2).flat_map(|p| [1usize, 2, 3, 4, 6].map(move |m| (p, m))) {
        for tag in ["scalar", "mma"] {
            let (mma, lib) = (tag == "mma", &w6h_lib);
            let pick = |kind: K6Kind, scalar: String, thr: u64| match mma {
                true => (k6_mma_name(kind, mt), k6_mma_threads(kind, mt)),
                false => (scalar, thr),
            };
            let pso = |name: &str| {
                dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
                    .unwrap()
            };
            // GDN qkv + z (+ fused a8 ab rows)
            let (kn, thr) = pick(
                K6Kind::Qkvz,
                format!("k_stq_k6_qkvz_w6h_m{mt}"),
                k6_qkvz_threads(mt),
            );
            let ps = pso(&kn);
            let ab_tgs = ab_n.div_ceil((thr / 32) as usize);
            let need = k6b(gch, d) + k6b(gvd, d);
            let desc: [[u32; 4]; 2] = [
                [(gch / 128) as u32, 1, gproj as u32, 0],
                [(gvd / 128) as u32, 1, gproj as u32, gch as u32],
            ];
            let c = [0u32, 2, ab_n as u32, (gch + gvd) as u32];
            let us = time_disp(&q, reps, &|e, r| {
                let o = pool_off(r, need, pool_bytes);
                e.set_compute_pipeline_state(&ps);
                e.set_buffer(0, Some(&b_pool), o);
                e.set_buffer(1, Some(&b_su), 0);
                e.set_buffer(2, Some(&b_sv), 0);
                e.set_buffer(3, Some(&b_pool), o + k6b(gch, d) as u64);
                e.set_buffer(4, Some(&b_su), 0);
                e.set_buffer(5, Some(&b_sv), 0);
                e.set_buffer(6, Some(&b_x), 0);
                e.set_buffer(7, Some(&b_y), 0);
                e.set_buffer(8, Some(&b_ctl), 0);
                e.set_buffer(9, Some(&b_abq), 0);
                e.set_buffer(10, Some(&b_absb), 0);
                e.set_bytes(11, 32, desc.as_ptr() as *const _);
                e.set_bytes(12, 16, c.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(((gch + gvd) / 128 + ab_tgs) as u64, 1, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
            let gbs = need as f64 / us / 1e3;
            if pass == 1 {
                eprintln!("W6L2 bench [{tag}] M={mt} qkvz_w6h: {us:.2} us ({gbs:.0} GB/s)");
            }

            // Attn q + k + v + ix
            let (kn, thr) = pick(
                K6Kind::Qkvix,
                format!("k_stq_k6_qkvix_w6h_m{mt}"),
                k6_qkvix_threads(mt),
            );
            let ps = pso(&kn);
            let ns = [qq, qkv, qkv, ixd];
            let offs: Vec<usize> = ns
                .iter()
                .scan(0usize, |acc, &n| {
                    let o = *acc;
                    *acc += k6b(n, d);
                    Some(o)
                })
                .collect();
            let need: usize = ns.iter().map(|&n| k6b(n, d)).sum();
            let desc: [[u32; 4]; 4] = [
                [(qq / 128) as u32, 1, qastr as u32, 0],
                [(qkv / 128) as u32, 1, qastr as u32, qq as u32],
                [(qkv / 128) as u32, 1, qastr as u32, (qq + qkv) as u32],
                [(ixd / 128) as u32, 1 | (1u32 << 16), ixd as u32, 0],
            ];
            let c = [0u32, 4, 0, 0];
            let us = time_disp(&q, reps, &|e, r| {
                let o = pool_off(r, need, pool_bytes);
                e.set_compute_pipeline_state(&ps);
                for (j, off) in offs.iter().enumerate() {
                    e.set_buffer(3 * j as u64, Some(&b_pool), o + *off as u64);
                    e.set_buffer(3 * j as u64 + 1, Some(&b_su), 0);
                    e.set_buffer(3 * j as u64 + 2, Some(&b_sv), 0);
                }
                e.set_buffer(12, Some(&b_x), 0);
                e.set_buffer(13, Some(&b_y), 0);
                e.set_buffer(14, Some(&b_ix), 0);
                e.set_buffer(15, Some(&b_ctl), 0);
                e.set_bytes(16, 64, desc.as_ptr() as *const _);
                e.set_bytes(17, 16, c.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(((qq + 2 * qkv + ixd) / 128) as u64, 1, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
            let gbs = need as f64 / us / 1e3;
            if pass == 1 {
                eprintln!("W6L2 bench [{tag}] M={mt} qkvix_w6h: {us:.2} us ({gbs:.0} GB/s)");
            }

            // Shared gate + up split-K (no co-scheduled top-K)
            let (kn, thr) = pick(K6Kind::ShguSk, format!("k_stq_k6_shgu_sk_w6h_m{mt}"), 256);
            let ps = pso(&kn);
            let (sh_i, sk) = (cfg.sh_inter, shgu_split_k(d, cfg.sh_inter));
            let nblk = sh_i / 128;
            let need = 2 * k6b(sh_i, d);
            let c = [sk as u32, 0, nblk as u32, 0];
            let c_rtr = [cfg.ne as u32, 0, mt as u32, 0];
            let us = time_disp(&q, reps, &|e, r| {
                let o = pool_off(r, need, pool_bytes);
                e.set_compute_pipeline_state(&ps);
                e.set_buffer(0, Some(&b_pool), o);
                e.set_buffer(1, Some(&b_su), 0);
                e.set_buffer(2, Some(&b_pool), o + k6b(sh_i, d) as u64);
                e.set_buffer(3, Some(&b_su), 0);
                e.set_buffer(4, Some(&b_x), 0);
                e.set_buffer(5, Some(&b_y), 0);
                e.set_buffer(6, Some(&b_ctl), 0);
                e.set_buffer(7, Some(&b_y), 0);
                e.set_buffer(8, Some(&b_ix), 0);
                e.set_buffer(9, Some(&b_ix), 0);
                e.set_bytes(10, 16, c.as_ptr() as *const _);
                e.set_bytes(11, 16, c_rtr.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((2 * nblk * sk) as u64, 1, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
            let gbs = need as f64 / us / 1e3;
            if pass == 1 {
                eprintln!(
                    "W6L2 bench [{tag}] M={mt} shgu_sk_w6h: {us:.2} us ({gbs:.0} GB/s, S={sk})"
                );
            }

            // gdn.out / attn.o split-K stage 1 (K-sliced x): baseline k_stq_k6_sk_m{M} and Wave 6L-2 k_stq_k6_sk_w6h_m{M}
            let base_lib = if mt <= 3 { &base_lib } else { &w4_lib };
            let base_ps = dev
                .new_compute_pipeline_state_with_function(
                    &base_lib.get_function(&k6_sk_name(mt), None).unwrap(),
                )
                .unwrap();
            let (name, ps, thr) = match mma {
                false => (k6_sk_name(mt), base_ps, k6_sk_threads(mt)),
                true => (
                    k6_mma_name(K6Kind::Sk, mt),
                    pso(&k6_mma_name(K6Kind::Sk, mt)),
                    k6_mma_threads(K6Kind::Sk, mt),
                ),
            };
            {
                let (k, n) = (gvd, d);
                let sk = k6_split_k(k, n);
                let need = k6b(n, k);
                let dims = [(k / 16) as u32, (n / 16) as u32, mt as u32, sk as u32];
                let o5 = [0u32, 0, k as u32, 1];
                let us = time_disp(&q, reps, &|e, r| {
                    let o = pool_off(r, need, pool_bytes);
                    e.set_compute_pipeline_state(&ps);
                    e.set_buffer(0, Some(&b_pool), o);
                    e.set_buffer(1, Some(&b_x), 0);
                    e.set_buffer(2, Some(&b_su), 0);
                    e.set_buffer(3, Some(&b_y), 0);
                    e.set_bytes(4, 16, dims.as_ptr() as *const _);
                    e.set_bytes(5, 16, o5.as_ptr() as *const _);
                    e.set_buffer(6, Some(&b_ctl), 0);
                    e.dispatch_thread_groups(
                        MTLSize::new((n / 128) as u64, sk as u64, 1),
                        MTLSize::new(thr, 1, 1),
                    );
                });
                let gbs = need as f64 / us / 1e3;
                if pass == 1 {
                    eprintln!("W6L2 bench M={mt} {name}: {us:.2} us ({gbs:.0} GB/s, S={sk})");
                }
            }
            let (pk, plib, ptg, pthr) = match mma {
                false => (
                    if mt == 1 {
                        "k_plekv".to_string()
                    } else {
                        format!("k_plekv_m{mt}")
                    },
                    &eng_lib,
                    80,
                    256,
                ),
                true => (
                    format!("k_plekv_w6h_m{mt}"),
                    lib,
                    wave6h_cfg::ple_tgs((cfg.hc + 1) * d),
                    wave6h_cfg::ple_threads(),
                ),
            };
            ple_bench(
                &dev,
                &q,
                (plib, &pk, ptg, pthr),
                &cfg,
                (&b_pool, pool_bytes),
                &b_x,
                &b_y,
                (mt, pass == 1),
                reps,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ple_bench(
    dev: &Device,
    q: &CommandQueue,
    (lib, name, ntg, thr): (&Library, &str, usize, u64),
    cfg: &ModelCfg,
    (b_pool, pool_bytes): (&Buffer, usize),
    b_x: &Buffer,
    b_y: &Buffer,
    (mt, report): (usize, bool),
    reps: usize,
) {
    let ps = dev
        .new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
        .unwrap();
    let (n, k) = ((cfg.hc + 1) * cfg.d, cfg.d);
    let (qb, sbb) = (n * k, n * (k / 64) * 4);
    let need = qb + sbb;
    let b_ctl = mk_buf(dev, &[0u32; 8]);
    let c = [n as u32, k as u32, 0u32, 0u32];
    let us = time_disp(q, reps, &|e, r| {
        let o = pool_off(r, need, pool_bytes);
        e.set_compute_pipeline_state(&ps);
        e.set_buffer(0, Some(b_pool), o);
        e.set_buffer(1, Some(b_pool), o + qb as u64);
        e.set_buffer(2, Some(b_x), 0);
        e.set_buffer(3, Some(b_y), 0);
        e.set_buffer(4, Some(&b_ctl), 0);
        e.set_bytes(5, 16, c.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(ntg as u64, 1, 1), MTLSize::new(thr, 1, 1));
    });
    let gbs = need as f64 / us / 1e3;
    if report {
        eprintln!("W6L2 bench M={mt} {name}: {us:.2} us ({gbs:.0} GB/s)");
    }
}

/// Writes `wave6h_decode.metal` for 35B and 125B to `$Q38_W6L2_DUMP_DIR` (A/B reference libraries).
#[test]
#[ignore = "writes MSL dumps; run manually"]
fn wave6l2_dump_wave6h_msl() {
    let dir = std::env::var("Q38_W6L2_DUMP_DIR").expect("Q38_W6L2_DUMP_DIR");
    for (tag, cfg) in [
        ("35b", ModelCfg::qwen4_35b()),
        ("125b", ModelCfg::qwen38_125b()),
    ] {
        std::fs::write(format!("{dir}/wave6h_decode_{tag}.metal"), library(&cfg)).unwrap();
        let qsa = crate::qsa::wave3_msl::wave3_complete_library_src(&cfg, 512, true, true);
        std::fs::write(format!("{dir}/wave3_qsa_w6h_{tag}.metal"), qsa).unwrap();
    }
}

/// Variant sweep of the MMA8 qkvz kernel (launch shape, decode-only, MMA-only) at `M = 1, 6` on 35B shapes.
#[test]
#[ignore = "Metal GPU microbench; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_k6_variants() {
    use crate::stq_kern::wave6h_cfg::K6MmaCfg;
    let cfg = ModelCfg::qwen4_35b();
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut src = library(&cfg);
    let mut vars: Vec<(String, usize, u64)> = Vec::new();
    let sweep: Vec<(usize, usize, usize, usize)> = std::env::var("Q38_W6L2_VARS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|t| {
                    let f: Vec<usize> = t
                        .split(':')
                        .map(|x| x.parse().unwrap_or_else(|_| panic!("Q38_W6L2_VARS: {t:?}")))
                        .collect();
                    assert_eq!(
                        f.len(),
                        4,
                        "Q38_W6L2_VARS: {t:?} is not nsg:tps:chunk:unroll"
                    );
                    (f[0], f[1], f[2], f[3])
                })
                .collect()
        })
        .unwrap_or_else(|| vec![(8, 2, 0, 1), (8, 2, 0, 2), (16, 2, 0, 2), (8, 1, 0, 2)]);
    for &(nsg, tps, chunk, unroll) in &sweep {
        let c = K6MmaCfg {
            nsg,
            tps,
            chunk,
            unroll,
        };
        if let Err(e) = c.validate(K6Kind::Qkvz) {
            panic!("Q38_W6L2_VARS: {e}");
        }
    }
    for m in [1usize, 3, 6] {
        for &(nsg, tps, chunk, unroll) in &sweep {
            let c = K6MmaCfg {
                nsg,
                tps,
                chunk,
                unroll,
            };
            let name = format!("k_v_qkvz_m{m}_s{nsg}_t{tps}_c{chunk}_u{unroll}");
            crate::stq_kern::msl_wave6h_k6::emit_k6_mma(&mut src, &name, K6Kind::Qkvz, m, c);
            vars.push((name, m, c.threads()));
        }
    }
    let lib = dev
        .new_library_with_source(&src, &opts)
        .expect("compile variant library");
    let mut pipes: Vec<(String, usize, u64, ComputePipelineState)> = Vec::new();
    for (name, m, thr) in &vars {
        let f = lib.get_function(name, None).unwrap();
        pipes.push((
            name.clone(),
            *m,
            *thr,
            dev.new_compute_pipeline_state_with_function(&f).unwrap(),
        ));
    }
    for m in [1usize, 3, 6] {
        let f = lib
            .get_function(&format!("k_stq_k6_qkvz_w6h_m{m}"), None)
            .unwrap();
        let ps = dev.new_compute_pipeline_state_with_function(&f).unwrap();
        pipes.push((format!("scalar_m{m}"), m, k6_qkvz_threads(m), ps));
    }
    let pool_bytes = 640usize << 20;
    let mut rng = Rng(0x5EED_0002);
    let pool_v: Vec<u32> = (0..pool_bytes / 4).map(|_| rng.next_u32()).collect();
    let b_pool = mk_buf(&dev, &pool_v);
    drop(pool_v);
    let d = cfg.d;
    let (gproj, gch, gvd) = (cfg.gdn_proj(), cfg.gdn_ch(), cfg.gdn_vd());
    let hv: Vec<u16> = (0..16384).map(|i| 0x3800 | (i as u16 & 0x3FF)).collect();
    let b_h = mk_buf(&dev, &hv);
    let xv: Vec<f32> = (0..8 * d)
        .map(|i| ((i * 37 % 101) as f32) / 101.0 - 0.5)
        .collect();
    let b_x = mk_buf(&dev, &xv);
    let b_y = dev.new_buffer(
        (8 * gproj * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let b_ctl = mk_buf(&dev, &[0u32; 8]);
    let k6b = |n: usize| n * d * 3 / 4;
    let need = k6b(gch) + k6b(gvd);
    let desc: [[u32; 4]; 2] = [
        [(gch / 128) as u32, 1, gproj as u32, 0],
        [(gvd / 128) as u32, 1, gproj as u32, gch as u32],
    ];
    let c = [0u32, 2, 0, (gch + gvd) as u32];
    for pass in 0..2 {
        for (name, m, thr, ps) in &pipes {
            let us = time_disp(&q, 64, &|e, r| {
                let o = pool_off(r, need, pool_bytes);
                e.set_compute_pipeline_state(ps);
                e.set_buffer(0, Some(&b_pool), o);
                e.set_buffer(1, Some(&b_h), 0);
                e.set_buffer(2, Some(&b_h), 0);
                e.set_buffer(3, Some(&b_pool), o + k6b(gch) as u64);
                e.set_buffer(4, Some(&b_h), 0);
                e.set_buffer(5, Some(&b_h), 0);
                e.set_buffer(6, Some(&b_x), 0);
                e.set_buffer(7, Some(&b_y), 0);
                e.set_buffer(8, Some(&b_ctl), 0);
                e.set_buffer(9, Some(&b_x), 0);
                e.set_buffer(10, Some(&b_x), 0);
                e.set_bytes(11, 32, desc.as_ptr() as *const _);
                e.set_bytes(12, 16, c.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(((gch + gvd) / 128) as u64, 1, 1),
                    MTLSize::new(*thr, 1, 1),
                );
            });
            if pass == 1 {
                let gbs = need as f64 / us / 1e3;
                eprintln!("W6L2 var M={m} {name}: {us:.2} us ({gbs:.0} GB/s)");
            }
        }
    }
}
