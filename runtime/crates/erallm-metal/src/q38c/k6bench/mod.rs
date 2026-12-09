//! `q38c k6bench`: synthetic STQ-K6 dense projection + ragged MoE `egu` microbench on real 125B / 35B shapes.
//!
//! Per real dense shape of the selected arch: random trellis words in a 1 GiB pool (each dispatch reads a different
//! region so SLC cannot serve repeats), random FP32 `x`, FP16 `suh` / `svh`.
//! Compares baseline (`k_stq_h128_pre` + `k_stq_k6_mma_m*`) against fused-H128_pre single-pass GEMV (`S = 1`) and
//! Multi-TG Split-K (`k_stq_k6_sk_m*` + `k_stq_k6_red_h128`), verifying `< 1e-4` rel L2 vs MMA and bitwise M=2/3 == M=1.
//! Also benchmarks ragged MoE `egu` (realistic 80% N=64 / 20% N=80 mix) at M=1 (all C=1) and M=3 (mixed C=1/2):
//! legacy 1-pass `k_stq_egu_rag` vs split gate/up `k_stq_egu_gu` (NKS=1,2,4) + `k_stq_egu_act`.
//! env: Q38_K6B_ARCH (125b | 35b), Q38_K6B_REPS (default 96), Q38_K6B_VARIANTS=0 (production only).
use crate::model_cfg::ModelCfg;
use crate::stq::StqExpertMeta;
use crate::stq_kern::{
    egu_gu_msl, k6_gemv_msl, k6_gemv_name, k6_gemv_threads, k6_sk_msl, k6_sk_name, k6_sk_threads,
    k6_split_k, stq_msl_for, K6_GEMV_CFGS, K6_SK_CFGS, STQ_EDN_THREADS, STQ_EGU_ACT_THREADS,
    STQ_EGU_GU_NKS, STQ_EGU_GU_SK, STQ_EGU_GU_THREADS, STQ_EGU_THREADS,
};
use metal::*;

fn gpu_us(cb: &CommandBufferRef) -> f64 {
    use metal::objc::{msg_send, sel, sel_impl};
    let (a, b): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
    (b - a) * 1e6
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let n: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let d: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    n / d.max(1e-30)
}

pub fn bench() {
    let arch = std::env::var("Q38_K6B_ARCH").unwrap_or_else(|_| "125b".into());
    let cfg = ModelCfg::from_arch_flag(&arch).unwrap();
    let reps: usize = std::env::var("Q38_K6B_REPS")
        .map(|v| v.parse().unwrap())
        .unwrap_or(96);
    let variants_on = std::env::var("Q38_K6B_VARIANTS")
        .map(|v| v != "0")
        .unwrap_or(true);

    let mut src = stq_msl_for(&cfg);
    // Optional extra S=1 GEMV variants (nsg in {8, 16, 32}, tps in {2, 4}; never tps=8 due to AGX validation crash)
    let mut gemv_vars: Vec<(String, usize, usize, usize)> = K6_GEMV_CFGS
        .iter()
        .map(|&(m, n, t)| (k6_gemv_name(m), m, n, t))
        .collect();
    if variants_on {
        for m in 1..=3usize {
            for nsg in [8usize, 16, 32] {
                for tps in [2usize, 4] {
                    if K6_GEMV_CFGS.contains(&(m, nsg, tps)) || nsg % (8 / tps) != 0 {
                        continue;
                    }
                    let vn = format!("k_k6g_m{m}_s{nsg}_t{tps}");
                    src += &k6_gemv_msl(&vn, m, nsg, tps);
                    gemv_vars.push((vn, m, nsg, tps));
                }
            }
        }
        // Extra Split-K Stage-1 variant: nsg=4, tps=2 (nks_tg=1, 128 thr/TG) for comparison vs prod s8_t2
        for m in 1..=3usize {
            src += &k6_sk_msl(&format!("k_k6sk_m{m}_s4_t2"), m, 4, 2);
        }
        // Extra split egu_gu NKS variants (1, 2, 4)
        for nks in [1usize, 2, 4] {
            if nks != STQ_EGU_GU_NKS {
                src += &egu_gu_msl(&format!("k_egu_gu_nks{nks}"), &cfg, nks);
            }
        }
    }

    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("k6bench MSL: {e}"));
    let pso_try =
        |n: &str| dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap());
    let pso = |n: &str| pso_try(n).unwrap();

    // Production PSO thread & TG memory verification
    {
        let mut lims: Vec<(String, u64)> = vec![
            ("k_stq_egu_rag".into(), STQ_EGU_THREADS),
            ("k_stq_egu_gu".into(), STQ_EGU_GU_THREADS),
            ("k_stq_egu_gu_m1".into(), STQ_EGU_GU_THREADS),
            ("k_stq_egu_act".into(), STQ_EGU_ACT_THREADS),
            ("k_stq_edn_rag".into(), STQ_EDN_THREADS),
            ("k_stq_edn_rag_m1".into(), STQ_EDN_THREADS),
            ("k_stq_k6_red_h128".into(), 32),
        ];
        for &(m, _, _) in &K6_GEMV_CFGS {
            lims.push((k6_gemv_name(m), k6_gemv_threads(m)));
        }
        for &(m, _, _) in &K6_SK_CFGS {
            lims.push((k6_sk_name(m), k6_sk_threads(m)));
        }
        for (n, need) in lims {
            let p = pso(&n);
            let (maxt, w) = (
                p.max_total_threads_per_threadgroup(),
                p.thread_execution_width(),
            );
            println!(
                "k6bench PSO {n}: maxTotalThreadsPerThreadgroup {maxt} (dispatch {need}), execution width {w}, static TG mem {} B",
                p.static_threadgroup_memory_length()
            );
            assert!(
                maxt >= need,
                "{n}: dispatch needs {need} threads/TG, PSO max {maxt}"
            );
        }
    }

    let sh = MTLResourceOptions::StorageModeShared;
    let n_attn = cfg.nl / cfg.full_attn_interval;
    let n_gdn = cfg.nl - n_attn;
    let shapes: Vec<(usize, usize, usize, &str)> = vec![
        (cfg.d, cfg.gdn_ch(), n_gdn, "gdn.qkv"),
        (cfg.d, cfg.gdn_vd(), n_gdn, "gdn.z"),
        (cfg.gdn_vd(), cfg.d, n_gdn, "gdn.out"),
        (cfg.d, cfg.qsa_qrows(), n_attn, "attn.q"),
        (cfg.d, cfg.qsa_kvrows(), 2 * n_attn, "attn.k|v"),
        (cfg.d, cfg.idx_qk_out(), n_attn, "attn.ix"),
        (cfg.qsa_out_dim(), cfg.d, n_attn, "attn.o"),
        (cfg.d, cfg.sh_inter, 2 * cfg.nl, "sh.gate|up"),
        (cfg.sh_inter, cfg.d, cfg.nl, "sh.down"),
    ];
    let kmax = shapes.iter().map(|s| s.0).max().unwrap();
    let nmax = shapes.iter().map(|s| s.1).max().unwrap();

    // 1 GiB random pool (xorshift per 1 MiB chunk)
    let pool_bytes: usize = 1 << 30;
    let pool = dev.new_buffer(pool_bytes as u64, sh);
    {
        use rayon::prelude::*;
        let p =
            unsafe { std::slice::from_raw_parts_mut(pool.contents() as *mut u64, pool_bytes / 8) };
        p.par_chunks_mut(1 << 17).enumerate().for_each(|(i, c)| {
            let mut z = 0x9E37_79B9_7F4A_7C15u64 ^ ((i as u64 + 1) * 0xD1B5_4A32_D192_ED03);
            for v in c.iter_mut() {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                *v = z;
            }
        });
    }
    let mut z = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let xf: Vec<f32> = (0..3 * kmax)
        .map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 0.5)
        .collect();
    let suh: Vec<u16> = (0..kmax)
        .map(|_| crate::stq::f32_to_f16(0.75 + (rnd() % 1000) as f32 / 2000.0))
        .collect();
    let svh: Vec<u16> = (0..nmax)
        .map(|_| crate::stq::f32_to_f16(0.75 + (rnd() % 1000) as f32 / 2000.0))
        .collect();
    let xb = dev.new_buffer_with_data(xf.as_ptr() as *const _, (4 * xf.len()) as u64, sh);
    let sub = dev.new_buffer_with_data(suh.as_ptr() as *const _, (2 * suh.len()) as u64, sh);
    let svb = dev.new_buffer_with_data(svh.as_ptr() as *const _, (2 * svh.len()) as u64, sh);
    let xpb = dev.new_buffer((2 * 3 * kmax) as u64, sh);
    let yr = dev.new_buffer((4 * 3 * nmax) as u64, sh);
    let yg = dev.new_buffer((4 * 3 * nmax) as u64, sh);
    let partb = dev.new_buffer((4 * 256 * 1024) as u64, sh);
    let rd = |b: &Buffer, n: usize| -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
    };

    let p_pre = pso("k_stq_h128_pre");
    let p_red = pso("k_stq_k6_red_h128");

    let enc_base = |e: &ComputeCommandEncoderRef,
                    pmma: &ComputePipelineState,
                    woff: u64,
                    y: &Buffer,
                    k: usize,
                    n: usize,
                    m: usize| {
        e.set_compute_pipeline_state(&p_pre);
        e.set_buffer(0, Some(&xb), 0);
        e.set_buffer(1, Some(&sub), 0);
        e.set_buffer(2, Some(&xpb), 0);
        let cfg_p = [k as u32, m as u32, k as u32, 0u32];
        e.set_bytes(3, 16, cfg_p.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((k / 128) as u64, m as u64, 1),
            MTLSize::new(32, 1, 1),
        );

        e.set_compute_pipeline_state(pmma);
        e.set_buffer(0, Some(&pool), woff);
        e.set_buffer(1, Some(&xpb), 0);
        e.set_buffer(2, Some(&svb), 0);
        e.set_buffer(3, Some(y), 0);
        let dims = [(k / 16) as u32, (n / 16) as u32, m as u32, n as u32];
        let o = [0u32, 1u32, 0u32, 0u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.set_bytes(5, 16, o.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
    };

    let enc_gemv = |e: &ComputeCommandEncoderRef,
                    p: &ComputePipelineState,
                    woff: u64,
                    xoff: u64,
                    y: &Buffer,
                    k: usize,
                    n: usize,
                    m: usize,
                    thr: u64| {
        e.set_compute_pipeline_state(p);
        e.set_buffer(0, Some(&pool), woff);
        e.set_buffer(1, Some(&xb), xoff);
        e.set_buffer(2, Some(&sub), 0);
        e.set_buffer(3, Some(&svb), 0);
        e.set_buffer(4, Some(y), 0);
        let dims = [(k / 16) as u32, (n / 16) as u32, m as u32, n as u32];
        let o = [0u32, 1u32, k as u32, 0u32];
        e.set_bytes(5, 16, dims.as_ptr() as *const _);
        e.set_bytes(6, 16, o.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, 1, 1),
            MTLSize::new(thr, 1, 1),
        );
    };

    let enc_sk = |e: &ComputeCommandEncoderRef,
                  p: &ComputePipelineState,
                  woff: u64,
                  xoff: u64,
                  y: &Buffer,
                  k: usize,
                  n: usize,
                  m: usize,
                  sk: usize,
                  thr: u64| {
        e.set_compute_pipeline_state(p);
        e.set_buffer(0, Some(&pool), woff);
        e.set_buffer(1, Some(&xb), xoff);
        e.set_buffer(2, Some(&sub), 0);
        e.set_buffer(3, Some(&partb), 0);
        let dims = [(k / 16) as u32, (n / 16) as u32, m as u32, sk as u32];
        let o = [0u32, 0u32, k as u32, 0u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.set_bytes(5, 16, o.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, sk as u64, 1),
            MTLSize::new(thr, 1, 1),
        );

        e.set_compute_pipeline_state(&p_red);
        e.set_buffer(0, Some(&partb), 0);
        e.set_buffer(1, Some(&svb), 0);
        e.set_buffer(2, Some(y), 0);
        let rdims = [n as u32, m as u32, sk as u32, n as u32];
        let ro = [0u32, 1u32, 0u32, 0u32];
        e.set_bytes(3, 16, rdims.as_ptr() as *const _);
        e.set_bytes(4, 16, ro.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((n / 128) as u64, m as u64, 1),
            MTLSize::new(32, 1, 1),
        );
    };

    println!("k6bench arch={arch} reps={reps} pool=1 GiB variants_on={variants_on}");
    println!(
        "{:<11} {:>6} {:>6} {:>5} {:>7} {:<26} {:>9} {:>8} {:>10}",
        "shape", "K", "N", "c/tok", "MB", "kernel (incl H128_pre)", "us/call", "GB/s", "rel_vs_mma"
    );
    let mut tok_base = [0f64; 3];
    let mut tok_prod = [0f64; 3];
    let mut tok_best = [0f64; 3];

    for &(k, n, cpt, lbl) in &shapes {
        let (it, ot) = (k / 16, n / 16);
        let bytes = it * ot * 192;
        let stride = bytes.div_ceil(1 << 14) << 14;
        let nreg = (pool_bytes / stride).max(1);
        let mb = bytes as f64 / 1e6;
        let prod_sk = k6_split_k(k, n);

        for m in 1..=3usize {
            let base_name = if m == 1 {
                "k_stq_k6_mma_m1"
            } else {
                "k_stq_k6_mma_m3"
            };
            let pb = pso(base_name);
            // Reference MMA output (including k_stq_h128_pre)
            {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                enc_base(e, &pb, 0, &yr, k, n, m);
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let yref = rd(&yr, m * n);
            let tb = {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                for r in 0..reps {
                    enc_base(e, &pb, ((r % nreg) * stride) as u64, &yg, k, n, m);
                }
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                gpu_us(cb) / reps as f64
            };
            tok_base[m - 1] += tb * cpt as f64;
            println!(
                "{:<11} {:>6} {:>6} {:>5} {:>7.2} {:<26} {:>9.2} {:>8.1} {:>10}",
                lbl,
                k,
                n,
                cpt,
                mb,
                format!("pre+{base_name}"),
                tb,
                bytes as f64 / tb / 1e3,
                "-"
            );

            let mut best = f64::MAX;
            // 1. Single-pass fused H128_pre GEMV variants (S = 1)
            for (vn, vm, nsg, tps) in gemv_vars.iter().filter(|v| v.1 == m) {
                let is_prod = K6_GEMV_CFGS.contains(&(*vm, *nsg, *tps));
                let p = match pso_try(vn) {
                    Ok(p) => p,
                    Err(e) if !is_prod => {
                        println!("{lbl:<11} skip {vn}: {}", e.lines().next().unwrap_or(""));
                        continue;
                    }
                    Err(e) => panic!("{vn}: {e}"),
                };
                let thr = (nsg * 32) as u64;
                if p.max_total_threads_per_threadgroup() < thr {
                    assert!(!is_prod, "{vn}: maxThreads < {thr}");
                    continue;
                }
                {
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    enc_gemv(e, &p, 0, 0, &yg, k, n, m, thr);
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                }
                let yv = rd(&yg, m * n);
                let re = rel_l2(&yv, &yref);
                assert!(
                    yv.iter().all(|v| v.is_finite()) && re < 1e-4,
                    "{vn} {lbl}: rel {re:.3e}"
                );
                if is_prod && m >= 2 {
                    let p1 = pso(&k6_gemv_name(1));
                    let thr1 = k6_gemv_threads(1);
                    for t in 0..m {
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        enc_gemv(e, &p1, 0, (4 * t * k) as u64, &yr, k, n, 1, thr1);
                        e.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                        let y1 = rd(&yr, n);
                        assert!(
                            y1[..] == yv[t * n..(t + 1) * n],
                            "{vn} {lbl}: row {t} differs bitwise from m1"
                        );
                    }
                }
                let tv = {
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    for r in 0..reps {
                        enc_gemv(e, &p, ((r % nreg) * stride) as u64, 0, &yg, k, n, m, thr);
                    }
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    gpu_us(cb) / reps as f64
                };
                best = best.min(tv);
                if is_prod && prod_sk == 1 {
                    tok_prod[m - 1] += tv * cpt as f64;
                }
                let tag = if is_prod && prod_sk == 1 {
                    format!("{vn} [PROD]")
                } else {
                    vn.clone()
                };
                println!(
                    "{:<11} {:>6} {:>6} {:>5} {:>7.2} {:<26} {:>9.2} {:>8.1} {:>10.2e}",
                    lbl,
                    k,
                    n,
                    cpt,
                    mb,
                    tag,
                    tv,
                    bytes as f64 / tv / 1e3,
                    re
                );
            }

            // 2. Multi-TG Split-K (k_stq_k6_sk_m* + k_stq_k6_red_h128)
            let nb = k / 128;
            let mut sk_list: Vec<usize> = if variants_on {
                let mut v = vec![prod_sk];
                for &cand in &[2usize, 4, 5, 6, 8, 10, 16, 20] {
                    if cand <= nb
                        && cand * m * n <= 256 * 1024
                        && !v.contains(&cand)
                        && (n / 128 <= 48)
                    {
                        v.push(cand);
                    }
                }
                v.retain(|&s| s > 1);
                v
            } else if prod_sk > 1 {
                vec![prod_sk]
            } else {
                vec![]
            };
            sk_list.sort_unstable();
            let p_sk_prod = pso(&k6_sk_name(m));
            let thr_sk_prod = k6_sk_threads(m);
            let mut sk_cfgs: Vec<(&str, ComputePipelineState, u64, bool)> =
                vec![("s8_t2", p_sk_prod, thr_sk_prod, true)];
            if variants_on {
                if let Ok(p4) = pso_try(&format!("k_k6sk_m{m}_s4_t2")) {
                    if p4.max_total_threads_per_threadgroup() >= 128 {
                        sk_cfgs.push(("s4_t2", p4, 128, false));
                    }
                }
            }
            for &sk in &sk_list {
                for &(cfg_lbl, ref psk, thr, is_prod_cfg) in &sk_cfgs {
                    let is_prod = is_prod_cfg && sk == prod_sk;
                    {
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        enc_sk(e, psk, 0, 0, &yg, k, n, m, sk, thr);
                        e.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                    }
                    let yv = rd(&yg, m * n);
                    let re = rel_l2(&yv, &yref);
                    assert!(
                        yv.iter().all(|v| v.is_finite()) && re < 1e-4,
                        "sk_{cfg_lbl} S={sk} {lbl}: rel {re:.3e}"
                    );
                    if is_prod && m >= 2 {
                        let p1 = pso(&k6_sk_name(1));
                        let thr1 = k6_sk_threads(1);
                        for t in 0..m {
                            let cb = q.new_command_buffer();
                            let e = cb.new_compute_command_encoder();
                            enc_sk(e, &p1, 0, (4 * t * k) as u64, &yr, k, n, 1, sk, thr1);
                            e.end_encoding();
                            cb.commit();
                            cb.wait_until_completed();
                            let y1 = rd(&yr, n);
                            assert!(
                                y1[..] == yv[t * n..(t + 1) * n],
                                "sk S={sk} m={m} {lbl}: row {t} differs bitwise from m1"
                            );
                        }
                    }
                    let tv = {
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        for r in 0..reps {
                            enc_sk(
                                e,
                                psk,
                                ((r % nreg) * stride) as u64,
                                0,
                                &yg,
                                k,
                                n,
                                m,
                                sk,
                                thr,
                            );
                        }
                        e.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                        gpu_us(cb) / reps as f64
                    };
                    best = best.min(tv);
                    if is_prod {
                        tok_prod[m - 1] += tv * cpt as f64;
                    }
                    let tag = if is_prod {
                        format!("sk_m{m}_{cfg_lbl}_S{sk} [PROD]")
                    } else {
                        format!("sk_m{m}_{cfg_lbl}_S{sk}")
                    };
                    println!(
                        "{:<11} {:>6} {:>6} {:>5} {:>7.2} {:<26} {:>9.2} {:>8.1} {:>10.2e}",
                        lbl,
                        k,
                        n,
                        cpt,
                        mb,
                        tag,
                        tv,
                        bytes as f64 / tv / 1e3,
                        re
                    );
                }
            }
            tok_best[m - 1] += best * cpt as f64;
        }
    }
    for m in 1..=3 {
        println!(
            "k6bench M={m}: K6+H128_pre per token (sum calls x us/call, isolated-shape est): mma {:.2} ms | prod {:.2} ms | best variant/shape {:.2} ms",
            tok_base[m - 1] / 1e3,
            tok_prod[m - 1] / 1e3,
            tok_best[m - 1] / 1e3
        );
    }

    moe::bench_ragged_moe(
        &arch,
        &cfg,
        reps,
        variants_on,
        &dev,
        &q,
        &lib,
        &pool,
        pool_bytes,
        &xb,
        &mut rnd,
    );
}

/// `q38c psoprobe`: compile an MSL file and create a compute PSO per listed function, reporting (not panicking on)
/// failures; run with MTL_SHADER_VALIDATION=1 to probe the validation-instrumented backend compile.
/// env: Q38_PROBE_MSL=<file.metal>, Q38_PROBE_FNS=<fn1,fn2,...> (default: every `kernel void` in the file).
pub fn psoprobe() {
    let path = std::env::var("Q38_PROBE_MSL").expect("Q38_PROBE_MSL=<file.metal>");
    let mut src = std::fs::read_to_string(&path).unwrap();
    let mut fns: Vec<String> = match std::env::var("Q38_PROBE_FNS") {
        Ok(v) => v
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        Err(_) => src
            .match_indices("kernel void ")
            .map(|(i, _)| src[i + 12..].split('(').next().unwrap().trim().to_string())
            .collect(),
    };
    if let Ok(v) = std::env::var("Q38_PROBE_GEMV") {
        for c in v.split(',').filter(|c| !c.is_empty()) {
            let x: Vec<usize> = c.split(':').map(|t| t.parse().unwrap()).collect();
            let n = format!("k_pg_m{}_s{}_t{}", x[0], x[1], x[2]);
            src += &k6_gemv_msl(&n, x[0], x[1], x[2]);
            fns.push(n);
        }
    }
    let dev = Device::system_default().unwrap();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = match dev.new_library_with_source(&src, &opts) {
        Ok(l) => l,
        Err(e) => {
            println!("psoprobe LIBRARY FAIL {path}: {e}");
            std::process::exit(2)
        }
    };
    let mut bad = 0;
    for f in &fns {
        let t = std::time::Instant::now();
        match lib
            .get_function(f, None)
            .and_then(|func| dev.new_compute_pipeline_state_with_function(&func))
        {
            Ok(p) => println!(
                "psoprobe OK   {f} ({:.1} s, maxThreads {}, TG {} B)",
                t.elapsed().as_secs_f64(),
                p.max_total_threads_per_threadgroup(),
                p.static_threadgroup_memory_length()
            ),
            Err(e) => {
                bad += 1;
                println!(
                    "psoprobe FAIL {f} ({:.1} s): {}",
                    t.elapsed().as_secs_f64(),
                    e.lines().next().unwrap_or("")
                )
            }
        }
    }
    println!("psoprobe: {bad}/{} failed", fns.len());
    if bad > 0 {
        std::process::exit(1);
    }
}

mod moe;
