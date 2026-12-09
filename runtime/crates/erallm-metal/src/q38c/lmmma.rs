//! R60 #1 Gate-1 microbench (`q38c lmmmabench`): FRT1 lm_head scan as simdgroup 8x8 MMA with sign injection
//! a = `as_type<half2>(((w << (15 - kb)) & 0x80008000) | base)`, base = 0x3C003C00 (+-1) or the row scale bits (+-S).
//! Pm uint4 [20 groups][V / 32 row blocks][32 lanes]: component i = tile i (8 rows) of the block, bit kb / kb + 16 =
//! NEGATIVE sign of the A fragment elements (fm, 8 kb + fn) / (fm, 8 kb + fn + 1) of that tile in the group.
//! XF half2 [20 * 16][32]: the B fragment (k = 8 kb + fm, tokens fn, fn + 1) of x_had, tokens >= M zero.
//! Variants: qh (Q half8x8 per group, then C += S * Q), qf (Q float8x8), sa (A = +-S, one float C for all groups).
use crate::lmf1::{D, NTG_SCAN, V};
use crate::lmh38;
use metal::*;
use std::fmt::Write;

const G: usize = D / 128;

fn msl() -> String {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\nconstant constexpr uint V = 248320u;\n",
    );
    s += r#"
kernel void k_xf(device const float* x [[buffer(0)]], device half2* xf [[buffer(1)]], constant uint& M [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint lane = gid & 31u, gk = gid >> 5;
  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
  const uint k = gk * 8u + fm;
  xf[gid] = half2(fn < M ? half(x[fn * 2560u + k]) : 0.0h, fn + 1u < M ? half(x[(fn + 1u) * 2560u + k]) : 0.0h);
}
"#;
    for v in ["qh", "qf", "sa"] {
        let qt = if v == "qh" { "half" } else { "float" };
        writeln!(s, "kernel void k_lmh_mma_{v}(device const uint4* P [[buffer(0)]], device const half* S [[buffer(1)]], device const half2* XF [[buffer(2)]],").unwrap();
        s += "    device float* scores [[buffer(3)]], device float2* mm [[buffer(4)]], constant uint& M [[buffer(5)]],\n";
        s += "    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n";
        s += "  threadgroup float C[2048]; threadgroup float R[16];\n  const uint qb = tg * 8u + sg;\n  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u);\n";
        for i in 0..4 {
            writeln!(
                s,
                "  simdgroup_float8x8 c{i} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            )
            .unwrap();
        }
        s += "  for (uint g = 0; g < 20u; g++) {\n    const uint4 w = P[(g * (V / 32u) + qb) * 32u + lane];\n    device const half* sp = S + g * V + qb * 32u + fm;\n";
        s += "    const half s0 = sp[0], s1 = sp[8], s2 = sp[16], s3 = sp[24];\n";
        if v == "sa" {
            for i in 0..4 {
                writeln!(
                    s,
                    "    const uint b{i} = uint(as_type<ushort>(s{i})) * 0x10001u;"
                )
                .unwrap();
            }
        } else {
            for i in 0..4 {
                writeln!(
                    s,
                    "    simdgroup_{qt}8x8 q{i} = make_filled_simdgroup_matrix<{qt}, 8, 8>(0);"
                )
                .unwrap();
            }
        }
        s += "    device const half2* xp = XF + g * 512u + lane;\n";
        s += "    #pragma unroll\n    for (uint kb = 0; kb < 16u; kb++) {\n      simdgroup_half8x8 b; const half2 xv = xp[kb * 32u]; b.thread_elements()[0] = xv.x; b.thread_elements()[1] = xv.y;\n";
        for (i, c) in ["x", "y", "z", "w"].iter().enumerate() {
            let base = if v == "sa" {
                format!("b{i}")
            } else {
                "0x3C003C00u".into()
            };
            let acc = if v == "sa" {
                format!("c{i}")
            } else {
                format!("q{i}")
            };
            writeln!(s, "      {{ simdgroup_half8x8 a; const half2 av = as_type<half2>(((w.{c} << (15u - kb)) & 0x80008000u) | {base}); a.thread_elements()[0] = av.x; a.thread_elements()[1] = av.y;").unwrap();
            writeln!(
                s,
                "        simdgroup_multiply_accumulate({acc}, a, b, {acc}); }}"
            )
            .unwrap();
        }
        s += "    }\n";
        if v != "sa" {
            for i in 0..4 {
                writeln!(s, "    c{i}.thread_elements()[0] += float(s{i}) * float(q{i}.thread_elements()[0]); c{i}.thread_elements()[1] += float(s{i}) * float(q{i}.thread_elements()[1]);").unwrap();
            }
        }
        s += "  }\n";
        for i in 0..4 {
            writeln!(
                s,
                "  simdgroup_store(c{i}, C + (sg * 32u + {}u) * 8u, 8);",
                i * 8
            )
            .unwrap();
        }
        s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  const uint row = tg * 256u + tid;\n";
        writeln!(s, "  for (uint t = 0; t < M; t++) {{ const float acc = C[tid * 8u + t]; scores[t * V + row] = acc;").unwrap();
        s += "    float mn = simd_min(acc), mx = simd_max(acc); if (lane == 0) { R[sg] = mn; R[8u + sg] = mx; }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        s += "    if (sg == 0) { float tmn = (lane < 8u) ? R[lane] : INFINITY; float tmx = (lane < 8u) ? R[8u + lane] : -INFINITY; tmn = simd_min(tmn); tmx = simd_max(tmx);\n";
        writeln!(s, "      if (lane == 0) mm[t * {NTG_SCAN}u + tg] = float2(tmn, tmx); }}\n    threadgroup_barrier(mem_flags::mem_threadgroup); }}\n}}").unwrap();
    }
    s
}

/// P4 [20][V] x 4 u32 (bit j = positive) -> Pm (see the module doc)
fn repack(p4: &[u32]) -> Vec<u32> {
    let nb = V / 32;
    let mut o = vec![0u32; G * nb * 32 * 4];
    for g in 0..G {
        for qb in 0..nb {
            for lane in 0..32 {
                let qid = lane / 4;
                let fm = (qid & 4) + ((lane / 2) % 4);
                let fnn = (qid & 2) * 2 + (lane % 2) * 2;
                for i in 0..4 {
                    let r = qb * 32 + i * 8 + fm;
                    let w = &p4[(g * V + r) * 4..(g * V + r) * 4 + 4];
                    let bit = |j: usize| (w[j >> 5] >> (j & 31)) & 1;
                    let mut u = 0u32;
                    for kb in 0..16 {
                        let j = kb * 8 + fnn;
                        u |= (1 - bit(j)) << kb;
                        u |= (1 - bit(j + 1)) << (kb + 16);
                    }
                    o[((g * nb + qb) * 32 + lane) * 4 + i] = u;
                }
            }
        }
    }
    o
}

pub fn bench() {
    let b =
        std::fs::read(format!("{}/lmh_frt1.bin", crate::run::data_dir())).expect("lmh_frt1.bin");
    let (np, ns) = (G * V * 16, G * V * 2);
    assert!(b.len() >= 24 + np + ns && b[..4] == *b"F1v2");
    let p4: Vec<u32> = b[24..24 + np]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let sv: Vec<u16> = b[24 + np..24 + np + ns]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let m: usize = std::env::var("Q38_LMM_M")
        .map(|v| v.parse().unwrap())
        .unwrap_or(6);
    let t0 = std::time::Instant::now();
    let pm = repack(&p4);
    eprintln!("repack {:.1}s", t0.elapsed().as_secs_f64());
    // x_had: heavy-tailed random (a few large channels), as the Had128 output of a normed hidden state
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let x: Vec<f32> = (0..6 * D)
        .map(|_| {
            let (u1, u2) = (rnd().max(1e-12), rnd());
            ((-2.0 * u1.ln()).sqrt() * (6.2831853 * u2).cos()) as f32
                * if rnd() < 0.02 { 6.0 } else { 1.0 }
        })
        .collect();
    // CPU reference (f64)
    let h2f = |h: u16| crate::frt::h2f(h) as f64;
    let mut refs = vec![0f32; m * V];
    {
        let rp = refs.as_mut_ptr() as usize;
        lmh38::par_chunks(V, 2048, |r0, r1| {
            for r in r0..r1 {
                for t in 0..m {
                    let mut acc = 0f64;
                    for g in 0..G {
                        let w = &p4[(g * V + r) * 4..(g * V + r) * 4 + 4];
                        let mut d = 0f64;
                        for j in 0..128 {
                            let xv = x[t * D + g * 128 + j] as f64;
                            d += if (w[j >> 5] >> (j & 31)) & 1 == 1 {
                                xv
                            } else {
                                -xv
                            };
                        }
                        acc += h2f(sv[g * V + r]) * d;
                    }
                    unsafe {
                        *(rp as *mut f32).add(t * V + r) = acc as f32;
                    }
                }
            }
        });
    }
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&msl(), &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let old = dev
        .new_library_with_source(&crate::lmf1::lmh_frt1_msl(), &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |l: &Library, n: &str| {
        dev.new_compute_pipeline_state_with_function(&l.get_function(n, None).unwrap())
            .unwrap()
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let mk = |p: *const u8, n: usize| dev.new_buffer_with_data(p as *const _, n as u64, sh);
    let (p4b, pmb, sb) = (
        mk(p4.as_ptr() as *const u8, np),
        mk(pm.as_ptr() as *const u8, np),
        mk(sv.as_ptr() as *const u8, ns),
    );
    let xb = mk(x.as_ptr() as *const u8, 4 * 6 * D);
    let xf = dev.new_buffer((G * 16 * 32 * 4) as u64, sh);
    let sc = dev.new_buffer((4 * 6 * V) as u64, sh);
    let mmb = dev.new_buffer((8 * 6 * NTG_SCAN) as u64, sh);
    let mu = m as u32;
    let kx = pso(&lib, "k_xf");
    // one kernel variant, `it` dispatches in one command buffer -> us per dispatch (the new ones include k_xf)
    let run = |name: &str, it: usize| -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let is_old = name.starts_with("k_frt1");
        let p = if is_old {
            pso(&old, name)
        } else {
            pso(&lib, name)
        };
        for _ in 0..it {
            if is_old {
                e.set_compute_pipeline_state(&p);
                for (i, bb) in [&p4b, &sb, &xb, &sc, &mmb].iter().enumerate() {
                    e.set_buffer(i as u64, Some(bb), 0);
                }
            } else {
                e.set_compute_pipeline_state(&kx);
                e.set_buffer(0, Some(&xb), 0);
                e.set_buffer(1, Some(&xf), 0);
                e.set_bytes(2, 4, &mu as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((G * 16 * 32 / 256) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.set_compute_pipeline_state(&p);
                for (i, bb) in [&pmb, &sb, &xf, &sc, &mmb].iter().enumerate() {
                    e.set_buffer(i as u64, Some(bb), 0);
                }
                e.set_bytes(5, 4, &mu as *const u32 as *const _);
            }
            e.dispatch_thread_groups(MTLSize::new(NTG_SCAN as u64, 1, 1), MTLSize::new(256, 1, 1));
        }
        e.end_encoding();
        cb.commit();
        crate::eng::cb_wait(cb);
        use metal::objc::{msg_send, sel, sel_impl};
        let (t0, t1): (f64, f64) =
            unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
        (t1 - t0) / it as f64 * 1e6
    };
    let topk = |v: &[f32], k: usize| {
        let mut i: Vec<u32> = (0..V as u32).collect();
        i.select_nth_unstable_by(k, |&a, &b| {
            v[b as usize].partial_cmp(&v[a as usize]).unwrap()
        });
        i.truncate(k);
        i.sort();
        i
    };
    let olds = format!("k_frt1_scan_m{m}");
    for name in [
        olds.as_str(),
        "k_lmh_mma_qh",
        "k_lmh_mma_qf",
        "k_lmh_mma_sa",
    ] {
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(name, 1)));
        if ok.is_err() {
            println!("{name}: failed");
            continue;
        }
        let out =
            unsafe { std::slice::from_raw_parts(sc.contents() as *const f32, m * V).to_vec() };
        let (mut rec, mut emax, mut smax) = (0usize, 0f64, 0f64);
        let mut am = 0;
        for t in 0..m {
            let (a, r) = (&out[t * V..(t + 1) * V], &refs[t * V..(t + 1) * V]);
            for i in 0..V {
                emax = emax.max((a[i] - r[i]).abs() as f64);
                smax = smax.max(r[i].abs() as f64);
            }
            let (ta, tr) = (topk(a, 2048), topk(r, 2048));
            rec += tr.iter().filter(|x| ta.binary_search(x).is_ok()).count();
            let ra = (0..V)
                .max_by(|&i, &j| r[i].partial_cmp(&r[j]).unwrap())
                .unwrap() as u32;
            if ta.binary_search(&ra).is_ok() {
                am += 1;
            }
        }
        println!("{name}: top-2048 recall {}/{} ({:.4}), ref argmax in top-2048 {am}/{m}, max|err| {emax:.4} (max|score| {smax:.2})", rec, 2048 * m, rec as f64 / (2048 * m) as f64);
    }
    // timing: ABAB rounds, min per variant
    let names = [
        olds.as_str(),
        "k_lmh_mma_qh",
        "k_lmh_mma_qf",
        "k_lmh_mma_sa",
    ];
    let mut best = vec![f64::INFINITY; names.len()];
    for _ in 0..6 {
        for (k, n) in names.iter().enumerate() {
            if let Ok(t) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(n, 20))) {
                best[k] = best[k].min(t);
            }
        }
    }
    for (k, n) in names.iter().enumerate() {
        println!("time M={m} {n}: {:.1} us/dispatch (min of 6 x 20)", best[k]);
    }
}
