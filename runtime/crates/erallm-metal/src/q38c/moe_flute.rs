//! R60 #2 Gate-1 microbench (`q38c flutebench`): deduplicated FRT3 egu (1280 x 2560 per expert) for an M = 6 verify step,
//! weights decoded in registers with the 0x6001 mantissa injection (`as_type<half2>(0x60016001 | q0 << 1 | q1 << 17) - 516`
//! = {q0 - 3.5, q1 - 3.5}, exact), vs the in-model LUT kernel (egu_f3, one dispatch per token, 10 slots each).
//!   k_egu_mma: one 8x8 MMA tile column per expert: A = decoded weights (fragment-ordered 3-plane repack), B = the expert's
//!              c <= 8 rotated tokens (half), Q float per 128-group, C += 36 d Q. Cost independent of c.
//!   k_egu_h2:  c = 1 path, LUT plane layout, one row per thread, K split 5, half2 decode + float fma.
//! Weights random (512 experts, 629 MB: no SLC residency), routing synthetic (each slot of token t >= 1 reuses an earlier
//! token's expert with probability Q38_FL_P, default 0.5 -> U ~ 35 of 60 as measured in-model).
use crate::lmh38;
use metal::*;
use std::fmt::Write;

const D: usize = 2560;
const N: usize = 1280;
const NCT: usize = D / 32;
const NGT: usize = D / 128;
const NE: usize = 512;
const PE: usize = 3 * NCT * N; // u32 per expert

fn msl() -> String {
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    // Pm uint4 [e][g 20][tq 40][plane 3][lane 32], component i = tile i (8 rows) of the 32-row block tq
    s += r#"
kernel void k_egu_mma(device const uint4* Pm [[buffer(0)]], device const half* D3 [[buffer(1)]], device const half* xr [[buffer(2)]],
    device float* y [[buffer(3)]], device const uint* ul [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tg / 10u, tq = (tg % 10u) * 4u + sg;
  device const uint* L = ul + u * 10u; const uint e = L[0], c = L[1];
  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
  const bool v0 = fn < c, v1 = fn + 1u < c;
  device const half* x0 = xr + (v0 ? L[2u + fn] : 0u) * 2560u; device const half* x1 = xr + (v1 ? L[3u + fn] : 0u) * 2560u;
  const half z0 = v0 ? 1.0h : 0.0h, z1 = v1 ? 1.0h : 0.0h;
  device const uint4* pe = Pm + (ulong)e * (20u * 40u * 3u * 32u);
  device const half* de = D3 + (ulong)e * (20u * 1280u) + tq * 32u + fm;
  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c1 = c0, c2 = c0, c3 = c0;
  for (uint g = 0; g < 20u; g++) {
    device const uint4* pg = pe + ((g * 40u + tq) * 3u) * 32u + lane;
    const uint4 w0 = pg[0], w1 = pg[32], w2 = pg[64];
    device const half* dg = de + g * 1280u;
    const float s0 = 36.0f * float(dg[0]), s1 = 36.0f * float(dg[8]), s2 = 36.0f * float(dg[16]), s3 = 36.0f * float(dg[24]);
    simdgroup_float8x8 q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), q1 = q0, q2 = q0, q3 = q0;
    #pragma unroll
    for (uint kb = 0; kb < 16u; kb++) {
      const uint k = g * 128u + kb * 8u + fm;
      simdgroup_half8x8 b; b.thread_elements()[0] = x0[k] * z0; b.thread_elements()[1] = x1[k] * z1;
"#;
    for (i, cc) in ["x", "y", "z", "w"].iter().enumerate() {
        writeln!(s, "      {{ const uint h = 0x60016001u | (((w0.{cc} >> kb) & 0x10001u) << 1u) | (((w1.{cc} >> kb) & 0x10001u) << 2u) | (((w2.{cc} >> kb) & 0x10001u) << 3u);").unwrap();
        writeln!(s, "        const half2 av = as_type<half2>(h) - half2(516.0h); simdgroup_half8x8 a; a.thread_elements()[0] = av.x; a.thread_elements()[1] = av.y; simdgroup_multiply_accumulate(q{i}, a, b, q{i}); }}").unwrap();
    }
    s += "    }\n";
    for i in 0..4 {
        writeln!(s, "    c{i}.thread_elements()[0] += s{i} * q{i}.thread_elements()[0]; c{i}.thread_elements()[1] += s{i} * q{i}.thread_elements()[1];").unwrap();
    }
    s += "  }\n";
    for i in 0..4 {
        writeln!(s, "  {{ const uint row = tq * 32u + {}u + fm; if (v0) y[(u * 8u + fn) * 1280u + row] = c{i}.thread_elements()[0]; if (v1) y[(u * 8u + fn + 1u) * 1280u + row] = c{i}.thread_elements()[1]; }}", i * 8).unwrap();
    }
    s += "}\n";
    // k_egu_mma2: field layout, word j (0..2) holds kb = 5j + f (f < 5) as q0 at bits 3f..3f+2 and q1 at 16 + 3f.., kb = 15 as
    // bit j at bit 15 / 31 of word j -> 3 integer ops per half2 of codes (kb < 15)
    let head = s[s.find("kernel void k_egu_mma(").unwrap()..]
        .split("#pragma unroll")
        .next()
        .unwrap()
        .replace("k_egu_mma(", "k_egu_mma2(");
    s += &head;
    s += "    {\n";
    for kb in 0..16 {
        writeln!(s, "    {{ const uint k = g * 128u + {}u + fm; simdgroup_half8x8 b; b.thread_elements()[0] = x0[k] * z0; b.thread_elements()[1] = x1[k] * z1;", kb * 8).unwrap();
        for (i, cc) in ["x", "y", "z", "w"].iter().enumerate() {
            let e = if kb == 15 {
                format!("((w0.{cc} >> 14u) & 0x20002u) | ((w1.{cc} >> 13u) & 0x40004u) | ((w2.{cc} >> 12u) & 0x80008u)")
            } else {
                let (j, f) = (kb / 5, kb % 5);
                if f == 0 {
                    format!("((w{j}.{cc} << 1u) & 0xE000Eu)")
                } else {
                    format!("((w{j}.{cc} >> {}u) & 0xE000Eu)", 3 * f - 1)
                }
            };
            writeln!(s, "      {{ const half2 av = as_type<half2>(0x60016001u | {e}) - half2(516.0h); simdgroup_half8x8 a; a.thread_elements()[0] = av.x; a.thread_elements()[1] = av.y; simdgroup_multiply_accumulate(q{i}, a, b, q{i}); }}").unwrap();
        }
        s += "    }\n";
    }
    s += "    }\n";
    for i in 0..4 {
        writeln!(s, "    c{i}.thread_elements()[0] += s{i} * q{i}.thread_elements()[0]; c{i}.thread_elements()[1] += s{i} * q{i}.thread_elements()[1];").unwrap();
    }
    s += "  }\n";
    for i in 0..4 {
        writeln!(s, "  {{ const uint row = tq * 32u + {}u + fm; if (v0) y[(u * 8u + fn) * 1280u + row] = c{i}.thread_elements()[0]; if (v1) y[(u * 8u + fn + 1u) * 1280u + row] = c{i}.thread_elements()[1]; }}", i * 8).unwrap();
    }
    s += "}\n";
    s += r#"
kernel void k_egu_h2(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const half* xr [[buffer(2)]],
    device float* y [[buffer(3)]], device const uint* ul [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float xs[512];
  const uint u = tg / 25u, r2 = tg % 25u, sl = r2 / 5u, rt = r2 % 5u, row = rt * 256u + tid;
  const uint e = ul[u * 10u], t = ul[u * 10u + 2u];
  for (uint i = tid; i < 512u; i += 256u) xs[i] = float(xr[t * 2560u + sl * 512u + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uint* pe = P + (ulong)e * (3u * 80u * 1280u); device const half* de = D3 + (ulong)e * (20u * 1280u);
  float acc = 0.0f;
  for (uint cl = 0; cl < 16u; cl++) {
    const uint cg = sl * 16u + cl;
    const uint p0 = pe[cg * 1280u + row], p1 = pe[(80u + cg) * 1280u + row], p2 = pe[(160u + cg) * 1280u + row];
    threadgroup const float* xp = xs + cl * 32u; float d = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 16u; i++) {
      const uint h = 0x60016001u | (((p0 >> i) & 0x10001u) << 1u) | (((p1 >> i) & 0x10001u) << 2u) | (((p2 >> i) & 0x10001u) << 3u);
      const half2 a = as_type<half2>(h) - half2(516.0h);
      d = fma(float(a.x), xp[i], fma(float(a.y), xp[i + 16u], d));
    }
    acc = fma(36.0f * float(de[(cg >> 2) * 1280u + row]), d, acc);
  }
  y[(u * 5u + sl) * 1280u + row] = acc;
}
"#;
    s += &crate::moe_frt::gen_egu_f3(&crate::moe_frt::egu_f3_cfg());
    s
}

fn fwht128(v: &mut [f32]) {
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    for x in v.iter_mut() {
        *x /= 128f32.sqrt();
    }
}

pub fn bench() {
    let m: usize = 6;
    let pr: f64 = std::env::var("Q38_FL_P")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0.5);
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let t0 = std::time::Instant::now();
    let p: Vec<u32> = (0..NE * PE).map(|_| rnd() as u32).collect();
    let d3: Vec<u16> = (0..NE * NGT * N)
        .map(|_| crate::frt::f2h(0.0005 + (rnd() % 1000) as f32 * 1e-6))
        .collect();
    // fragment repack: element (row r, k) plane b = bit (k % 32) of p[e][(b * NCT + k / 32) * N + r]
    let mut pm = vec![0u32; NE * PE];
    {
        let pp = pm.as_mut_ptr() as usize;
        let p = &p;
        lmh38::par_chunks(NE, 8, |e0, e1| {
            for e in e0..e1 {
                for g in 0..NGT {
                    for tq in 0..40 {
                        for b in 0..3 {
                            for lane in 0..32 {
                                let qid = lane / 4;
                                let fm = (qid & 4) + ((lane / 2) % 4);
                                let fnn = (qid & 2) * 2 + (lane % 2) * 2;
                                for i in 0..4 {
                                    let r = tq * 32 + i * 8 + fm;
                                    let mut u = 0u32;
                                    for kb in 0..16 {
                                        for j in 0..2 {
                                            let k = g * 128 + kb * 8 + fnn + j;
                                            let bit = (p[e * PE + (b * NCT + k / 32) * N + r]
                                                >> (k % 32))
                                                & 1;
                                            u |= bit << (kb + 16 * j);
                                        }
                                    }
                                    unsafe {
                                        *(pp as *mut u32).add(
                                            e * PE + (((g * 40 + tq) * 3 + b) * 32 + lane) * 4 + i,
                                        ) = u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    let mut pm2 = vec![0u32; NE * PE];
    {
        let pp = pm2.as_mut_ptr() as usize;
        let p = &p;
        lmh38::par_chunks(NE, 8, |e0, e1| {
            for e in e0..e1 {
                for g in 0..NGT {
                    for tq in 0..40 {
                        for lane in 0..32 {
                            let qid = lane / 4;
                            let fm = (qid & 4) + ((lane / 2) % 4);
                            let fnn = (qid & 2) * 2 + (lane % 2) * 2;
                            for i in 0..4 {
                                let r = tq * 32 + i * 8 + fm;
                                let mut w = [0u32; 3];
                                let code = |k: usize| {
                                    (0..3)
                                        .map(|b| {
                                            ((p[e * PE + (b * NCT + k / 32) * N + r] >> (k % 32))
                                                & 1)
                                                << b
                                        })
                                        .sum::<u32>()
                                };
                                for kb in 0..16 {
                                    for j in 0..2 {
                                        let q = code(g * 128 + kb * 8 + fnn + j);
                                        if kb < 15 {
                                            w[kb / 5] |= q << (3 * (kb % 5) + 16 * j);
                                        } else {
                                            for b in 0..3 {
                                                w[b] |= ((q >> b) & 1) << (15 + 16 * j);
                                            }
                                        }
                                    }
                                }
                                for b in 0..3 {
                                    unsafe {
                                        *(pp as *mut u32).add(
                                            e * PE + (((g * 40 + tq) * 3 + b) * 32 + lane) * 4 + i,
                                        ) = w[b];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    eprintln!("weights + repack {:.1}s", t0.elapsed().as_secs_f64());
    let sgn: Vec<f32> = (0..D)
        .map(|_| if rnd() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let x: Vec<f32> = (0..8 * D)
        .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    let mut xr = vec![0f32; 8 * D];
    for t in 0..8 {
        for g in 0..NGT {
            let v = &mut xr[t * D + g * 128..t * D + g * 128 + 128];
            for j in 0..128 {
                v[j] = x[t * D + g * 128 + j] * sgn[g * 128 + j];
            }
            fwht128(v);
        }
    }
    let xrh: Vec<u16> = xr.iter().map(|&v| crate::frt::f2h(v)).collect();
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&msl(), &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let cfg = crate::moe_frt::egu_f3_cfg();
    let lutn = crate::moe_frt::egu_f3_name(&cfg);
    let mma_k = std::env::var("Q38_FL_K").unwrap_or("k_egu_mma2".into());
    let (pm_m, ph2, plut) = (pso(&mma_k), pso("k_egu_h2"), pso(&lutn));
    let sh = MTLResourceOptions::StorageModeShared;
    let mk = |p: *const u8, n: usize| dev.new_buffer_with_data(p as *const _, n as u64, sh);
    let pmv = if mma_k == "k_egu_mma2" { &pm2 } else { &pm };
    let (pb, pmb, db) = (
        mk(p.as_ptr() as *const u8, 4 * p.len()),
        mk(pmv.as_ptr() as *const u8, 4 * pmv.len()),
        mk(d3.as_ptr() as *const u8, 2 * d3.len()),
    );
    let (xb, xrb, sgb) = (
        mk(x.as_ptr() as *const u8, 4 * x.len()),
        mk(xrh.as_ptr() as *const u8, 2 * xrh.len()),
        mk(sgn.as_ptr() as *const u8, 4 * D),
    );
    let ylut = dev.new_buffer((4 * 8 * cfg.ks * 10 * N) as u64, sh);
    let ynew = dev.new_buffer((4 * 64 * 8 * N) as u64, sh);
    let yh2 = dev.new_buffer((4 * 64 * 5 * N) as u64, sh);
    // routing: eid [m][10]
    let route = |pr: f64, rnd: &mut dyn FnMut() -> u64| -> Vec<[u32; 10]> {
        let mut r: Vec<[u32; 10]> = Vec::new();
        for t in 0..m {
            let mut s = [u32::MAX; 10];
            for j in 0..10 {
                loop {
                    let prev: Vec<u32> = r
                        .iter()
                        .flatten()
                        .copied()
                        .filter(|x| !s.contains(x))
                        .collect::<std::collections::BTreeSet<u32>>()
                        .into_iter()
                        .collect();
                    let e = if t > 0 && !prev.is_empty() && (rnd() % 10000) as f64 / 10000.0 < pr {
                        prev[(rnd() % prev.len() as u64) as usize]
                    } else {
                        (rnd() % NE as u64) as u32
                    };
                    if !s.contains(&e) {
                        s[j] = e;
                        break;
                    }
                }
            }
            r.push(s);
        }
        r
    };
    // unique list [u][e, c, tokens..] from eid
    let uniq = |r: &[[u32; 10]]| -> Vec<[u32; 10]> {
        let mut mp: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
        for (t, s) in r.iter().enumerate() {
            for &e in s {
                mp.entry(e).or_default().push(t as u32);
            }
        }
        mp.into_iter()
            .map(|(e, ts)| {
                let mut l = [0u32; 10];
                l[0] = e;
                l[1] = ts.len() as u32;
                for (i, &t) in ts.iter().enumerate() {
                    l[2 + i] = t;
                }
                l
            })
            .collect()
    };
    let enc = |e: &ComputeCommandEncoderRef,
               k: &ComputePipelineState,
               bufs: &[(&Buffer, u64)],
               tgs: usize,
               th: usize| {
        e.set_compute_pipeline_state(k);
        for (i, (b, o)) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.dispatch_thread_groups(
            MTLSize::new(tgs as u64, 1, 1),
            MTLSize::new(th as u64, 1, 1),
        );
    };
    let gpu_us = |cb: &CommandBufferRef| -> f64 {
        use metal::objc::{msg_send, sel, sel_impl};
        let (a, b): (f64, f64) =
            unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
        (b - a) * 1e6
    };
    // `it` repetitions of: LUT (m dispatches) | mma (all unique) | hybrid (mma c >= 2 + h2 c = 1)
    let run = |mode: usize,
               eid: &Buffer,
               ub: &Buffer,
               ub1: &Buffer,
               nu: usize,
               nu1: usize,
               nt: usize,
               it: usize|
     -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for _ in 0..it {
            match mode {
                0 => {
                    for t in 0..nt {
                        enc(
                            e,
                            &plut,
                            &[
                                (&pb, 0),
                                (&db, 0),
                                (&xb, (4 * D * t) as u64),
                                (&ylut, (4 * cfg.ks * 10 * N * t) as u64),
                                (eid, (40 * t) as u64),
                                (&sgb, 0),
                            ],
                            cfg.tgs(),
                            cfg.threads(),
                        );
                    }
                }
                1 => enc(
                    e,
                    &pm_m,
                    &[(&pmb, 0), (&db, 0), (&xrb, 0), (&ynew, 0), (ub, 0)],
                    nu * 10,
                    128,
                ),
                _ => {
                    if nu > 0 {
                        enc(
                            e,
                            &pm_m,
                            &[(&pmb, 0), (&db, 0), (&xrb, 0), (&ynew, 0), (ub, 0)],
                            nu * 10,
                            128,
                        );
                    }
                    if nu1 > 0 {
                        enc(
                            e,
                            &ph2,
                            &[(&pb, 0), (&db, 0), (&xrb, 0), (&yh2, 0), (ub1, 0)],
                            nu1 * 25,
                            256,
                        );
                    }
                }
            }
        }
        e.end_encoding();
        cb.commit();
        crate::eng::cb_wait(cb);
        gpu_us(cb) / it as f64
    };
    let rd = |b: &Buffer, n: usize| unsafe {
        std::slice::from_raw_parts(b.contents() as *const f32, n).to_vec()
    };
    let ubuf = |l: &[[u32; 10]]| {
        let v: Vec<u32> = l.iter().flatten().copied().collect();
        mk(v.as_ptr() as *const u8, 4 * v.len().max(1))
    };
    let mut rng = {
        let mut zz = 0x1234_5678_9abc_def1u64;
        move || {
            zz ^= zz << 13;
            zz ^= zz >> 7;
            zz ^= zz << 17;
            zz
        }
    };
    // 1. realistic routing: correctness + timing
    let r = route(pr, &mut rng);
    let ul = uniq(&r);
    let (u2, u1): (Vec<[u32; 10]>, Vec<[u32; 10]>) = ul.iter().partition(|l| l[1] >= 2);
    let mut ch = [0usize; 7];
    for l in &ul {
        ch[l[1] as usize] += 1;
    }
    println!(
        "routing M={m} p={pr}: U = {} of 60, c histogram (1..6) {:?}",
        ul.len(),
        &ch[1..]
    );
    let ev: Vec<u32> = r.iter().flatten().copied().collect();
    let eb = mk(ev.as_ptr() as *const u8, 4 * ev.len());
    let (ub, ub2, ub1) = (ubuf(&ul), ubuf(&u2), ubuf(&u1));
    run(0, &eb, &ub, &ub1, ul.len(), 0, m, 1);
    run(1, &eb, &ub, &ub1, ul.len(), 0, m, 1);
    let (yl, yn) = (rd(&ylut, m * cfg.ks * 10 * N), rd(&ynew, ul.len() * 8 * N));
    run(2, &eb, &ub2, &ub1, u2.len(), u1.len(), m, 1);
    let yh = rd(&yh2, u1.len() * 5 * N);
    let (mut emax, mut smax, mut eh) = (0f64, 0f64, 0f64);
    for (ui, l) in ul.iter().enumerate() {
        for j in 0..l[1] as usize {
            let t = l[2 + j] as usize;
            let slot = r[t].iter().position(|&x| x == l[0]).unwrap();
            for row in 0..N {
                let lv: f32 = (0..cfg.ks)
                    .map(|sl| yl[t * cfg.ks * 10 * N + (sl * 10 + slot) * N + row])
                    .sum();
                emax = emax.max((yn[(ui * 8 + j) * N + row] - lv).abs() as f64);
                smax = smax.max(lv.abs() as f64);
            }
        }
    }
    for (ui, l) in u1.iter().enumerate() {
        let t = l[2] as usize;
        let slot = r[t].iter().position(|&x| x == l[0]).unwrap();
        for row in 0..N {
            let lv: f32 = (0..cfg.ks)
                .map(|sl| yl[t * cfg.ks * 10 * N + (sl * 10 + slot) * N + row])
                .sum();
            let hv: f32 = (0..5).map(|sl| yh[(ui * 5 + sl) * N + row]).sum();
            eh = eh.max((hv - lv).abs() as f64);
        }
    }
    println!("check vs LUT: mma max|err| {emax:.2e}, h2 (c=1) max|err| {eh:.2e}, max|y| {smax:.3} (x' half-rounded in the new kernels)");
    let mut best = [f64::INFINITY; 3];
    for _ in 0..6 {
        for md in 0..3 {
            let (a, b, na, nb) = if md == 2 {
                (&ub2, &ub1, u2.len(), u1.len())
            } else {
                (&ub, &ub1, ul.len(), 0)
            };
            best[md] = best[md].min(run(md, &eb, a, b, na, nb, m, 20));
        }
    }
    println!("egu one layer M=6: LUT {:.1} us | mma (all U) {:.1} us ({:.2}x) | hybrid mma c>=2 + h2 c=1 {:.1} us ({:.2}x)", best[0], best[1], best[1] / best[0], best[2], best[2] / best[0]);
    // 2. per-c classes: 40 distinct experts each with c tokens; LUT per slot from 6 tokens x 10 distinct experts
    let distinct: Vec<u32> = {
        let mut v: Vec<u32> = (0..NE as u32).collect();
        for i in (1..v.len()).rev() {
            v.swap(i, (rng() % (i as u64 + 1)) as usize);
        }
        v
    };
    let ev: Vec<u32> = distinct[..60].to_vec();
    let ebd = mk(ev.as_ptr() as *const u8, 240);
    let tl = (0..6)
        .map(|_| run(0, &ebd, &ub, &ub1, 0, 0, 6, 20))
        .fold(f64::INFINITY, f64::min)
        / 60.0;
    let mut line = format!("per (expert, token) slot: LUT {tl:.2} us");
    for c in 1..=4usize {
        let l: Vec<[u32; 10]> = (0..40)
            .map(|i| {
                let mut a = [0u32; 10];
                a[0] = distinct[100 + i];
                a[1] = c as u32;
                for j in 0..c {
                    a[2 + j] = j as u32;
                }
                a
            })
            .collect();
        let b = ubuf(&l);
        let tm = (0..6)
            .map(|_| run(1, &ebd, &b, &b, 40, 0, 6, 20))
            .fold(f64::INFINITY, f64::min)
            / 40.0;
        let mut s = format!(
            " | c={c}: mma {tm:.2} us/expert ({:.2}x LUT c slots)",
            tm / (tl * c as f64)
        );
        if c == 1 {
            let th = (0..6)
                .map(|_| run(2, &ebd, &b, &b, 0, 40, 6, 20))
                .fold(f64::INFINITY, f64::min)
                / 40.0;
            s += &format!(", h2 {th:.2} us ({:.2}x)", th / tl);
        }
        line += &s;
    }
    println!("{line}");
}
