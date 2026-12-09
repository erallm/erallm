//! MMA G1 (q38-5zi follow-up): FRT3 dense GEMV for M tokens through simdgroup_matrix 8x8 (tokens padded to 8 columns).
//! Goal: one kernel whose per-token result does not depend on M (M = 1 plain and M = 3 MTP verify bit-exact), with the M = 3
//! cost close to M = 1 (BP-SWAR-M at M = 3 runs at ~237 GB/s vs ~400 at M = 1).
//! Weights: the frt.rs FRT3 buffers (3 planes P_b at b * NC * N, word [c * N + row], bit i = bit b of weight 32 c + i;
//! d f16 [K/128][N], w = 36 d (q - 3.5)); x rotated in the prologue exactly like bpm.rs (blockdiag(H_128)(sgn x) / sqrt(128)).
//! Threadgroup: 32 rows x one K slice; NSG simdgroups split the 128-groups of the slice. Lane l loads the plane words of row
//! row0 + l (coalesced), row tile i (rows 8i..8i+7) reaches the MMA A layout by simd_shuffle. A[row][k] = code (exact in fp32),
//! B[k][tok] = rotated x (0 for tok >= M), Q = sum_chunks A B per group, C += s_row (Q - 3.5 XG_tok) per group.
//! Fragment layout (Apple simdgroup 8x8, as in MLX steel): lane holds (fm, fn), (fm, fn + 1) with
//! fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2, qid = lane / 4.
use std::fmt::Write;

#[derive(Clone, Copy, Debug)]
/// nsg: simdgroups splitting the 128-groups of one 32-row block; rb: 32-row blocks per threadgroup (share the x prologue)
pub struct Mcfg {
    pub k: usize,
    pub n: usize,
    pub nv: usize,
    pub ks: usize,
    pub nsg: usize,
    pub rb: usize,
    pub mt: usize,
}
impl Mcfg {
    pub fn name(&self) -> String {
        format!(
            "k_mma3_k{}_n{}_ks{}_sg{}_rb{}_m{}",
            self.k, self.n, self.ks, self.nsg, self.rb, self.mt
        )
    }
    pub fn tgs(&self) -> usize {
        self.n / (32 * self.rb) * self.ks
    }
    pub fn threads(&self) -> usize {
        32 * self.nsg * self.rb
    }
}

pub fn cfg(k: usize, n: usize, mt: usize) -> Mcfg {
    let ks = match k {
        6144 => 6,
        2560 | 640 => 1,
        _ => panic!("MMA: no K = {k} site"),
    };
    let ng = k / ks / 128;
    let want: usize = std::env::var("Q38_MMA_SG")
        .map(|v| v.parse().unwrap())
        .unwrap_or(8);
    let nsg = (1..=want.min(ng)).rev().find(|d| ng % d == 0).unwrap();
    // Q38_MMA_RB (default 4): 32-row blocks per threadgroup, halved while < 100 threadgroups or > 1024 threads
    let mut rb: usize = std::env::var("Q38_MMA_RB")
        .map(|v| v.parse().unwrap())
        .unwrap_or(4);
    while rb > 1
        && (n % (32 * rb) != 0
            || n / (32 * rb) * ks < 100
            || 32 * nsg * rb > 1024
            || 4 * (nsg * rb * 256).max(mt * k / ks) + 4 * mt * (k / ks / 128) > 32768)
    {
        rb /= 2;
    }
    let nv = if n == 16512 { 16480 } else { n };
    Mcfg {
        k,
        n,
        nv,
        ks,
        nsg,
        rb,
        mt,
    }
}

pub fn kernel(c: &Mcfg) -> String {
    let (kk, n, nsg, mt, rb) = (c.k / c.ks, c.n, c.nsg, c.mt, c.rb);
    assert!(mt >= 1 && mt <= 8 && kk % 128 == 0 && n % 32 == 0);
    let (ncs, nct, ng, nt) = (kk / 32, c.k / 32, kk / 128, c.threads());
    let isq = format!("{:.9e}f", 1.0 / 128f64.sqrt());
    let red = nsg * rb * 256;
    let xsz = (mt * kk).max(red);
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const half* sc [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]],", c.name()).unwrap();
    writeln!(
        s,
        "  device const float* sgn [[buffer(4)]], constant uint4& st [[buffer(5)]],"
    )
    .unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint RB = {}u, sl = tg / RB, rbi = sg / {nsg}u, sgl = sg - rbi * {nsg}u, rowt = (tg - sl * RB) * {}u, row0 = rowt + rbi * 32u, c0 = sl * {ncs}u;", n / (32 * rb), 32 * rb).unwrap();
    writeln!(
        s,
        "  threadgroup float xs[{xsz}];\n  threadgroup float XG[{}];",
        mt * ng
    )
    .unwrap();
    // prologue: rotate the M tokens' x slice into xs[t][kk] + 128-group sums
    for t in 0..mt {
        writeln!(
            s,
            "  for (uint b0 = sg * 128u; b0 < {kk}u; b0 += {}u) {{",
            nsg * rb * 128
        )
        .unwrap();
        writeln!(s, "    const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)(x0 + {t}u * st.x + sl * st.y + e0) * *(device const float4*)(sgn + sl * {kk}u + e0);").unwrap();
        s += "    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n";
        let mut m = 1;
        while 4 * m < 128 {
            writeln!(s, "    {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
            m *= 2;
        }
        writeln!(s, "    v *= {isq};").unwrap();
        writeln!(s, "    *(threadgroup float4*)(xs + {}u + e0) = v;", t * kk).unwrap();
        s += "    float cs = (v.x + v.y) + (v.z + v.w);\n";
        for m in [1, 2, 4, 8, 16] {
            writeln!(s, "    cs += simd_shuffle_xor(cs, ushort({m}));").unwrap();
        }
        writeln!(s, "    if (lane == 0u) XG[{}u + (b0 >> 7u)] = cs;", t * ng).unwrap();
        s += "  }\n";
    }
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += "  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;\n";
    s += "  simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), C1 = C0, C2 = C0, C3 = C0;\n";
    for b in 0..3 {
        writeln!(
            s,
            "  device const uint* P{b} = P + {}u + row0 + lane;",
            b * nct * n
        )
        .unwrap();
    }
    writeln!(s, "  for (uint g = sgl; g < {ng}u; g += {nsg}u) {{").unwrap();
    s += "    simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), Q1 = Q0, Q2 = Q0, Q3 = Q0;\n";
    s += "    for (uint cc = 0u; cc < 4u; cc++) {\n";
    s += "      const uint c = g * 4u + cc, cg = c0 + c;\n";
    for b in 0..3 {
        writeln!(s, "      const uint w{b} = P{b}[cg * {n}u];").unwrap();
    }
    // B fragments: x[tok][c * 32 + 8 j + fm] for tok = fn, fn + 1 (0 beyond M)
    for j in 0..4 {
        writeln!(s, "      simdgroup_float8x8 B{j};").unwrap();
        for e in 0..2 {
            writeln!(s, "      B{j}.thread_elements()[{e}] = (fn + {e}u < {mt}u) ? xs[(fn + {e}u) * {kk}u + c * 32u + {}u + fm] : 0.0f;", 8 * j).unwrap();
        }
    }
    for i in 0..4 {
        writeln!(s, "      {{ const ushort src = ushort({}u + fm);", 8 * i).unwrap();
        s += "        const uint u0 = simd_shuffle(w0, src) >> fn, u1 = simd_shuffle(w1, src) >> fn, u2 = simd_shuffle(w2, src) >> fn;\n";
        s += "        const uint ca = (u0 & 0x01010101u) | ((u1 & 0x01010101u) << 1u) | ((u2 & 0x01010101u) << 2u);\n";
        s += "        const uint cb = ((u0 >> 1u) & 0x01010101u) | (u1 & 0x02020202u) | ((u2 & 0x02020202u) << 1u);\n";
        s += "        const float4 fa = float4(as_type<uchar4>(ca)), fb = float4(as_type<uchar4>(cb));\n";
        for (j, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            writeln!(s, "        {{ simdgroup_float8x8 A; A.thread_elements()[0] = fa.{comp}; A.thread_elements()[1] = fb.{comp}; simdgroup_multiply_accumulate(Q{i}, A, B{j}, Q{i}); }}").unwrap();
        }
        s += "      }\n";
    }
    s += "    }\n";
    // group epilogue (lane-local: C rows fm of tile i, tokens fn, fn + 1)
    writeln!(s, "    const uint gg = sl * {ng}u + g;").unwrap();
    s += "    const float xg0 = (fn < MT) ? XG[fn * NG + g] : 0.0f, xg1 = (fn + 1u < MT) ? XG[(fn + 1u) * NG + g] : 0.0f;\n"
        .replace("MT", &format!("{mt}u")).replace("NG", &format!("{ng}u")).as_str();
    for i in 0..4 {
        writeln!(
            s,
            "    {{ const float sr = 36.0f * float(sc[gg * {n}u + row0 + {}u + fm]);",
            8 * i
        )
        .unwrap();
        writeln!(s, "      C{i}.thread_elements()[0] = fma(sr, fma(-3.5f, xg0, Q{i}.thread_elements()[0]), C{i}.thread_elements()[0]);").unwrap();
        writeln!(s, "      C{i}.thread_elements()[1] = fma(sr, fma(-3.5f, xg1, Q{i}.thread_elements()[1]), C{i}.thread_elements()[1]); }}").unwrap();
    }
    s += "  }\n";
    // cross-simdgroup reduction through xs: red[sg][row 0..31][tok 0..7]
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    for i in 0..4 {
        writeln!(s, "  xs[(sg * 32u + {}u + fm) * 8u + fn] = C{i}.thread_elements()[0]; xs[(sg * 32u + {}u + fm) * 8u + fn + 1u] = C{i}.thread_elements()[1];", 8 * i, 8 * i).unwrap();
    }
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    writeln!(
        s,
        "  for (uint e = tid; e < {}u; e += {nt}u) {{",
        32 * rb * mt
    )
    .unwrap();
    writeln!(
        s,
        "    const uint t = e / {}u, r = e - t * {}u, rbe = r / 32u, rr = r - rbe * 32u;",
        32 * rb,
        32 * rb
    )
    .unwrap();
    writeln!(s, "    float a = 0.0f; for (uint k = 0u; k < {nsg}u; k++) a += xs[((rbe * {nsg}u + k) * 32u + rr) * 8u + t];").unwrap();
    writeln!(
        s,
        "    if (rowt + r < {}u) y0[sl * st.w + t * st.z + rowt + r] = a;",
        c.nv
    )
    .unwrap();
    s += "  }\n}\n";
    s
}

/// `q38c mmabench`: per FRT3 dense site: MMA M = 1 / M = 3 vs f64 (err), per-token bit-exactness MMA M = 1 vs M = 3 (and BPM M = 1
/// vs M = 3 as the reference contract), timing MMA M = 1 / M = 3 vs BP-SWAR-M M = 1 / M = 3 (weights rotated over copies > SLC).
pub fn bench() {
    use crate::frt::{f2h, fwht, h2f, pack};
    use metal::*;
    use std::time::Instant;
    let mt = 3usize;
    let sites: Vec<(&str, usize, usize)> = vec![
        ("gin qkvz", 16384, 2560),
        ("ain qkv", 13312, 2560),
        ("out6/o", 2560, 6144),
        ("shexp gu", 1280, 2560),
        ("shexp dn", 2560, 640),
    ];
    // BP-SWAR-M with the K = 2560 sites split in two K slices (half the x threadgroup memory; partials summed later, not timed)
    let kss: usize = std::env::var("Q38_MMA_BKS")
        .map(|v| v.parse().unwrap())
        .unwrap_or(2); // K slices of the split BPM variant (2560 / kss % 128 == 0)
    let bks2 = |k: usize, n: usize, m: usize| {
        let mut b = crate::bpm::cfg(k, n, 3, m);
        if k == 2560 {
            b.ks = kss;
            b.sgk = (k / kss / 32).min(8).min(1024 / (32 * b.rg));
        }
        b
    };
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let mut seen = std::collections::HashSet::new();
    for &(_, n, k) in &sites {
        for m in [1, mt] {
            let a = cfg(k, n, m);
            if seen.insert(a.name()) {
                src += &kernel(&a);
            }
            for b in [crate::bpm::cfg(k, n, 3, m), bks2(k, n, m)] {
                if seen.insert(b.name()) {
                    src += &crate::bpm::kernel(&b);
                }
            }
        }
    }
    if std::env::var("Q38_MMA_DUMP").is_ok() {
        std::fs::write("target/ref_audit/q38_mma.metal", &src).unwrap();
        println!("wrote target/ref_audit/q38_mma.metal");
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
    // Q38_MMA_COMPILE=1: compile + pipeline states only (no dispatch)
    if std::env::var("Q38_MMA_COMPILE").is_ok() {
        for n in seen.iter() {
            let p = pso(n);
            println!(
                "{n}: maxThreads {} tgmem {}",
                p.max_total_threads_per_threadgroup(),
                p.static_threadgroup_memory_length()
            );
        }
        return;
    }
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
    let it: usize = std::env::var("Q38_FRT_IT")
        .map(|v| v.parse().unwrap())
        .unwrap_or(200);
    let labels = [
        "MMA m1",
        "MMA m3",
        "BPM m1",
        "BPM m3",
        "BPMks2 m1",
        "BPMks2 m3",
    ];
    let mut tot = [0f64; 6];
    struct K {
        p: ComputePipelineState,
        tgs: usize,
        th: usize,
        name: String,
        ks: usize,
        fold: bool,
    }
    for &(name, n, k) in &sites {
        let sliced = k == 6144;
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
        let codes: Vec<u8> = (0..n * k).map(|_| (rnd() % 8) as u8).collect();
        let dh: Vec<u16> = (0..n * k / 128)
            .map(|_| f2h(1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0)))
            .collect();
        let yref: Vec<Vec<f64>> = (0..mt)
            .map(|t| {
                let mut xr: Vec<f64> = (0..k).map(|i| (xt[t][i] * sgv[i]) as f64).collect();
                for b in xr.chunks_mut(128) {
                    fwht(b);
                }
                (0..n)
                    .map(|r| {
                        (0..k)
                            .map(|j| {
                                36.0 * h2f(dh[r * (k / 128) + j / 128]) as f64
                                    * (codes[r * k + j] as f64 - 3.5)
                                    * xr[j]
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let (pl, dd) = pack(&codes, &dh, n, k, 128);
        let bytes = pl.len() * 4 + dd.len() * 2;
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
        let db: Vec<Buffer> = (0..copies)
            .map(|_| {
                mk(unsafe { std::slice::from_raw_parts(dd.as_ptr() as *const u8, dd.len() * 2) })
            })
            .collect();
        let sgb = mk(&by(&sgv));
        // x layout for a token subset (plain [t][K] or the K-sliced [slice][t][1024])
        let lay = |toks: &[usize]| -> Vec<f32> {
            let m = toks.len();
            if sliced {
                let mut v = vec![0f32; m * k];
                for (ti, &t) in toks.iter().enumerate() {
                    for i in 0..k {
                        v[(i / 1024) * m * 1024 + ti * 1024 + i % 1024] = xt[t][i];
                    }
                }
                v
            } else {
                toks.iter().flat_map(|&t| xt[t].iter().copied()).collect()
            }
        };
        // st: x token / slice strides, output token / slice strides; outputs are per-slice partials y[(sl * m + t) * n + row]
        let stf = |m: usize, ks: usize| -> [u32; 4] {
            if sliced {
                [1024, (m * 1024) as u32, n as u32, (m * n) as u32]
            } else {
                [k as u32, (k / ks) as u32, n as u32, (m * n) as u32]
            }
        };
        let all: Vec<usize> = (0..mt).collect();
        let x3 = mk(&by(&lay(&all)));
        let x1: Vec<Buffer> = (0..mt).map(|t| mk(&by(&lay(&[t])))).collect();
        let y3 = dev.new_buffer((4 * 6 * mt * n) as u64, sh);
        let y1 = dev.new_buffer((4 * 6 * n) as u64, sh);
        let mm = |m: usize| {
            let c = cfg(k, n, m);
            K {
                p: pso(&c.name()),
                tgs: c.tgs(),
                th: c.threads(),
                name: c.name(),
                ks: c.ks,
                fold: false,
            }
        };
        let bk = |c: crate::bpm::Bcfg| K {
            p: pso(&c.name()),
            tgs: c.tgs(),
            th: c.threads(),
            name: c.name(),
            ks: if c.fold { 1 } else { c.ks },
            fold: c.fold,
        };
        // Q38_BPM_KS2=1: the 'BPM' columns are the fold kernels (pp / ctr scratch; outputs final, not partials)
        let fpp = dev.new_buffer((4 * 2 * mt * n) as u64, sh);
        let fct = {
            let z = vec![0u32; 4096];
            dev.new_buffer_with_data(z.as_ptr() as *const _, 4 * 4096, sh)
        };
        let kerns = [
            mm(1),
            mm(mt),
            bk(crate::bpm::cfg(k, n, 3, 1)),
            bk(crate::bpm::cfg(k, n, 3, mt)),
            bk(bks2(k, n, 1)),
            bk(bks2(k, n, mt)),
        ];
        let enc =
            |e: &ComputeCommandEncoderRef, kk: &K, m: usize, xb: &Buffer, yb: &Buffer, i: usize| {
                let mut st = stf(m, kk.ks);
                if kk.fold {
                    st[1] = (k / 2) as u32;
                    e.set_buffer(6, Some(&fpp), 0);
                    e.set_buffer(7, Some(&fct), 0);
                }
                e.set_compute_pipeline_state(&kk.p);
                e.set_buffer(0, Some(&pb[i]), 0);
                e.set_buffer(1, Some(&db[i]), 0);
                e.set_buffer(2, Some(xb), 0);
                e.set_buffer(3, Some(yb), 0);
                e.set_buffer(4, Some(&sgb), 0);
                e.set_bytes(5, 16, st.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(kk.tgs as u64, 1, 1),
                    MTLSize::new(kk.th as u64, 1, 1),
                );
            };
        let run1 = |kk: &K, m: usize, xb: &Buffer, yb: &Buffer| -> Vec<f32> {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            enc(e, kk, m, xb, yb, 0);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, kk.ks * m * n) }
                .to_vec()
        };
        let parts = |y: &[f32], ks: usize, m: usize, t: usize, r: usize| -> Vec<f32> {
            (0..ks).map(|sl| y[(sl * m + t) * n + r]).collect()
        };
        let nv = if n == 16512 { 16480 } else { n };
        let err = |y: &[f32], ks: usize, m: usize, t: usize, tr: usize| {
            let (mut me, mut mx) = (0f64, 0f64);
            for r in 0..nv {
                let v: f64 = parts(y, ks, m, t, r).iter().map(|&p| p as f64).sum();
                me = me.max((v - yref[tr][r]).abs());
                mx = mx.max(yref[tr][r].abs());
            }
            me / mx
        };
        let mut rep = String::new();
        for (lab, m1i, m3i) in [("MMA", 0usize, 1usize), ("BPM", 2, 3), ("BPMks2", 4, 5)] {
            if m1i == 4 && k != 2560 {
                continue;
            }
            let (k1, k3) = (&kerns[m1i], &kerns[m3i]);
            let y3v = run1(k3, mt, &x3, &y3);
            let e3 = (0..mt)
                .map(|t| err(&y3v, k3.ks, mt, t, t))
                .fold(0f64, f64::max);
            let mut ndiff = 0usize;
            let mut e1 = 0f64;
            for t in 0..mt {
                let y1v = run1(k1, 1, &x1[t], &y1);
                e1 = e1.max(err(&y1v, k1.ks, 1, 0, t));
                for r in 0..nv {
                    if parts(&y1v, k1.ks, 1, 0, r)
                        .iter()
                        .zip(parts(&y3v, k3.ks, mt, t, r))
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        ndiff += 1;
                    }
                }
            }
            write!(rep, " {lab} err {:.1e}/{:.1e} m1!=m{mt} {ndiff} |", e1, e3).unwrap();
            if m1i == 0 {
                assert!(
                    e3 < 1e-5 && e1 < 1e-5,
                    "{name}: MMA mismatch vs f64 ({e1:.2e} {e3:.2e})"
                );
            }
        }
        let mut us = [0f64; 6];
        for j in 0..6 {
            if j >= 4 && k != 2560 {
                continue;
            }
            let m = if j % 2 == 0 { 1 } else { mt };
            let (xb, yb) = if m == 1 { (&x1[0], &y1) } else { (&x3, &y3) };
            let mut ts = vec![];
            for _ in 0..5 {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                for i in 0..it {
                    enc(e, &kerns[j], m, xb, yb, i % copies);
                }
                e.end_encoding();
                let t = Instant::now();
                cb.commit();
                cb.wait_until_completed();
                ts.push(t.elapsed().as_secs_f64() / it as f64);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            us[j] = ts[2] * 1e6;
        }
        for j in 0..6 {
            tot[j] += if us[j] > 0.0 { us[j] } else { us[j - 2] };
        }
        println!("{name:9} N{n:6} K{k:5} {:.1} MB{rep}", bytes as f64 / 1e6);
        let mut l = String::from("         ");
        for j in 0..6 {
            if us[j] > 0.0 {
                write!(
                    l,
                    " {} {:5.1}us({:3.0}GB/s)",
                    labels[j],
                    us[j],
                    bytes as f64 / us[j] / 1e3
                )
                .unwrap();
            }
        }
        println!("{l}  [{} | {}]", kerns[1].name, kerns[3].name);
    }
    let mut l = String::from("sum (ks2 falls back to ks1 where n/a):");
    for j in 0..6 {
        write!(l, " {} {:.0}", labels[j], tot[j]).unwrap();
    }
    println!("{l} us");
}
