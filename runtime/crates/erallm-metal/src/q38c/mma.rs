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
