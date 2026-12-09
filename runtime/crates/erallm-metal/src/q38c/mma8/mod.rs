//! A8 MMA G1: the checkpoint's 8-bit affine dense GEMV (w = s q + b per 64-group, s|b bf16 pair u32 sb[row][K/64]) for M
//! tokens through simdgroup_matrix 8x8 (tokens padded to 8 columns) on an MMA-native, lossless byte reorder of the weights:
//!   Wp uint2 [row tile (8 rows)][chunk (32 k)][lane]: lane (fm, fn) holds row fm's bytes k = 8 j + fn, 8 j + fn + 1, j = 0..3
//!   (bytes 2 j, 2 j + 1), so every lane loads 8 contiguous bytes per (tile, chunk) and no shuffles are needed.
//! Per 64-group: Q = sum A B (A = q exact in fp32, B = x, 0 beyond M), C += s_row Q + b_row XG_tok (XG = group sum of x).
//! Per token the arithmetic does not depend on M (columns of an MMA are independent): M = 1 plain == M = 3 verify bitwise.
//! Fragment layout as in mma.rs (fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2, qid = lane / 4).
use std::fmt::Write;

#[derive(Clone, Copy, Debug)]
/// ns K slices (matrix s = rows [n][k] at s * n * k bytes; x of token t in slice s at x + (s * M + t) * xst, y at y + (s * M + t) * yst)
/// ml: tokens of the K-sliced activation layout (= mt except for a token chunk of a wider M-token step, ns > 1)
/// rt: 8-row tiles per simdgroup (4; MMA16 kernels for 8 < mt <= 16: Q38_MMA16_RT, default 2)
pub struct M8 {
    pub k: usize,
    pub n: usize,
    pub nsg: usize,
    pub rb: usize,
    pub mt: usize,
    pub ns: usize,
    pub xst: usize,
    pub yst: usize,
    pub ml: usize,
    pub rt: usize,
}
impl M8 {
    pub fn name(&self) -> String {
        if self.mt > 8 {
            return format!(
                "k_mma16_k{}_n{}_s{}_x{}_y{}_sg{}_rb{}_rt{}_m{}{}",
                self.k,
                self.n,
                self.ns,
                self.xst,
                self.yst,
                self.nsg,
                self.rb,
                self.rt,
                self.mt,
                if self.ml != self.mt {
                    format!("_l{}", self.ml)
                } else {
                    String::new()
                }
            );
        }
        format!(
            "k_mma8_k{}_n{}_s{}_x{}_y{}_sg{}_rb{}_m{}{}",
            self.k,
            self.n,
            self.ns,
            self.xst,
            self.yst,
            self.nsg,
            self.rb,
            self.mt,
            if self.ml != self.mt {
                format!("_l{}", self.ml)
            } else {
                String::new()
            }
        )
    }
    pub fn tgs(&self) -> usize {
        self.ns * self.n / (8 * self.rt * self.rb)
    }
    pub fn threads(&self) -> usize {
        32 * self.nsg * self.rb
    }
}

/// Q38_MMA8_SG (default 4): simdgroups splitting the 64-groups of a 32-row block; Q38_MMA8_RB (default 4): row blocks per
/// threadgroup (largest <= want dividing N / 32 with <= 1024 threads and the reduction in 32 KB)
pub fn cfg(k: usize, n: usize, mt: usize) -> M8 {
    cfg_s(k, n, mt, 1, k, n)
}
pub fn cfg_s(k: usize, n: usize, mt: usize, ns: usize, xst: usize, yst: usize) -> M8 {
    assert!(n % 32 == 0 && k % 64 == 0);
    let ng = k / 64;
    let want: usize = std::env::var("Q38_MMA8_SG")
        .map(|v| v.parse().unwrap())
        .unwrap_or(4);
    // the divisor of the group count (<= 8) closest to want (ties: larger)
    let nsg = (1..=8usize.min(ng))
        .filter(|d| ng % d == 0)
        .min_by_key(|&d| ((d as i64 - want as i64).abs(), -(d as i64)))
        .unwrap();
    let rbw: usize = std::env::var("Q38_MMA8_RB")
        .map(|v| v.parse().unwrap())
        .unwrap_or(4);
    // >= 80 threadgroups where possible
    if mt > 8 && mt <= 16 && mma16_on() {
        // MMA16: same nsg (the per-column K split, so the same per-column arithmetic as the <= 8-column chunks)
        let rt: usize = std::env::var("Q38_MMA16_RT")
            .map(|v| v.parse().unwrap())
            .unwrap_or(2);
        let rbw: usize = std::env::var("Q38_MMA16_RB")
            .map(|v| v.parse().unwrap())
            .unwrap_or(rbw);
        assert!(rt == 2 || rt == 4);
        let rb = (1..=rbw)
            .rev()
            .find(|&r| {
                (n / (8 * rt)) % r == 0
                    && 32 * nsg * r <= 1024
                    && 4 * (nsg * r * rt * 64 + mt * ng) <= 32768
                    && (r == 1 || ns * n / (8 * rt * r) >= 80)
            })
            .unwrap();
        return M8 {
            k,
            n,
            nsg,
            rb,
            mt,
            ns,
            xst,
            yst,
            ml: mt,
            rt,
        };
    }
    let rb = (1..=rbw)
        .rev()
        .find(|&r| {
            (n / 32) % r == 0
                && 32 * nsg * r <= 1024
                && 4 * (nsg * r * 256 + mt * ng) <= 32768
                && (r == 1 || ns * n / (32 * r) >= 80)
        })
        .unwrap();
    M8 {
        k,
        n,
        nsg,
        rb,
        mt,
        ns,
        xst,
        yst,
        ml: mt,
        rt: 4,
    }
}
/// Q38_MMA16 (default on): 8 < M <= 16 tokens in one weight pass (2 column tiles) instead of two <= 8-column chunks
pub fn mma16_on() -> bool {
    std::env::var("Q38_MMA16").map(|v| v != "0").unwrap_or(true)
}

/// MMA-native reorder of row-major A8 codes q[n][k] (lossless; same bytes)
pub fn repack(q: &[u8], n: usize, k: usize) -> Vec<u8> {
    let nc = k / 32;
    let mut w = vec![0u8; n * k];
    for ti in 0..n / 8 {
        for c in 0..nc {
            for lane in 0..32usize {
                let qid = lane / 4;
                let fm = (qid & 4) + ((lane / 2) % 4);
                let fnn = (qid & 2) * 2 + (lane % 2) * 2;
                let o = ((ti * nc + c) * 32 + lane) * 8;
                let r = ti * 8 + fm;
                for j in 0..4 {
                    for e in 0..2 {
                        w[o + 2 * j + e] = q[r * k + c * 32 + 8 * j + fnn + e];
                    }
                }
            }
        }
    }
    w
}

pub fn kernel(c: &M8) -> String {
    if c.mt > 8 {
        kernel16(c)
    } else {
        kernel_x(c, false)
    }
}
/// R50 B1: the n1568 router|shared-gate-up GEMV with k_topk fused: the last of the router-row threadgroups (rows < 288,
/// device atomic counter, self-resetting as k_rtr_topk_36tg) runs k_topk's softmax / top-10 for every token
pub fn kernel_tk(c: &M8) -> String {
    kernel_x(c, true)
}
pub fn tk_name(c: &M8) -> String {
    format!("{}_tk", c.name())
}
/// router-row threadgroups of a k_topk-fused configuration (None: not fusable)
pub fn tk_tgs(c: &M8) -> Option<usize> {
    let rows = 32 * c.rb;
    (c.n == crate::eng::rsh()
        && c.k == 2560
        && c.ns == 1
        && c.mt <= 8
        && tk_ne() % rows == 0
        && 512 % c.threads() == 0
        && c.threads() <= 512)
        .then(|| tk_ne() / rows)
}
/// routed experts (router rows of the fused n = NE + 1280 GEMV): architecture.topology num_experts
pub fn tk_ne() -> usize {
    crate::eng::ne()
}
pub const TK_K: usize = 10;
/// simd_best / topk_sel of hcmoe.rs (same selection), constants TK_NE / TK_K
pub fn tk_helpers() -> String {
    format!(
        r#"
constant constexpr uint TK_NE = {}u, TK_K = {TK_K}u;
inline void tk_best(thread float& bv, thread uint& bi) {{
  for (ushort o = 16; o > 0; o >>= 1) {{ float ov = simd_shuffle_xor(bv, o); uint oi = simd_shuffle_xor(bi, o); if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }} }}
}}
template <uint NSGT, uint VPL>
inline void tk_sel(threadgroup const float* p, threadgroup float* cv, threadgroup uint* ci, threadgroup uint* sel, uint tid, uint lane, uint sg) {{
  float v[VPL]; uint ix[VPL];
  for (uint u = 0; u < VPL; u++) {{ uint i = tid + u * 32 * NSGT; ix[u] = i; v[u] = (i < TK_NE) ? p[i] : -1.0f; }}
  for (uint k = 0; k < TK_K; k++) {{
    float bv = v[0]; uint bi = ix[0];
    for (uint u = 1; u < VPL; u++) if (v[u] > bv || (v[u] == bv && ix[u] < bi)) {{ bv = v[u]; bi = ix[u]; }}
    tk_best(bv, bi);
    for (uint u = 0; u < VPL; u++) if (ix[u] == bi) v[u] = -3.0f;
    if (lane == 0) {{ cv[sg * TK_K + k] = bv; ci[sg * TK_K + k] = bi; }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {{
    constexpr uint NC = NSGT * TK_K, CPL = (NC + 31) / 32;
    float w[CPL]; uint wi[CPL];
    for (uint u = 0; u < CPL; u++) {{ uint c = lane + 32 * u; w[u] = (c < NC) ? cv[c] : -4.0f; wi[u] = (c < NC) ? ci[c] : 0xFFFFFFFFu; }}
    for (uint k = 0; k < TK_K; k++) {{
      float bv = w[0]; uint bi = wi[0];
      for (uint u = 1; u < CPL; u++) if (w[u] > bv || (w[u] == bv && wi[u] < bi)) {{ bv = w[u]; bi = wi[u]; }}
      tk_best(bv, bi);
      for (uint u = 0; u < CPL; u++) if (wi[u] == bi) w[u] = -5.0f;
      if (lane == 0) sel[k] = bi;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}
"#,
        tk_ne()
    )
}
fn kernel_x(c: &M8, tk: bool) -> String {
    assert!(c.mt <= 8 && c.rt == 4);
    let (k, n, nsg, rb, mt, xst, yst) = (c.k, c.n, c.nsg, c.rb, c.mt, c.xst, c.yst);
    let (nc, ng, nt) = (k / 32, k / 64, c.threads());
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint2* W [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]],{}",
        if tk { tk_name(c) } else { c.name() }, if tk { " device uint* eid [[buffer(4)]], device float* ew [[buffer(5)]], device atomic_uint* ctr [[buffer(6)]]," } else { "" }).unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint sl = tg / {}u, rbi = sg / {nsg}u, sgl = sg - rbi * {nsg}u, rowt = (tg - sl * {}u) * {}u, row0 = rowt + rbi * 32u, t0 = row0 >> 3;", n / (32 * rb), n / (32 * rb), 32 * rb).unwrap();
    writeln!(
        s,
        "  W += sl * {}u; sb += sl * {}u; x += sl * {}u; y += sl * {}u;",
        n * k / 8,
        n * (k / 64),
        c.ml * xst,
        c.ml * yst
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float XG[{}];\n  threadgroup float red[{}];",
        mt * ng,
        nsg * rb * 256
    )
    .unwrap();
    // XG: 64-group sums of x per token (fixed order)
    writeln!(s, "  for (uint i = tid; i < {}u; i += {nt}u) {{", mt * ng).unwrap();
    writeln!(s, "    const uint t = i / {ng}u, g = i - t * {ng}u; device const float4* xp = (device const float4*)(x + t * {xst}u + g * 64u);").unwrap();
    s += "    float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));\n";
    s += "    a += ((xp[8] + xp[9]) + (xp[10] + xp[11])) + ((xp[12] + xp[13]) + (xp[14] + xp[15]));\n";
    s += "    XG[i] = (a.x + a.y) + (a.z + a.w);\n  }\n";
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += "  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;\n";
    s += "  simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), C1 = C0, C2 = C0, C3 = C0;\n";
    // x of tokens fn, fn + 1 (clamped pointer when beyond M; the value is replaced by 0)
    writeln!(s, "  const bool v0 = fn < {mt}u, v1 = fn + 1u < {mt}u;").unwrap();
    writeln!(s, "  device const float* x0 = x + min(fn, {}u) * {xst}u + fm; device const float* x1 = x + min(fn + 1u, {}u) * {xst}u + fm;", mt - 1, mt - 1).unwrap();
    writeln!(s, "  for (uint g = sgl; g < {ng}u; g += {nsg}u) {{").unwrap();
    s += "    simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), Q1 = Q0, Q2 = Q0, Q3 = Q0;\n";
    s += "    for (uint cc = 0u; cc < 2u; cc++) {\n      const uint c = g * 2u + cc;\n";
    for i in 0..4 {
        writeln!(
            s,
            "      const uint2 w{i} = W[((t0 + {i}u) * {nc}u + c) * 32u + lane];"
        )
        .unwrap();
    }
    for j in 0..4 {
        writeln!(s, "      simdgroup_float8x8 B{j}; B{j}.thread_elements()[0] = v0 ? x0[c * 32u + {}u] : 0.0f; B{j}.thread_elements()[1] = v1 ? x1[c * 32u + {}u] : 0.0f;", 8 * j, 8 * j).unwrap();
    }
    for i in 0..4 {
        writeln!(s, "      {{ const float4 lo = float4(as_type<uchar4>(w{i}.x)), hi = float4(as_type<uchar4>(w{i}.y)); simdgroup_float8x8 A;").unwrap();
        for (j, (v, a, b)) in [
            ("lo", "x", "y"),
            ("lo", "z", "w"),
            ("hi", "x", "y"),
            ("hi", "z", "w"),
        ]
        .iter()
        .enumerate()
        {
            writeln!(s, "        A.thread_elements()[0] = {v}.{a}; A.thread_elements()[1] = {v}.{b}; simdgroup_multiply_accumulate(Q{i}, A, B{j}, Q{i});").unwrap();
        }
        s += "      }\n";
    }
    s += "    }\n";
    writeln!(s, "    const float xg0 = v0 ? XG[fn * {ng}u + g] : 0.0f, xg1 = v1 ? XG[(fn + 1u) * {ng}u + g] : 0.0f;").unwrap();
    for i in 0..4 {
        writeln!(s, "    {{ const uint sbv = sb[(row0 + {}u + fm) * {ng}u + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);", 8 * i).unwrap();
        writeln!(s, "      C{i}.thread_elements()[0] = fma(sc, Q{i}.thread_elements()[0], fma(bi, xg0, C{i}.thread_elements()[0]));").unwrap();
        writeln!(s, "      C{i}.thread_elements()[1] = fma(sc, Q{i}.thread_elements()[1], fma(bi, xg1, C{i}.thread_elements()[1])); }}").unwrap();
    }
    s += "  }\n";
    for i in 0..4 {
        writeln!(s, "  red[(sg * 32u + {}u + fm) * 8u + fn] = C{i}.thread_elements()[0]; red[(sg * 32u + {}u + fm) * 8u + fn + 1u] = C{i}.thread_elements()[1];", 8 * i, 8 * i).unwrap();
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
    writeln!(s, "    float a = 0.0f; for (uint q = 0u; q < {nsg}u; q++) a += red[((rbe * {nsg}u + q) * 32u + rr) * 8u + t];").unwrap();
    writeln!(s, "    y[t * {yst}u + rowt + r] = a;").unwrap();
    s += "  }\n";
    if tk {
        s += &tk_epilogue(c);
    }
    s += "}\n";
    s
}

/// k_topk (hcmoe.rs, 1 TG x 512) emulated on nt threads: virtual thread v = tid + nt j sits in virtual simdgroup
/// j nt / 32 + sg at the same lane, so every simd_max / simd_sum sees the same 32 operands and the 16 partials are
/// combined in the same order (bitwise k_topk); the selection is the same total order (value desc, index asc)
fn tk_epilogue(c: &M8) -> String {
    let nrt = tk_tgs(c).expect("k_topk fusion: unsupported configuration");
    let (nt, mt, yst) = (c.threads(), c.mt, c.yst);
    let (nsgt, j) = (nt / 32, 512 / nt);
    let vpl = tk_ne().div_ceil(nt);
    let mut s = String::new();
    writeln!(s, "  if (tg >= {nrt}u) return;").unwrap();
    s += "  threadgroup uint is_last[1];\n  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";
    s += "  if (tid == 0u) {\n    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n";
    writeln!(s, "    uint done = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) + 1u;\n    is_last[0] = (done == {nrt}u) ? 1u : 0u;").unwrap();
    s += "    if (is_last[0] != 0u) { atomic_store_explicit(ctr, 0u, memory_order_relaxed); atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }\n  }\n";
    s += "  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n  if (is_last[0] == 0u) return;\n";
    writeln!(
        s,
        "  threadgroup float p[TK_NE], rv[16], cv[{}]; threadgroup uint ci[{}], sel[TK_K];",
        nsgt * TK_K,
        nsgt * TK_K
    )
    .unwrap();
    writeln!(s, "  for (uint t = 0u; t < {mt}u; t++) {{").unwrap();
    writeln!(
        s,
        "    device const float* g = y + t * {yst}u;\n    float v[{j}], e[{j}];"
    )
    .unwrap();
    writeln!(s, "    for (uint j = 0u; j < {j}u; j++) {{ const uint i = tid + j * {nt}u; v[j] = (i < TK_NE) ? g[i] : -INFINITY; }}").unwrap();
    writeln!(s, "    for (uint j = 0u; j < {j}u; j++) {{ float m = simd_max(v[j]); if (lane == 0u) rv[j * {nsgt}u + sg] = m; }}").unwrap();
    s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += "    float m = rv[0]; for (uint k = 1u; k < 16u; k++) m = max(m, rv[k]);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    writeln!(s, "    for (uint j = 0u; j < {j}u; j++) {{ const uint i = tid + j * {nt}u; e[j] = (i < TK_NE) ? exp(v[j] - m) : 0.0f; float z = simd_sum(e[j]); if (lane == 0u) rv[j * {nsgt}u + sg] = z; }}").unwrap();
    s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += "    float z = 0.0f; for (uint k = 0u; k < 16u; k++) z += rv[k];\n";
    writeln!(s, "    for (uint j = 0u; j < {j}u; j++) {{ const uint i = tid + j * {nt}u; if (i < TK_NE) p[i] = e[j] / z; }}").unwrap();
    s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    writeln!(
        s,
        "    tk_sel<{nsgt}, {vpl}>(p, cv, ci, sel, tid, lane, sg);"
    )
    .unwrap();
    s +=
        "    if (tid == 0u) { float sm = 0.0f; for (uint k = 0u; k < TK_K; k++) sm += p[sel[k]];\n";
    s += "      for (uint k = 0u; k < TK_K; k++) { eid[t * TK_K + k] = sel[k]; ew[t * TK_K + k] = p[sel[k]] / sm; } }\n";
    s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n";
    s
}

/// MMA16 (Radar R49 k_mma16 generalised to the M8 configurations): 8 < mt <= 16 tokens = 2 column tiles over the same
/// W / A fragments (one weight pass), rt 8-row tiles per simdgroup. Per column the arithmetic is kernel_x's: the same
/// XG sums, the same Q order (cc, then j per row tile), the same C fma, the same nsg split and reduction order, so
/// token t of an M16 dispatch == token t mod 8 of the <= 8-column chunk bit for bit. red is reused for the two halves.
fn kernel16(c: &M8) -> String {
    let (k, n, nsg, rb, mt, xst, yst, rt) = (c.k, c.n, c.nsg, c.rb, c.mt, c.xst, c.yst, c.rt);
    assert!(mt > 8 && mt <= 16);
    let (nc, ng, nt, rows) = (k / 32, k / 64, c.threads(), 8 * rt);
    let tpb = n / (rows * rb);
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint2* W [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]],", c.name()).unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint sl = tg / {tpb}u, rbi = sg / {nsg}u, sgl = sg - rbi * {nsg}u, rowt = (tg - sl * {tpb}u) * {}u, row0 = rowt + rbi * {rows}u, t0 = row0 >> 3;", rows * rb).unwrap();
    writeln!(
        s,
        "  W += sl * {}u; sb += sl * {}u; x += sl * {}u; y += sl * {}u;",
        n * k / 8,
        n * (k / 64),
        c.ml * xst,
        c.ml * yst
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float XG[{}];\n  threadgroup float red[{}];",
        mt * ng,
        nsg * rb * rows * 8
    )
    .unwrap();
    writeln!(s, "  for (uint i = tid; i < {}u; i += {nt}u) {{", mt * ng).unwrap();
    writeln!(s, "    const uint t = i / {ng}u, g = i - t * {ng}u; device const float4* xp = (device const float4*)(x + t * {xst}u + g * 64u);").unwrap();
    s += "    float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));\n";
    s += "    a += ((xp[8] + xp[9]) + (xp[10] + xp[11])) + ((xp[12] + xp[13]) + (xp[14] + xp[15]));\n";
    s += "    XG[i] = (a.x + a.y) + (a.z + a.w);\n  }\n";
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += "  const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;\n";
    let cs: Vec<String> = (0..2)
        .flat_map(|h| (0..rt).map(move |i| format!("C{h}{i}")))
        .collect();
    writeln!(
        s,
        "  simdgroup_float8x8 {} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), {};",
        cs[0],
        cs[1..]
            .iter()
            .map(|v| format!("{v} = {}", cs[0]))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .unwrap();
    for h in 0..2 {
        let o = 8 * h;
        writeln!(
            s,
            "  const bool v{h}0 = fn + {o}u < {mt}u, v{h}1 = fn + {}u < {mt}u;",
            o + 1
        )
        .unwrap();
        writeln!(s, "  device const float* x{h}0 = x + min(fn + {o}u, {}u) * {xst}u + fm; device const float* x{h}1 = x + min(fn + {}u, {}u) * {xst}u + fm;", mt - 1, o + 1, mt - 1).unwrap();
    }
    writeln!(s, "  for (uint g = sgl; g < {ng}u; g += {nsg}u) {{").unwrap();
    let qs: Vec<String> = (0..2)
        .flat_map(|h| (0..rt).map(move |i| format!("Q{h}{i}")))
        .collect();
    writeln!(
        s,
        "    simdgroup_float8x8 {} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), {};",
        qs[0],
        qs[1..]
            .iter()
            .map(|v| format!("{v} = {}", qs[0]))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .unwrap();
    s += "    for (uint cc = 0u; cc < 2u; cc++) {\n      const uint c = g * 2u + cc;\n";
    for i in 0..rt {
        writeln!(
            s,
            "      const uint2 w{i} = W[((t0 + {i}u) * {nc}u + c) * 32u + lane];"
        )
        .unwrap();
    }
    for h in 0..2 {
        for j in 0..4 {
            writeln!(s, "      simdgroup_float8x8 B{h}{j}; B{h}{j}.thread_elements()[0] = v{h}0 ? x{h}0[c * 32u + {}u] : 0.0f; B{h}{j}.thread_elements()[1] = v{h}1 ? x{h}1[c * 32u + {}u] : 0.0f;", 8 * j, 8 * j).unwrap();
        }
    }
    for i in 0..rt {
        writeln!(s, "      {{ const float4 lo = float4(as_type<uchar4>(w{i}.x)), hi = float4(as_type<uchar4>(w{i}.y)); simdgroup_float8x8 A;").unwrap();
        for (j, (v, a, b)) in [
            ("lo", "x", "y"),
            ("lo", "z", "w"),
            ("hi", "x", "y"),
            ("hi", "z", "w"),
        ]
        .iter()
        .enumerate()
        {
            writeln!(s, "        A.thread_elements()[0] = {v}.{a}; A.thread_elements()[1] = {v}.{b}; simdgroup_multiply_accumulate(Q0{i}, A, B0{j}, Q0{i}); simdgroup_multiply_accumulate(Q1{i}, A, B1{j}, Q1{i});").unwrap();
        }
        s += "      }\n";
    }
    s += "    }\n";
    for h in 0..2 {
        let o = 8 * h;
        writeln!(s, "    const float xg{h}0 = v{h}0 ? XG[(fn + {o}u) * {ng}u + g] : 0.0f, xg{h}1 = v{h}1 ? XG[(fn + {}u) * {ng}u + g] : 0.0f;", o + 1).unwrap();
    }
    for i in 0..rt {
        writeln!(s, "    {{ const uint sbv = sb[(row0 + {}u + fm) * {ng}u + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);", 8 * i).unwrap();
        for h in 0..2 {
            writeln!(s, "      C{h}{i}.thread_elements()[0] = fma(sc, Q{h}{i}.thread_elements()[0], fma(bi, xg{h}0, C{h}{i}.thread_elements()[0]));").unwrap();
            writeln!(s, "      C{h}{i}.thread_elements()[1] = fma(sc, Q{h}{i}.thread_elements()[1], fma(bi, xg{h}1, C{h}{i}.thread_elements()[1]));").unwrap();
        }
        s += "    }\n";
    }
    s += "  }\n";
    for h in 0..2 {
        let mc = (mt - 8 * h).min(8);
        if h > 0 {
            s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
        for i in 0..rt {
            writeln!(s, "  red[(sg * {rows}u + {}u + fm) * 8u + fn] = C{h}{i}.thread_elements()[0]; red[(sg * {rows}u + {}u + fm) * 8u + fn + 1u] = C{h}{i}.thread_elements()[1];", 8 * i, 8 * i).unwrap();
        }
        s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        writeln!(
            s,
            "  for (uint e = tid; e < {}u; e += {nt}u) {{",
            rows * rb * mc
        )
        .unwrap();
        writeln!(s, "    const uint t = e / {}u, r = e - t * {}u, rbe = r / {rows}u, rr = r - rbe * {rows}u;", rows * rb, rows * rb).unwrap();
        writeln!(s, "    float a = 0.0f; for (uint q = 0u; q < {nsg}u; q++) a += red[((rbe * {nsg}u + q) * {rows}u + rr) * 8u + t];").unwrap();
        writeln!(s, "    y[(t + {}u) * {yst}u + rowt + r] = a;", 8 * h).unwrap();
        s += "  }\n";
    }
    s += "}\n";
    s
}

mod bench;
pub use bench::{bench, chk16};
