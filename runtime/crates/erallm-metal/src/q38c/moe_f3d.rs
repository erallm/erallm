//! Q38_MOE_F3D (R58 follow-up, factory/bench_e8 run_moe.log): hybrid FRT3 routed experts for the M-token MTP verify step.
//! A 1-TG plan groups the M x 10 (token, slot) pairs by expert. Experts hit by one token keep the LUT kernels (egu_f3 / edn_f3,
//! the shared-T inner loop, skipping the slots handed off); experts hit by c >= 2 tokens run once in a register-dequant kernel
//! (FRT3 planes -> uchar4 codes -> float4 - 3.5, c-token dot), weights read and decoded once for all c tokens.
//! Outputs land in the same fp / pd slots, so k_frsum_act_m and the moe_write are unchanged. Not bitwise == the LUT path
//! (fp32 order, like Q38_BPM=m); M = 1 never uses it.
use std::fmt::Write;
const D: usize = 2560;
const INTER: usize = 640;
const N_EGU: usize = 2 * INTER;
const N_EDN: usize = D;
/// plan block (u32): [0] U = experts run by f3d (c >= cmin), UE [64] expert ids, UM [64] token masks, US [64][8] slot per
/// token, UT [64][8] the tokens in order, UC [64] c, SK [60] per (token, slot) handed-off flags, IA [6] indirect egu / edn grids
pub const UMAX: usize = 64;
pub const UE: usize = 1;
pub const UM: usize = UE + UMAX;
pub const US: usize = UM + UMAX;
pub const UT: usize = US + 8 * UMAX;
pub const UC: usize = UT + 8 * UMAX;
pub const SK: usize = UC + UMAX;
pub const IA: usize = SK + 80;
pub const FD_U32: usize = IA + 8;

/// Q38_MOE_F3D=1 (opt-in, default off = the bitwise LUT path): the hybrid for M >= Q38_MOE_F3D_MIN (default 3) FRT3 layers.
/// Falsified in-model (v2 kprof, Q38_F3D_STAT): consecutive tokens share few experts (M = 6: U ~34 distinct of 60 pairs,
/// mean c 1.76; M = 3: U ~20 of 30) and f3d costs ~1.5x LUT per (token, expert) at c = 1, so M = 6 MoE 8947 us (LUT) vs
/// 10829 (c >= 2 hybrid: the LUT kernels keep their per-token rotation / table cost) vs 9922 (Q38_MOE_F3D_C=1, all f3d)
pub fn on(mt: usize) -> bool {
    static C: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    let (on, mn) = *C.get_or_init(|| {
        (
            std::env::var("Q38_MOE_F3D")
                .map(|v| v == "1")
                .unwrap_or(false),
            std::env::var("Q38_MOE_F3D_MIN")
                .map(|v| v.parse().unwrap())
                .unwrap_or(3),
        )
    });
    on && mt >= mn.max(2) && mt <= crate::eng::MMAX
}
/// Q38_MOE_F3D_C (default 2): experts hit by >= c tokens go to f3d; 1 = every expert (no LUT dispatches)
pub fn cmin() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("Q38_MOE_F3D_C")
            .map(|v| v.parse().unwrap())
            .unwrap_or(2)
    })
}

/// sign x FWHT-128 of the TG's KB inputs at `x` (sign at `g`) into threadgroup `dst`, scaled by 1/sqrt(128) (the LUT's
/// half-sum tables carry the same factor)
fn emit_rot(s: &mut String, kb: usize, nt: usize, x: &str, g: &str, dst: &str) {
    let nsg = nt / 32;
    writeln!(
        s,
        "    for (uint b0 = sg * 128u; b0 < {kb}u; b0 += {}u) {{",
        nsg * 128
    )
    .unwrap();
    writeln!(s, "      const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)({x} + e0) * *(device const float4*)({g} + e0);").unwrap();
    s.push_str("      v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n");
    let mut m = 1;
    while 4 * m < 128 {
        writeln!(s, "      {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
        m *= 2;
    }
    writeln!(
        s,
        "      *(threadgroup float4*)({dst} + e0) = v * {:.9e}f; }}",
        1.0 / 128f64.sqrt()
    )
    .unwrap();
}

/// C-token register-dequant dot over the TG's chunks (P_e, d_e, NCT, NE_ROW, c_base, xs [C][kb] in scope)
fn emit_dot(s: &mut String, c: usize, ncb: usize, sgk: usize, kb: usize) {
    for t in 0..c {
        writeln!(s, "  float a{t} = 0.0f;").unwrap();
    }
    writeln!(
        s,
        "  for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = c_base + cl;"
    )
    .unwrap();
    s.push_str("    const uint p0 = P_e[cg * NE_ROW + row], p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row];\n");
    s.push_str("    const float sc = 36.0f * float(d_e[(cg >> 2) * NE_ROW + row]);\n");
    for t in 0..c {
        writeln!(s, "    float d{t} = 0.0f; threadgroup const float4* x{t} = (threadgroup const float4*)(xs + {}u + cl * 32u);", t * kb).unwrap();
    }
    s.push_str("    for (uint g = 0; g < 8u; g++) { const uint sh = 4u * g;\n");
    s.push_str("      const uint c3 = (((p0 >> sh) & 15u) * 0x204081u & 0x01010101u) | ((((p1 >> sh) & 15u) * 0x204081u & 0x01010101u) << 1) | ((((p2 >> sh) & 15u) * 0x204081u & 0x01010101u) << 2);\n");
    s.push_str("      const float4 w = float4(as_type<uchar4>(c3)) - 3.5f;\n");
    for t in 0..c {
        writeln!(s, "      d{t} += dot(w, x{t}[g]);").unwrap();
    }
    s.push_str("    }\n");
    for t in 0..c {
        writeln!(s, "    a{t} = fma(sc, d{t}, a{t});").unwrap();
    }
    s.push_str("  }\n");
}

/// one c-specialized block: rotate the c tokens' inputs, dot, reduce, store (xin(t) / yout(t, slot) index expressions)
fn emit_block(
    s: &mut String,
    c: usize,
    kb: usize,
    nt: usize,
    sgk: usize,
    xin: &dyn Fn(&str) -> String,
    g: &str,
    yout: &dyn Fn(&str, &str) -> String,
) {
    writeln!(s, "  if (cc == {c}u) {{").unwrap();
    for i in 0..c {
        writeln!(s, "  const uint tk{i} = fd[{UT}u + u * 8u + {i}u];").unwrap();
        emit_rot(
            s,
            kb,
            nt,
            &xin(&format!("tk{i}")),
            g,
            &format!("(xs + {}u)", i * kb),
        );
    }
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    emit_dot(s, c, kb / 32, sgk, kb);
    for i in 0..c {
        writeln!(s, "  red[{}u + sg * 32u + lane] = a{i};", i * nt).unwrap();
    }
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (sgl == 0) {\n");
    for i in 0..c {
        writeln!(s, "    {{ float q = 0.0f; for (uint k = 0; k < {sgk}u; k++) q += red[{}u + (rgi * {sgk}u + k) * 32u + lane]; {} = q; }}", i * nt, yout(&format!("tk{i}"), &format!("fd[{US}u + u * 8u + tk{i}]"))).unwrap();
    }
    s.push_str("  }\n  return; }\n");
}

pub fn egu_name(mt: usize) -> String {
    format!("k_egu_f3d_m{mt}")
}
pub fn edn_name(mt: usize) -> String {
    format!("k_edn_f3d_m{mt}")
}

/// egu (buffers: P, D3, x [mt][2560], fp [mt][EGU_PART], fd, sgn [2560]); grid fd[IA..] = U x KS x RT
fn gen_egu(mt: usize) -> String {
    let c = crate::moe_frt::egu_f3_cfg();
    let (kb, nt, rt_n) = (c.kb, c.threads(), N_EGU / (32 * c.rg));
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* fd [[buffer(4)]], device const float* sgn [[buffer(5)]],", egu_name(mt)).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(s, "  const uint RT = {rt_n}u, KS = {}u, u = tg / (KS * RT), rem = tg - u * (KS * RT), sl = rem / RT, rt = rem - sl * RT;", c.ks).unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EGU}u, NCT = {}u, NGT = {}u;",
        D / 32,
        D / 128
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float xs[{}]; threadgroup float red[{}];",
        mt * kb,
        mt * nt
    )
    .unwrap();
    writeln!(s, "  const uint k_base = sl * {kb}u, c_base = k_base >> 5, cc = fd[{UC}u + u]; const ulong ex_ = (ulong)fd[{UE}u + u];").unwrap();
    s.push_str("  device const uint* P_e = P + ex_ * (3u * NCT * NE_ROW); device const half* d_e = D3 + ex_ * (NGT * NE_ROW);\n");
    let ep = crate::moe_bpu::EGU_PART;
    for cn in cmin()..=mt {
        emit_block(
            &mut s,
            cn,
            kb,
            nt,
            c.sgk,
            &|t| format!("x0 + {t} * {D}u + k_base"),
            "sgn + k_base",
            &|t, sl| format!("y0[{t} * {ep}u + (sl * 10u + {sl}) * NE_ROW + row]"),
        );
    }
    s.push_str("}\n");
    s
}

/// edn (buffers: P, D3, act [mt][10][640], pd [mt][11][2560], fd, sgn [640]); grid fd[IA + 3..] = U x RT
fn gen_edn(mt: usize) -> String {
    let c = crate::moe_frt::edn_f3_cfg();
    let (kb, nt, rt_n) = (c.kb, c.threads(), N_EDN / (32 * c.rg));
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* fd [[buffer(4)]], device const float* sgn [[buffer(5)]],", edn_name(mt)).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(
        s,
        "  const uint RT = {rt_n}u, u = tg / RT, rt = tg - u * RT;"
    )
    .unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EDN}u, NCT = {}u, NGT = {}u, c_base = 0u;",
        INTER / 32,
        INTER / 128
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float xs[{}]; threadgroup float red[{}];",
        mt * kb,
        mt * nt
    )
    .unwrap();
    writeln!(
        s,
        "  const uint cc = fd[{UC}u + u]; const ulong ex_ = (ulong)fd[{UE}u + u];"
    )
    .unwrap();
    s.push_str("  device const uint* P_e = P + ex_ * (3u * NCT * NE_ROW); device const half* d_e = D3 + ex_ * (NGT * NE_ROW);\n");
    for cn in cmin()..=mt {
        emit_block(
            &mut s,
            cn,
            kb,
            nt,
            c.sgk,
            &|t| format!("x0 + ({t} * 10u + fd[{US}u + u * 8u + {t}]) * {INTER}u"),
            "sgn",
            &|t, sl| format!("y0[{t} * {}u + {sl} * NE_ROW + row]", 11 * N_EDN),
        );
    }
    s.push_str("}\n");
    s
}

/// the LUT kernels with a per-slot skip (buffer 6: fd + SK + 10 t): the slots of c >= 2 experts are left to the f3d kernels
fn gen_lut_skip() -> String {
    let (gc, dc) = (crate::moe_frt::egu_f3_cfg(), crate::moe_frt::edn_f3_cfg());
    let (gn, dn) = (
        crate::moe_frt::egu_f3_name(&gc),
        crate::moe_frt::edn_f3_name(&dc),
    );
    let rep = |k: String, a: &str, b: &str| {
        assert_eq!(k.matches(a).count(), 1, "f3d skip: {a}");
        k.replace(a, b)
    };
    let g = crate::moe_frt::gen_egu_f3(&gc);
    let g = rep(
        g,
        &format!("kernel void {gn}("),
        &format!("kernel void {gn}_sk("),
    );
    let g = rep(
        g,
        "device const float* sgn [[buffer(5)]],",
        "device const float* sgn [[buffer(5)]], device const uint* skp [[buffer(6)]],",
    );
    let g = rep(
        g,
        "const ulong ex_ = (ulong)eid[slot];",
        "const ulong ex_ = (ulong)eid[slot];\n    if (skp[slot] != 0u) continue;",
    );
    let d = crate::moe_frt::gen_edn_f3(&dc);
    let d = rep(
        d,
        &format!("kernel void {dn}("),
        &format!("kernel void {dn}_sk("),
    );
    let d = rep(
        d,
        "device const float* sgn [[buffer(5)]],",
        "device const float* sgn [[buffer(5)]], device const uint* skp [[buffer(6)]],",
    );
    let d = rep(
        d,
        "const ulong ex = (ulong)eid[slot];",
        "const ulong ex = (ulong)eid[slot];\n  if (skp[slot] != 0u) return;",
    );
    g + &d
}
pub fn egu_sk_name() -> String {
    format!(
        "{}_sk",
        crate::moe_frt::egu_f3_name(&crate::moe_frt::egu_f3_cfg())
    )
}
pub fn edn_sk_name() -> String {
    format!(
        "{}_sk",
        crate::moe_frt::edn_f3_name(&crate::moe_frt::edn_f3_cfg())
    )
}

/// plan (1 TG x 64): eid [mt][10] -> fd (the c >= cmin experts in first-occurrence order, SK flags, indirect grids)
fn gen_plan() -> String {
    let (gc, dc) = (crate::moe_frt::egu_f3_cfg(), crate::moe_frt::edn_f3_cfg());
    let (ge, de) = (gc.ks * (N_EGU / (32 * gc.rg)), N_EDN / (32 * dc.rg));
    let cm = cmin();
    format!(
        r#"kernel void k_f3d_plan(device const uint* eid [[buffer(0)]], device uint* fd [[buffer(1)]], constant uint& mt [[buffer(2)]], uint j [[thread_index_in_threadgroup]]) {{
  threadgroup uint le[64]; threadgroup uint lead[64];
  const uint np = mt * 10u;
  le[j] = j < np ? eid[j] : 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ex = le[j];
  uint c = 0u, first = j;
  if (j < np) {{ for (uint i = 0; i < np; i++) if (le[i] == ex) {{ c++; first = min(first, i); }} }}
  lead[j] = (j < np && first == j && c >= {cm}u) ? 1u : 0u;
  if (j < np) fd[{SK}u + j] = c >= {cm}u ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lead[j] != 0u) {{
    uint r = 0u; for (uint i = 0; i < j; i++) r += lead[i];
    uint mask = 0u, n = 0u;
    for (uint i = j; i < np; i++) if (le[i] == ex) {{ const uint t = i / 10u; mask |= 1u << t; fd[{US}u + r * 8u + t] = i - t * 10u; fd[{UT}u + r * 8u + n] = t; n++; }}
    fd[{UE}u + r] = ex; fd[{UM}u + r] = mask; fd[{UC}u + r] = n;
  }}
  if (j == 0u) {{ uint u = 0u; for (uint i = 0; i < np; i++) u += lead[i]; u = min(u, {UMAX}u); fd[0] = u;
    fd[{IA}u] = u * {ge}u; fd[{IA}u + 1u] = 1u; fd[{IA}u + 2u] = 1u; fd[{IA}u + 3u] = u * {de}u; fd[{IA}u + 4u] = 1u; fd[{IA}u + 5u] = 1u; }}
}}
"#
    )
}

pub fn msl() -> String {
    let mut s = gen_plan() + &gen_lut_skip();
    for mt in 2..=crate::eng::MMAX {
        s += &gen_egu(mt);
        s += &gen_edn(mt);
    }
    s
}
pub fn names() -> Vec<String> {
    let mut v = vec!["k_f3d_plan".to_string(), egu_sk_name(), edn_sk_name()];
    for mt in 2..=crate::eng::MMAX {
        v.push(egu_name(mt));
        v.push(edn_name(mt));
    }
    v
}
