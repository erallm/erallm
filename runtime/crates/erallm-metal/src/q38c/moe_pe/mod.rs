//! R78 per-expert mixed {E8P3 v3, E8P4, E8P5} routed experts: one fused direct-dispatch egu / edn pair per scale format
//! (FP16 .sc | UE4M4 1-byte .sc8), the packing contract, the Q38_MOE_PE loader and q38c moe3chk Q38_MOE3_PE (Gate-0 / Gate-1).
//!
//! Packing contract (per layer, per projection; egu = per expert [gate | up] rows N = 1280, K = 2560; edn N = 2560, K = 640):
//!   P   u32: expert e at word p_off[e], F3::of_planes(fmt[e]).rows(K / 32) rows x N words, the single-format layout of that
//!            format (plane b, chunk c: P_e[(b * K/32 + c) * N + row]); p_off[e] = sum of the earlier experts' words
//!   SC  f16 (.sc) or u8 (UE4M4 .sc8) [E][K / 128][N]: expert e at element sc_off[e] = e * (K / 128) * N
//!   EM  uint4 [1 + E]: EM[0] = (eb_gate, eb_up, 0, 0) (edn: (eb_down, eb_down, 0, 0)), EM[1 + e] = (fmt[e], p_off[e], sc_off[e], 0)
//!   UE4M4: b == 0 -> 0, else half bits (b << 6) + (eb << 10) (4 exponent + 4 mantissa bits, per-tensor exponent bias eb)
//! Kernel: one prologue (Had128 rotation, half-sum tables T, xq2 = (S8 / 2 - x7, x7) and xq = S8 / 2 per 8-block, xs32 = S32
//! per chunk, all unnormalised), then per expert slot a TG-uniform branch on fmt into the v3 / Zn(4) / Zn(5) loop. Every format
//! needs -1/4 S8' per block on top of sum_b 2^b T[nib_b] (T = signed half sums). Q38_PE_FOLD=f (default 5): T carries the Zn(f)
//! fold (-S4' / (4 (2^f - 1)) per entry, the single-format E8P5 tables bit for bit), the other formats add their deficit
//! c_np S32' per chunk; 0: T unfolded, every format adds -S32' / 4. Q38_PE_XQ=0: Zn's 1/2 S8 = xq2.x + xq2.y (no xq table; R78
//! Gate-1: +30-45 % on E8P4 / E8P5)
use crate::moe_frt::{EdnCfg, EguCfg, F3};
use std::fmt::Write;

const D: usize = 2560;
const INTER: usize = 640;
const TOPK: usize = 10;
const N_EGU: usize = 2 * INTER;
const N_EDN: usize = D;

fn xq_sep() -> bool {
    std::env::var("Q38_PE_XQ").map(|v| v != "0").unwrap_or(true)
}
/// Q38_PE_FOLD: the Zn plane count folded into T (0 = none)
/// T fold Zn(f) (3 = the E8P v3 K2 -1/28 fold, bitwise the single-format v3 table); per projection: Q38_PE_FOLD_EGU / Q38_PE_FOLD_EDN
/// override Q38_PE_FOLD (default 5) for the kernel being generated (EDN_GEN)
pub(crate) fn pe_fold_of(edn: bool) -> usize {
    let v = std::env::var(if edn {
        "Q38_PE_FOLD_EDN"
    } else {
        "Q38_PE_FOLD_EGU"
    })
    .or_else(|_| std::env::var("Q38_PE_FOLD"));
    let f = v.map(|v| v.parse().unwrap()).unwrap_or(5);
    assert!(matches!(f, 0 | 3 | 4 | 5), "Q38_PE_FOLD={f}: 0 | 3 | 4 | 5");
    f
}
thread_local! { static EDN_GEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn pe_fold() -> usize {
    pe_fold_of(EDN_GEN.with(|c| c.get()))
}
/// R80 kernel variants: nz8 = branchless UE4M4 decode (no b == 0 -> 0 select; the loader asserts the packed .sc8 has no 0 byte),
/// z3 = format 3 runs the Zn(3) body (unified E8P3 Zn export; no v3 K2 correction, no xq2 table when Q38_PE_XQ is on).
/// Engine: Q38_PE_NZ8=1 (UE4M4 only), Q38_PE_Z3=1 (timing only until Zn E8P3 exports exist: v3 data decodes wrong)
#[derive(Clone, Copy, Default, PartialEq)]
pub struct PeVar {
    pub nz8: bool,
    pub z3: bool,
}
impl PeVar {
    pub fn env() -> PeVar {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| v != "0");
        PeVar {
            nz8: on("Q38_PE_NZ8") && pe_sc8(),
            z3: on("Q38_PE_Z3"),
        }
    }
    fn sfx(self, sc8: bool) -> String {
        format!(
            "{}{}",
            if self.nz8 && sc8 { "n" } else { "" },
            if self.z3 { "z" } else { "" }
        )
    }
}
thread_local! { static VAR_GEN: std::cell::Cell<PeVar> = const { std::cell::Cell::new(PeVar { nz8: false, z3: false }) }; }
fn var() -> PeVar {
    VAR_GEN.with(|c| c.get())
}
/// the chunk coefficient of format np (sum of xs over the chunk, unnormalised) under fold f: the -1/4 S32' not in T
fn xc_coef(np: usize) -> f64 {
    let f = pe_fold();
    let w = (1usize << np) as f64 - 1.0;
    let r = if f == 0 {
        0.0
    } else {
        w / ((1usize << f) as f64 - 1.0)
    };
    -0.25 * (1.0 - r) / 128f64.sqrt()
}
pub fn egu_pe_name_v(c: &EguCfg, sc8: bool, v: PeVar) -> String {
    format!(
        "{}_pe{}{}",
        crate::moe_frt::egu_f3_name(c),
        if sc8 { 8 } else { 16 },
        v.sfx(sc8)
    )
}
pub fn edn_pe_name_v(c: &EdnCfg, sc8: bool, v: PeVar) -> String {
    format!(
        "{}_pe{}{}",
        crate::moe_frt::edn_f3_name(c),
        if sc8 { 8 } else { 16 },
        v.sfx(sc8)
    )
}
pub fn egu_pe_name(c: &EguCfg, sc8: bool) -> String {
    egu_pe_name_v(c, sc8, PeVar::env())
}
pub fn edn_pe_name(c: &EdnCfg, sc8: bool) -> String {
    edn_pe_name_v(c, sc8, PeVar::env())
}

/// prologue: x * sgn -> Had128 (unnormalised, the moe_frt::emit_rot_tables rotation) -> xs; T (Q38_PE_FOLD), xq2, xq, xc = S32; one barrier
fn emit_pro(s: &mut String, kb: usize, nt: usize, x: &str, g: &str) {
    assert!(kb % 128 == 0 && nt % 32 == 0);
    let nsg = nt / 32;
    writeln!(
        s,
        "  for (uint b0 = sg * 128u; b0 < {kb}u; b0 += {}u) {{",
        nsg * 128
    )
    .unwrap();
    writeln!(s, "    const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)({x} + e0) * *(device const float4*)({g} + e0);").unwrap();
    s.push_str("    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n");
    let mut m = 1;
    while 4 * m < 128 {
        writeln!(s, "    {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
        m *= 2;
    }
    s.push_str("    *(threadgroup float4*)(xs + e0) = v; }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    let half = format!("{:.9e}f", 0.5 / 128f64.sqrt());
    writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ const uint m = e & 15u; threadgroup const float* xp = xs + 4u * (e >> 4);", kb * 4).unwrap();
    let sgn = format!("{half} * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]))");
    match pe_fold() {
        0 => writeln!(s, "    T[e] = {sgn}; }}").unwrap(),
        // the moe_frt::emit_rot_tables Zn expression (bitwise the single-format table)
        f => writeln!(
            s,
            "    T[e] = fma({:.9e}f, (xp[0] + xp[1]) + (xp[2] + xp[3]), {sgn}); }}",
            -1.0 / (4.0 * ((1usize << f) - 1) as f64) / 128f64.sqrt()
        )
        .unwrap(),
    }
    if !no_xq2() {
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 8u * e; float q = 0.0f; for (uint j = 0; j < 8u; j++) q += xp[j]; xq2[e] = float2(fma(0.5f, q, -xp[7]), xp[7]);{} }}",
            kb / 8, if xq_sep() { " xq[e] = 0.5f * (((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7])));" } else { "" }).unwrap();
    } else {
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 8u * e; xq[e] = 0.5f * (((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]))); }}", kb / 8).unwrap();
    }
    writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float4* xp = (threadgroup const float4*)(xs + 32u * e); float4 a = (xp[0] + xp[1]) + (xp[2] + xp[3]), b = (xp[4] + xp[5]) + (xp[6] + xp[7]); a += b; xc[e] = (a.x + a.y) + (a.z + a.w); }}", kb / 32).unwrap();
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}
/// z3 with the separate xq table: no format reads xq2
fn no_xq2() -> bool {
    var().z3 && xq_sep()
}
fn tg_decl(kb: usize, nt: usize) -> String {
    let ex = format!(
        "{} threadgroup float xc[{}];",
        if no_xq2() {
            String::new()
        } else {
            format!(" threadgroup float2 xq2[{}];", kb / 8)
        },
        kb / 32
    );
    format!(
        "threadgroup float T[{}]; threadgroup float xs[{kb}]; threadgroup float red[{nt}];{ex}{}",
        kb * 4,
        if xq_sep() {
            format!(" threadgroup float xq[{}];", kb / 8)
        } else {
            String::new()
        }
    )
}
/// the scale of chunk cg (d_e, NE_ROW, row in scope; sc8: eb10 = eb << 10)
fn sc_expr(sc8: bool) -> &'static str {
    if sc8 && var().nz8 {
        "      const float sc = float(as_type<half>(ushort((uint(d_e[(cg >> 2) * NE_ROW + row]) << 6) + eb10)));\n"
    } else if sc8 {
        "      const uint sb = uint(d_e[(cg >> 2) * NE_ROW + row]); const float sc = sb ? float(as_type<half>(ushort((sb << 6) + eb10))) : 0.0f;\n"
    } else {
        "      const float sc = float(d_e[(cg >> 2) * NE_ROW + row]);\n"
    }
}
/// one expert's rows over the TG's chunks in format np (3 = E8P v3 K2 correction, 4 / 5 = Zn): acc += sc (xc + sum_b 2^b T[nib_b] + corr / sqrt 128)
/// Q38_PE_UNR=1 (probe; R78: 4-6x slower): the chunk loop written out (ncb / sgk iterations), else a loop (as the single-format kernels)
fn pe_unr() -> bool {
    std::env::var("Q38_PE_UNR").is_ok_and(|v| v != "0")
}
fn emit_dot(s: &mut String, ncb: usize, sgk: usize, acc: &str, np: usize, sc8: bool) {
    if pe_unr() {
        assert!(ncb % sgk == 0);
        for j in 0..ncb / sgk {
            writeln!(s, "    {{ const uint cl = sgl + {}u;", j * sgk).unwrap();
            emit_dot_body(s, acc, np, sc8);
        }
    } else {
        writeln!(s, "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{").unwrap();
        emit_dot_body(s, acc, np, sc8);
    }
}
fn emit_dot_body(s: &mut String, acc: &str, np: usize, sc8: bool) {
    s.push_str("      const uint cg = c_base + cl;\n");
    s.push_str("      const uint p0 = P_e[cg * NE_ROW + row], p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row]");
    if np >= 4 {
        s.push_str(", p3 = P_e[(3u * NCT + cg) * NE_ROW + row]");
    }
    if np == 5 {
        s.push_str(", p4 = P_e[(4u * NCT + cg) * NE_ROW + row]");
    }
    s.push_str(";\n");
    s.push_str(sc_expr(sc8));
    let c = xc_coef(np);
    if c == 0.0 {
        s.push_str("      float d = 0.0f;");
    } else {
        write!(s, "      float d = {c:.9e}f * xc[cl];").unwrap();
    }
    s.push_str(" threadgroup const uchar* tb = (threadgroup const uchar*)(T + cl * 128u);\n");
    for g in 0..8 {
        let bo = |p: &str| match g {
            0 => format!("(({p} << 2u) & 60u)"),
            _ => format!("(({p} >> {}u) & 60u)", 4 * g - 2),
        };
        let ld = |p: &str| {
            format!(
                "*(threadgroup const float*)(tb + ({}u + {}))",
                64 * g,
                bo(p)
            )
        };
        match np {
            5 => writeln!(
                s,
                "      d += fma(16.0f, {}, fma(8.0f, {}, fma(4.0f, {}, fma(2.0f, {}, {}))));",
                ld("p4"),
                ld("p3"),
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap(),
            4 => writeln!(
                s,
                "      d += fma(8.0f, {}, fma(4.0f, {}, fma(2.0f, {}, {})));",
                ld("p3"),
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap(),
            _ => writeln!(
                s,
                "      d += fma(4.0f, {}, fma(2.0f, {}, {}));",
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap(),
        }
    }
    if np == 3 && !var().z3 {
        // v3: h (S8 / 2 - x7) + par x7 (h = plane-0 bit 8b + 7, par = parity of plane-0 bits 8b..8b + 6), as moe_frt K2
        s.push_str("      uint pv = p0 & 0x7F7F7F7Fu; pv ^= pv >> 4; pv ^= pv >> 2; pv ^= pv >> 1; float cr = 0.0f;\n");
        for b in 0..4 {
            writeln!(s, "      {{ const float2 q = xq2[cl * 4u + {b}u]; cr += ((p0 >> {}u) & 1u) ? q.x : 0.0f; cr += ((pv >> {}u) & 1u) ? q.y : 0.0f; }}", 8 * b + 7, 8 * b).unwrap();
        }
    } else {
        // Zn: + 1/2 S8 of every odd-parity block (byte parity of p0)
        s.push_str(
            "      uint pv = p0 ^ (p0 >> 4u); pv ^= pv >> 2u; pv ^= pv >> 1u; float cr = 0.0f;\n",
        );
        for b in 0..4 {
            if xq_sep() {
                writeln!(
                    s,
                    "      cr += ((pv >> {}u) & 1u) ? xq[cl * 4u + {b}u] : 0.0f;",
                    8 * b
                )
                .unwrap();
            } else {
                writeln!(s, "      {{ const float2 q = xq2[cl * 4u + {b}u]; cr += ((pv >> {}u) & 1u) ? (q.x + q.y) : 0.0f; }}", 8 * b).unwrap();
            }
        }
    }
    writeln!(s, "      d = fma({:.9e}f, cr, d);", 1.0 / 128f64.sqrt()).unwrap();
    writeln!(s, "      {acc} = fma(sc, d, {acc}); }}").unwrap();
}
fn emit_switch(s: &mut String, ncb: usize, sgk: usize, acc: &str, sc8: bool) {
    // Q38_PE_ONLY=n (timing probe; wrong output for other formats): only the n-plane body, no branch
    if let Ok(v) = std::env::var("Q38_PE_ONLY") {
        s.push_str("    {\n");
        emit_dot(s, ncb, sgk, acc, v.parse().unwrap(), sc8);
        s.push_str("    }\n");
        return;
    }
    s.push_str("    if (em.x == 3u) {\n");
    emit_dot(s, ncb, sgk, acc, 3, sc8);
    s.push_str("    } else if (em.x == 4u) {\n");
    emit_dot(s, ncb, sgk, acc, 4, sc8);
    s.push_str("    } else {\n");
    emit_dot(s, ncb, sgk, acc, 5, sc8);
    s.push_str("    }\n");
}
const TGARGS: &str = "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n";
/// fused per-expert egu (buffers: P, SC, x [2560], partials [ks][10][1280], eid [10], sgn [2560], EM): grid / partials of gen_egu_f3_as
pub fn gen_egu_pe(c: &EguCfg, sc8: bool) -> String {
    gen_egu_pe_v(c, sc8, PeVar::env())
}
pub fn gen_egu_pe_v(c: &EguCfg, sc8: bool, v: PeVar) -> String {
    EDN_GEN.with(|g| g.set(false));
    VAR_GEN.with(|g| g.set(v));
    let kk = D / c.ks;
    assert!(
        !c.u4
            && !c.dyn_p
            && kk == c.kb
            && D % c.ks == 0
            && kk % 128 == 0
            && TOPK % c.e_tg == 0
            && N_EGU % (32 * c.rg) == 0
    );
    let (ncb, nt, rt_n, eg_n) = (c.kb / 32, c.threads(), N_EGU / (32 * c.rg), TOPK / c.e_tg);
    let sct = if sc8 { "uchar" } else { "half" };
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const {sct}* SC [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]], device const float* sgn [[buffer(5)]], device const uint4* EM [[buffer(6)]],", egu_pe_name_v(c, sc8, v)).unwrap();
    s.push_str(TGARGS);
    writeln!(s, "  const uint RT = {rt_n}u, EG = {eg_n}u, sl = tg / (RT * EG), rem = tg - sl * (RT * EG), eg = rem / RT, rt = rem - eg * RT;").unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(s, "  constexpr uint NE_ROW = {N_EGU}u, NCT = {}u;", D / 32).unwrap();
    writeln!(s, "  {}", tg_decl(c.kb, nt)).unwrap();
    writeln!(s, "  const uint k_base = sl * {kk}u, c_base = k_base >> 5;").unwrap();
    if sc8 {
        writeln!(
            s,
            "  const uint eb10 = (row < {INTER}u ? EM[0].x : EM[0].y) << 10;"
        )
        .unwrap();
    }
    // the TG's slot metadata staged at kernel start (the eid -> EM latency overlaps the prologue; visible after its barriers)
    writeln!(
        s,
        "  threadgroup uint4 EMT[{}]; if (tid < {}u) EMT[tid] = EM[1u + eid[eg * {}u + tid]];",
        c.e_tg, c.e_tg, c.e_tg
    )
    .unwrap();
    emit_pro(&mut s, c.kb, nt, "x0 + k_base", "sgn + k_base");
    writeln!(s, "  for (uint ee = 0; ee < {}u; ee++) {{", c.e_tg).unwrap();
    writeln!(
        s,
        "    const uint slot = eg * {}u + ee; const uint4 em = EMT[ee];",
        c.e_tg
    )
    .unwrap();
    writeln!(s, "    device const uint* P_e = P + em.y; device const {sct}* d_e = SC + em.z;\n    float a = 0.0f;").unwrap();
    emit_switch(&mut s, ncb, c.sgk, "a", sc8);
    s.push_str("    red[sg * 32u + lane] = a; threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    writeln!(s, "    if (sgl == 0) {{ float t = 0.0f; for (uint k = 0; k < {}u; k++) t += red[(rgi * {}u + k) * 32u + lane]; y0[(sl * 10u + slot) * NE_ROW + row] = t; }}", c.sgk, c.sgk).unwrap();
    writeln!(
        s,
        "    if (ee + 1u < {}u) threadgroup_barrier(mem_flags::mem_threadgroup);\n  }}\n}}",
        c.e_tg
    )
    .unwrap();
    s
}
/// fused per-expert edn (buffers: P, SC, act [10][640], pd [10][2560], eid [10], sgn [640], EM): grid of gen_edn_f3_as
pub fn gen_edn_pe(c: &EdnCfg, sc8: bool) -> String {
    gen_edn_pe_v(c, sc8, PeVar::env())
}
pub fn gen_edn_pe_v(c: &EdnCfg, sc8: bool, v: PeVar) -> String {
    EDN_GEN.with(|g| g.set(true));
    VAR_GEN.with(|g| g.set(v));
    assert!(!c.u4 && !c.dyn_p && c.kb == INTER && N_EDN % (32 * c.rg) == 0);
    let (ncb, nt, rt_n) = (c.kb / 32, c.threads(), N_EDN / (32 * c.rg));
    let sct = if sc8 { "uchar" } else { "half" };
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const {sct}* SC [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]], device const float* sgn [[buffer(5)]], device const uint4* EM [[buffer(6)]],", edn_pe_name_v(c, sc8, v)).unwrap();
    s.push_str(TGARGS);
    writeln!(
        s,
        "  const uint RT = {rt_n}u, slot = tg / RT, rt = tg - slot * RT;"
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
        "  constexpr uint NE_ROW = {N_EDN}u, NCT = {}u, c_base = 0u;",
        INTER / 32
    )
    .unwrap();
    writeln!(s, "  {}", tg_decl(c.kb, nt)).unwrap();
    s.push_str("  const uint4 em = EM[1u + eid[slot]];\n");
    if sc8 {
        s.push_str("  const uint eb10 = EM[0].x << 10;\n");
    }
    emit_pro(&mut s, c.kb, nt, &format!("x0 + slot * {INTER}u"), "sgn");
    writeln!(s, "  device const uint* P_e = P + em.y; device const {sct}* d_e = SC + em.z;\n  float acc = 0.0f;").unwrap();
    emit_switch(&mut s, ncb, c.sgk, "acc", sc8);
    s.push_str("  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    writeln!(s, "  if (sgl == 0) {{ float a = 0.0f; for (uint k = 0; k < {}u; k++) a += red[(rgi * {}u + k) * 32u + lane]; y0[slot * NE_ROW + row] = a; }}\n}}", c.sgk, c.sgk).unwrap();
    s
}
/// the engine's PE kernels (the process scale format, Q38_PE_SC8)
pub fn msl() -> String {
    let sc8 = pe_sc8();
    gen_egu_pe(&crate::moe_frt::egu_f3_cfg(), sc8) + &gen_edn_pe(&crate::moe_frt::edn_f3_cfg(), sc8)
}
pub fn names() -> Vec<String> {
    let sc8 = pe_sc8();
    vec![
        egu_pe_name(&crate::moe_frt::egu_f3_cfg(), sc8),
        edn_pe_name(&crate::moe_frt::edn_f3_cfg(), sc8),
    ]
}

// ---------------------------------------------------------------- UE4M4 scales
/// the exponent bias of a set of positive fp16 scales: min biased exponent - 1 (so every nonzero code has e4 >= 1); panics when
/// the range exceeds the 15 binades e4 = 1..15 or a scale is negative / subnormal
pub fn ue4m4_eb(h: &[u16]) -> u32 {
    let (mut lo, mut hi) = (31u32, 0u32);
    for &b in h {
        assert!(b >> 15 == 0, "UE4M4: negative scale {b:#06x}");
        if b == 0 {
            continue;
        }
        let e = ((b >> 10) & 31) as u32;
        assert!(e > 0 && e < 31, "UE4M4: subnormal / inf scale {b:#06x}");
        lo = lo.min(e);
        hi = hi.max(e);
    }
    if hi == 0 {
        return 0;
    }
    let eb = lo.saturating_sub(1);
    assert!(
        hi - eb <= 15,
        "UE4M4: exponent range {lo}..{hi} > 15 binades"
    );
    eb
}
/// fp16 bits -> UE4M4 (round to nearest even on the 6 dropped mantissa bits)
pub fn ue4m4_enc(b: u16, eb: u32) -> u8 {
    if b & 0x7fff == 0 {
        return 0;
    }
    let v = b as i64 - ((eb as i64) << 10);
    if v <= 0 {
        return 0;
    }
    let r = (v + 31 + ((v >> 6) & 1)) >> 6;
    assert!(r <= 255, "UE4M4: {b:#06x} overflows eb {eb}");
    r as u8
}
/// UE4M4 -> fp16 bits
pub fn ue4m4_dec(b: u8, eb: u32) -> u16 {
    if b == 0 {
        0
    } else {
        (((b as u32) << 6) + (eb << 10)) as u16
    }
}

// ---------------------------------------------------------------- packing contract
/// EM (uint4 [1 + E] as u32 words) of a projection: fmt / p_off / sc_off per expert (K = 32 nc, N rows, ng scale groups)
pub fn pe_em(fmts: &[u8], nc: usize, n: usize, ng: usize, eb: [u32; 2]) -> Vec<u32> {
    let mut em = vec![eb[0], eb[1], 0, 0];
    let mut off = 0usize;
    for (e, &f) in fmts.iter().enumerate() {
        em.extend([f as u32, off as u32, (e * ng * n) as u32, 0]);
        off += F3::of_planes(f as usize).rows(nc) * n;
        assert!(off < u32::MAX as usize, "PE: p_off overflows u32");
    }
    em
}
/// P words of a projection
pub fn pe_words(fmts: &[u8], nc: usize, n: usize) -> usize {
    fmts.iter()
        .map(|&f| F3::of_planes(f as usize).rows(nc) * n)
        .sum()
}

// ---------------------------------------------------------------- Q38_MOE_PE manifest + loader

mod chk;
mod chk_bench;
mod loader;
pub use chk::chk;
pub(crate) use loader::load_pe;
pub use loader::{pe_bytes, pe_layer, pe_man, pe_sc8, PeL, PeMan};
