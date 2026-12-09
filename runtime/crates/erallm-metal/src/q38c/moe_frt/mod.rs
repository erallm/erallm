//! Track 9 (big/research_r5_moe_frt, Part A, imported read-only): lossless FRT4a routed experts on the chunk-local MSB-first
//! SEP layout  P[e][c][p][row] (u32, p = 0..3 = bits 3..0 of the aff4 codes of weights 32c..32c+31), sb[e][g][row] (s|b bf16).
//! egu (10 x [1280, 2560], shared x) -> K-slice partials [ks][10][1280] -> k_frsum_act (sum + silu(gate) * up, + shared sact);
//! edn (10 x [2560, 640], per-expert act) -> pd[slot][2560] directly (ks = 1).  The layout is produced on the GPU at load time
//! (k_sep_conv from the MLX layout, no nibble_perm) so the 34 GB of experts need no offline repack.
#![allow(dead_code)]
use std::fmt::Write;
const D: usize = 2560;
const INTER: usize = 640;
const TOPK: usize = 10;
const N_EGU: usize = 2 * INTER;
const N_EDN: usize = D;

fn emit_lut_build_c(s: &mut String, kb: usize, nt: usize, x_expr: &str) {
    let tl = kb * 4;
    let ncb = kb / 32;
    writeln!(s, "    for (uint e = tid; e < {tl}u; e += {nt}u) {{ const uint g = e >> 4, m = e & 15u; device const float* xp = ({x_expr}) + 4u * g;").unwrap();
    writeln!(s, "      T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f)) + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f)); }}").unwrap();
    writeln!(s, "    for (uint c = tid; c < {ncb}u; c += {nt}u) {{ device const float4* xp = (device const float4*)(({x_expr}) + c * 32u);").unwrap();
    writeln!(s, "      float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7])); XS[c] = (a.x + a.y) + (a.z + a.w); }}").unwrap();
}

fn emit_8nib_u4(s: &mut String, pw_var: &str, c_local: &str, d_var: &str) {
    for g in 0..8 {
        let sh = 4 * g;
        let nb = |c: &str| {
            if sh == 0 {
                format!("({pw_var}.{c} & 15u)")
            } else {
                format!("(({pw_var}.{c} >> {sh}u) & 15u)")
            }
        };
        writeln!(s, "      {{ threadgroup const float* t = T + (({c_local}) * 8u + {g}u) * 16u; {d_var} += fma(8.0f, t[{}], fma(4.0f, t[{}], fma(2.0f, t[{}], t[{}]))); }}", nb("x"), nb("y"), nb("z"), nb("w")).unwrap();
    }
}

fn emit_8nib_sep_p(s: &mut String, c_local: &str, d_var: &str, np: usize) {
    for g in 0..8 {
        let sh = 4 * g;
        let nb = |p: &str| {
            if sh == 0 {
                format!("({p} & 15u)")
            } else {
                format!("(({p} >> {sh}u) & 15u)")
            }
        };
        let expr = match np {
            4 => format!(
                "fma(8.0f, t[{}], fma(4.0f, t[{}], fma(2.0f, t[{}], t[{}])))",
                nb("p3"),
                nb("p2"),
                nb("p1"),
                nb("p0")
            ),
            3 => format!(
                "fma(8.0f, t[{}], fma(4.0f, t[{}], 2.0f * t[{}]))",
                nb("p3"),
                nb("p2"),
                nb("p1")
            ),
            2 => format!("fma(8.0f, t[{}], 4.0f * t[{}])", nb("p3"), nb("p2")),
            _ => unreachable!(),
        };
        writeln!(s, "      {{ threadgroup const float* t = T + (({c_local}) * 8u + {g}u) * 16u; {d_var} += {expr}; }}").unwrap();
    }
}

#[derive(Clone, Copy)]
pub struct EguCfg {
    pub ks: usize,
    pub kb: usize,
    pub e_tg: usize,
    pub rg: usize,
    pub sgk: usize,
    pub u4: bool,
    pub dyn_p: bool, // Part B: runtime per-slot plane count buffer (requires !u4 && nblk == 1)
}
impl EguCfg {
    pub fn name(&self) -> String {
        format!(
            "k_egu_{}_ks{}_kb{}_et{}_rg{}_sg{}",
            if self.dyn_p {
                "msb"
            } else if self.u4 {
                "u4"
            } else {
                "sp"
            },
            self.ks,
            self.kb,
            self.e_tg,
            self.rg,
            self.sgk
        )
    }
    pub fn tgs(&self) -> usize {
        self.ks * (TOPK / self.e_tg) * (N_EGU / (32 * self.rg))
    }
    pub fn threads(&self) -> usize {
        32 * self.rg * self.sgk
    }
}

pub fn gen_egu_frt(c: &EguCfg) -> String {
    let kk = D / c.ks;
    assert!(D % c.ks == 0 && kk % c.kb == 0 && c.kb % 64 == 0);
    assert!(TOPK % c.e_tg == 0 && N_EGU % (32 * c.rg) == 0);
    let nblk = kk / c.kb;
    assert!(!c.dyn_p || (!c.u4 && nblk == 1));
    let ncb = c.kb / 32;
    let nt = c.threads();
    let rt_n = N_EGU / (32 * c.rg);
    let eg_n = TOPK / c.e_tg;
    let nct = D / 32;
    let ngt = D / 64;
    let p_type = if c.u4 { "uint4" } else { "uint" };
    let nm = c.name();

    let mut s = String::new();
    let extra_arg = if c.dyn_p {
        ", device const uint* pcnt [[buffer(5)]]"
    } else {
        ""
    };
    writeln!(s, "kernel void {nm}(device const {p_type}* P [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]]{extra_arg},").unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint RT = {rt_n}u, EG = {eg_n}u, sl = tg / (RT * EG), rem = tg - sl * (RT * EG), eg = rem / RT, rt = rem - eg * RT;").unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EGU}u, NCT = {nct}u, NGT = {ngt}u;"
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float T[{}]; threadgroup float XS[{ncb}];",
        c.kb * 4
    )
    .unwrap();
    if c.sgk > 1 {
        writeln!(s, "  threadgroup float red[{nt}];").unwrap();
    }

    if nblk == 1 {
        // ZERO-SPILL PATH: build T[] ONCE, then loop over e_tg experts using ONE scalar float `a`, reduce & write immediately!
        writeln!(s, "  const uint k_base = sl * {kk}u, c_base = k_base >> 5;").unwrap();
        emit_lut_build_c(&mut s, c.kb, nt, "x0 + k_base");
        writeln!(s, "  threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "  for (uint ee = 0; ee < {}u; ee++) {{", c.e_tg).unwrap();
        writeln!(
            s,
            "    const uint slot = eg * {}u + ee; const ulong ex_ = (ulong)eid[slot];",
            c.e_tg
        )
        .unwrap();
        if c.u4 {
            writeln!(s, "    device const uint4* P_e = P + ex_ * (NCT * NE_ROW);").unwrap();
        } else {
            writeln!(
                s,
                "    device const uint* P_e = P + ex_ * (NCT * 4u * NE_ROW);"
            )
            .unwrap();
        }
        writeln!(
            s,
            "    device const uint* sb_e = sb + ex_ * (NGT * NE_ROW);"
        )
        .unwrap();
        writeln!(s, "    float a = 0.0f;").unwrap();

        if c.dyn_p {
            // Runtime per-slot plane count in {0 (raw skip!), 2, 3, 4} (uniform across entire TG -> ZERO warp divergence!)
            writeln!(s, "    const uint np = pcnt[slot];").unwrap();
            writeln!(s, "    if (np == 0u) {{ if (sgl == 0) y0[(sl * 10u + slot) * NE_ROW + row] = 0.0f; continue; }}").unwrap();
            writeln!(s, "    if (np == 4u) {{").unwrap();
            writeln!(
                s,
                "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
                c.sgk
            )
            .unwrap();
            writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);").unwrap();
            writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW], p0 = P_e[pbase + 3u * NE_ROW]; float d = 0.0f;").unwrap();
            emit_8nib_sep_p(&mut s, "cl", "d", 4);
            writeln!(s, "        a = fma(sc, d, fma(bb, XS[cl], a)); }}").unwrap();
            writeln!(s, "    }} else if (np == 3u) {{").unwrap();
            writeln!(
                s,
                "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
                c.sgk
            )
            .unwrap();
            writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = fma(0.5f, sc, as_type<float>(sbv & 0xffff0000u));").unwrap();
            writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW]; float d = 0.0f;").unwrap();
            emit_8nib_sep_p(&mut s, "cl", "d", 3);
            writeln!(s, "        a = fma(sc, d, fma(bb, XS[cl], a)); }}").unwrap();
            writeln!(s, "    }} else {{").unwrap();
            writeln!(
                s,
                "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
                c.sgk
            )
            .unwrap();
            writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = fma(1.5f, sc, as_type<float>(sbv & 0xffff0000u));").unwrap();
            writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW]; float d = 0.0f;").unwrap();
            emit_8nib_sep_p(&mut s, "cl", "d", 2);
            writeln!(s, "        a = fma(sc, d, fma(bb, XS[cl], a)); }}").unwrap();
            writeln!(s, "    }}").unwrap();
        } else {
            writeln!(
                s,
                "    for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{",
                c.sgk
            )
            .unwrap();
            writeln!(s, "      const uint cg = c_base + cl;").unwrap();
            writeln!(s, "      const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);").unwrap();
            writeln!(s, "      float d = 0.0f;").unwrap();
            if c.u4 {
                writeln!(s, "      const uint4 pw = P_e[cg * NE_ROW + row];").unwrap();
                emit_8nib_u4(&mut s, "pw", "cl", "d");
            } else {
                writeln!(s, "      const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW], p0 = P_e[pbase + 3u * NE_ROW];").unwrap();
                emit_8nib_sep_p(&mut s, "cl", "d", 4);
            }
            writeln!(s, "      a = fma(sc, d, fma(bb, XS[cl], a));").unwrap();
            writeln!(s, "    }}").unwrap();
        }
        if c.sgk == 1 {
            writeln!(s, "    y0[(sl * 10u + slot) * NE_ROW + row] = a;").unwrap();
        } else {
            writeln!(
                s,
                "    red[sg * 32u + lane] = a; threadgroup_barrier(mem_flags::mem_threadgroup);"
            )
            .unwrap();
            writeln!(s, "    if (sgl == 0) {{ float s = 0.0f; for (uint k = 0; k < {}u; k++) s += red[(rgi * {}u + k) * 32u + lane]; y0[(sl * 10u + slot) * NE_ROW + row] = s; }}", c.sgk, c.sgk).unwrap();
            if c.e_tg > 1 {
                writeln!(
                    s,
                    "    if (ee + 1u < {}u) threadgroup_barrier(mem_flags::mem_threadgroup);",
                    c.e_tg
                )
                .unwrap();
            }
        }
        writeln!(s, "  }}").unwrap();
    } else {
        // K-streaming ks=1 path (nblk > 1): unroll scalar registers acc0..acc{e_tg-1} so ZERO stack spill!
        for ee in 0..c.e_tg {
            writeln!(
                s,
                "  const ulong ex{ee} = (ulong)eid[eg * {}u + {ee}u]; float acc{ee} = 0.0f;",
                c.e_tg
            )
            .unwrap();
        }
        writeln!(s, "  for (uint blk = 0; blk < {nblk}u; blk++) {{").unwrap();
        writeln!(
            s,
            "    const uint k_base = sl * {kk}u + blk * {}u; const uint c_base = k_base >> 5;",
            c.kb
        )
        .unwrap();
        emit_lut_build_c(&mut s, c.kb, nt, "x0 + k_base");
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        for ee in 0..c.e_tg {
            writeln!(s, "    {{").unwrap();
            if c.u4 {
                writeln!(
                    s,
                    "      device const uint4* P_e = P + ex{ee} * (NCT * NE_ROW);"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "      device const uint* P_e = P + ex{ee} * (NCT * 4u * NE_ROW);"
                )
                .unwrap();
            }
            writeln!(
                s,
                "      device const uint* sb_e = sb + ex{ee} * (NGT * NE_ROW);"
            )
            .unwrap();
            writeln!(
                s,
                "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
                c.sgk
            )
            .unwrap();
            writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u); float d = 0.0f;").unwrap();
            if c.u4 {
                writeln!(s, "        const uint4 pw = P_e[cg * NE_ROW + row];").unwrap();
                emit_8nib_u4(&mut s, "pw", "cl", "d");
            } else {
                writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW], p0 = P_e[pbase + 3u * NE_ROW];").unwrap();
                emit_8nib_sep_p(&mut s, "cl", "d", 4);
            }
            writeln!(
                s,
                "        acc{ee} = fma(sc, d, fma(bb, XS[cl], acc{ee})); }}"
            )
            .unwrap();
            writeln!(s, "    }}").unwrap();
        }
        writeln!(
            s,
            "    if (blk + 1u < {nblk}u) threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
        writeln!(s, "  }}").unwrap();
        for ee in 0..c.e_tg {
            if c.sgk == 1 {
                writeln!(
                    s,
                    "  y0[(sl * 10u + eg * {}u + {ee}u) * NE_ROW + row] = acc{ee};",
                    c.e_tg
                )
                .unwrap();
            } else {
                writeln!(s, "  red[sg * 32u + lane] = acc{ee}; threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
                writeln!(s, "  if (sgl == 0) {{ float s = 0.0f; for (uint k = 0; k < {}u; k++) s += red[(rgi * {}u + k) * 32u + lane]; y0[(sl * 10u + eg * {}u + {ee}u) * NE_ROW + row] = s; }}", c.sgk, c.sgk, c.e_tg).unwrap();
                if ee + 1 < c.e_tg {
                    writeln!(s, "  threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
                }
            }
        }
    }
    writeln!(s, "}}").unwrap();
    s
}

#[derive(Clone, Copy)]
pub struct EdnCfg {
    pub kb: usize, // 640 (10 KB TG, 1 blk) or 320 (5 KB TG, 2 blks -> 5 TGs/core!)
    pub rg: usize,
    pub sgk: usize,
    pub u4: bool,
    pub dyn_p: bool,
}
impl EdnCfg {
    pub fn name(&self) -> String {
        format!(
            "k_edn_{}_kb{}_rg{}_sg{}",
            if self.dyn_p {
                "msb"
            } else if self.u4 {
                "u4"
            } else {
                "sp"
            },
            self.kb,
            self.rg,
            self.sgk
        )
    }
    pub fn tgs(&self) -> usize {
        TOPK * (N_EDN / (32 * self.rg))
    }
    pub fn threads(&self) -> usize {
        32 * self.rg * self.sgk
    }
}

pub fn gen_edn_frt(c: &EdnCfg) -> String {
    assert!(INTER % c.kb == 0 && c.kb % 64 == 0 && N_EDN % (32 * c.rg) == 0);
    assert!(!c.dyn_p || !c.u4);
    let nblk = INTER / c.kb;
    let ncb = c.kb / 32;
    let rt_n = N_EDN / (32 * c.rg);
    let nt = c.threads();
    let nct = INTER / 32;
    let ngt = INTER / 64;
    let p_type = if c.u4 { "uint4" } else { "uint" };
    let nm = c.name();
    let extra_arg = if c.dyn_p {
        ", device const uint* pcnt [[buffer(5)]]"
    } else {
        ""
    };

    let mut s = String::new();
    writeln!(s, "kernel void {nm}(device const {p_type}* P [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]]{extra_arg},").unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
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
    writeln!(s, "  const ulong ex = (ulong)eid[slot];").unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EDN}u, NCT = {nct}u, NGT = {ngt}u;"
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float T[{}]; threadgroup float XS[{ncb}];",
        c.kb * 4
    )
    .unwrap();
    if c.u4 {
        writeln!(s, "  device const uint4* P_e = P + ex * (NCT * NE_ROW);").unwrap();
    } else {
        writeln!(
            s,
            "  device const uint* P_e = P + ex * (NCT * 4u * NE_ROW);"
        )
        .unwrap();
    }
    writeln!(s, "  device const uint* sb_e = sb + ex * (NGT * NE_ROW);").unwrap();
    writeln!(s, "  float acc = 0.0f;").unwrap();
    if c.dyn_p {
        writeln!(s, "  const uint np = pcnt[slot]; if (np == 0u) {{ if (sgl == 0) y0[slot * NE_ROW + row] = 0.0f; return; }}").unwrap();
    }
    writeln!(s, "  for (uint blk = 0; blk < {nblk}u; blk++) {{").unwrap();
    writeln!(
        s,
        "    const uint k_base = blk * {}u, c_base = k_base >> 5;",
        c.kb
    )
    .unwrap();
    emit_lut_build_c(&mut s, c.kb, nt, "x0 + slot * 640u + k_base");
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    if c.dyn_p {
        writeln!(s, "    if (np == 4u) {{").unwrap();
        writeln!(
            s,
            "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
            c.sgk
        )
        .unwrap();
        writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);").unwrap();
        writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW], p0 = P_e[pbase + 3u * NE_ROW]; float d = 0.0f;").unwrap();
        emit_8nib_sep_p(&mut s, "cl", "d", 4);
        writeln!(s, "        acc = fma(sc, d, fma(bb, XS[cl], acc)); }}").unwrap();
        writeln!(s, "    }} else if (np == 3u) {{").unwrap();
        writeln!(
            s,
            "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
            c.sgk
        )
        .unwrap();
        writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = fma(0.5f, sc, as_type<float>(sbv & 0xffff0000u));").unwrap();
        writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW]; float d = 0.0f;").unwrap();
        emit_8nib_sep_p(&mut s, "cl", "d", 3);
        writeln!(s, "        acc = fma(sc, d, fma(bb, XS[cl], acc)); }}").unwrap();
        writeln!(s, "    }} else {{").unwrap();
        writeln!(
            s,
            "      for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
            c.sgk
        )
        .unwrap();
        writeln!(s, "        const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = fma(1.5f, sc, as_type<float>(sbv & 0xffff0000u));").unwrap();
        writeln!(s, "        const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW]; float d = 0.0f;").unwrap();
        emit_8nib_sep_p(&mut s, "cl", "d", 2);
        writeln!(s, "        acc = fma(sc, d, fma(bb, XS[cl], acc)); }}").unwrap();
        writeln!(s, "    }}").unwrap();
    } else {
        writeln!(
            s,
            "    for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
            c.sgk
        )
        .unwrap();
        writeln!(s, "      const uint sbv = sb_e[(cg >> 1) * NE_ROW + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u); float d = 0.0f;").unwrap();
        if c.u4 {
            writeln!(s, "      const uint4 pw = P_e[cg * NE_ROW + row];").unwrap();
            emit_8nib_u4(&mut s, "pw", "cl", "d");
        } else {
            writeln!(s, "      const uint pbase = cg * (4u * NE_ROW) + row; const uint p3 = P_e[pbase], p2 = P_e[pbase + NE_ROW], p1 = P_e[pbase + 2u * NE_ROW], p0 = P_e[pbase + 3u * NE_ROW];").unwrap();
            emit_8nib_sep_p(&mut s, "cl", "d", 4);
        }
        writeln!(s, "      acc = fma(sc, d, fma(bb, XS[cl], acc)); }}").unwrap();
    }
    if nblk > 1 {
        writeln!(
            s,
            "    if (blk + 1u < {nblk}u) threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
    }
    writeln!(s, "  }}").unwrap();
    if c.sgk == 1 {
        writeln!(s, "  y0[slot * NE_ROW + row] = acc;").unwrap();
    } else {
        writeln!(s, "  threadgroup float red[{nt}];").unwrap();
        writeln!(
            s,
            "  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
        writeln!(s, "  if (sgl == 0) {{ float a = 0.0f; for (uint k = 0; k < {}u; k++) a += red[(rgi * {}u + k) * 32u + lane]; y0[slot * NE_ROW + row] = a; }}", c.sgk, c.sgk).unwrap();
    }
    writeln!(s, "}}").unwrap();
    s
}

/// the deployed lossless configs (Track 9 clean AC: egu 43.6 us, edn 23.0 us per layer)
/// Q38_MOE_PLANES=p0,..,p9 (Track 9 Part B, lossy opt-in): MSB bit planes read for the expert of router rank k
/// (eid is sorted by gate weight), each in {0 (skip), 2, 3, 4}; e.g. 4,4,4,3,3,3,3,3,2,2 (research: -1.40 ms/tok, dPPL +0.110)
pub fn moe_planes() -> Option<[u32; 10]> {
    let v = std::env::var("Q38_MOE_PLANES").ok()?;
    let p: Vec<u32> = v
        .split(',')
        .map(|x| {
            x.trim()
                .parse()
                .unwrap_or_else(|_| panic!("Q38_MOE_PLANES={v}"))
        })
        .collect();
    assert!(
        p.len() == 10 && p.iter().all(|&x| matches!(x, 0 | 2 | 3 | 4)),
        "Q38_MOE_PLANES={v}: 10 values in {{0, 2, 3, 4}}"
    );
    Some(p.try_into().unwrap())
}
pub fn egu_cfg() -> EguCfg {
    EguCfg {
        ks: 5,
        kb: 512,
        e_tg: 5,
        rg: 2,
        sgk: 4,
        u4: false,
        dyn_p: moe_planes().is_some(),
    }
}
pub fn edn_cfg() -> EdnCfg {
    EdnCfg {
        kb: 640,
        rg: 5,
        sgk: 4,
        u4: false,
        dyn_p: moe_planes().is_some(),
    }
}

/// sums the ks egu partials and applies act = silu(gate) * up (same expression as k_exp_act); threads >= 6400 also do
/// the shared expert's sact from rs[288..]. grid ceil(7040 / 256) x 256
/// k_frsum_act for M tokens in one dispatch (grid y = token): partials at p + t * EGU_PART, act + t * 6400, sgu + t * 1568,
/// sact + t * 640; per token the same arithmetic as k_frsum_act
pub fn frsum_act_m(ks: usize) -> String {
    frsum_act(ks).replace("kernel void k_frsum_act(device const float* p [[buffer(0)]], device float* act [[buffer(1)]], device const float* sgu [[buffer(2)]], device float* sact [[buffer(3)]], uint i [[thread_position_in_grid]]) {",
        &format!("kernel void k_frsum_act_m(device const float* p0 [[buffer(0)]], device float* act0 [[buffer(1)]], device const float* sgu0 [[buffer(2)]], device float* sact0 [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {{\n  const uint i = gid.x, t = gid.y; device const float* p = p0 + t * {}u; device float* act = act0 + t * 6400u; device const float* sgu = sgu0 + t * {}u; device float* sact = sact0 + t * 640u;", crate::moe_bpu::EGU_PART, crate::eng::rsh()))
}
pub fn frsum_act(ks: usize) -> String {
    format!(
        r#"kernel void k_frsum_act(device const float* p [[buffer(0)]], device float* act [[buffer(1)]], device const float* sgu [[buffer(2)]], device float* sact [[buffer(3)]], uint i [[thread_position_in_grid]]) {{
  if (i < 6400u) {{ const uint e = i / 640u, j = i - e * 640u; float g = 0.0f, u = 0.0f;
    for (uint s = 0; s < {ks}u; s++) {{ g += p[(s * 10u + e) * 1280u + j]; u += p[(s * 10u + e) * 1280u + 640u + j]; }}
    act[i] = g / (1.0f + exp(-g)) * u; }}
  else if (i < 7040u) {{ const uint j = i - 6400u; float g = sgu[j]; sact[j] = g / (1.0f + exp(-g)) * sgu[640u + j]; }}
}}
"#
    )
}

/// MLX aff4 layout of E experts x NE rows x K (q: [E*NE][K/2] bytes, weight e = nibble e % 8 of word e / 8; sb: [E*NE][K/64]
/// s|b u32) -> SEP (P [E][K/32][4][NE], sb [E][K/64][NE]). One thread per (expert row, 32-chunk). grid ceil(E*NE*K/32 / 256)
pub fn sep_conv(name: &str, ne: usize, k: usize) -> String {
    let nc = k / 32;
    format!(
        r#"kernel void {name}(device const uint* q [[buffer(0)]], device const uint* sb [[buffer(1)]], device uint* P [[buffer(2)]], device uint* sbo [[buffer(3)]],
    constant uint& ne_tot [[buffer(4)]], uint i [[thread_position_in_grid]]) {{
  const uint NE = {ne}u, NC = {nc}u;
  if (i >= ne_tot * NC) return;
  const uint gr = i / NC, c = i - gr * NC, e = gr / NE, r = gr - e * NE;
  uint pl[4] = {{0u, 0u, 0u, 0u}};
  for (uint w = 0; w < 4u; w++) {{
    const uint u = q[gr * (NC * 4u) + c * 4u + w];
    for (uint b = 0; b < 4u; b++) {{
      uint x = (u >> b) & 0x11111111u;                 // bit b of the 8 nibbles at 0, 4, .., 28 -> 8 contiguous bits
      x = (x | (x >> 3)) & 0x03030303u; x = (x | (x >> 6)) & 0x000F000Fu; x = (x | (x >> 12)) & 0xFFu;
      pl[3u - b] |= x << (8u * w);                     // p = 0..3 = bits 3..0 (MSB first)
    }}
  }}
  for (uint p = 0; p < 4u; p++) P[((ulong)(e * NC + c) * 4u + p) * NE + r] = pl[p];
  if ((c & 1u) == 0u) sbo[(ulong)(e * (NC / 2u) + c / 2u) * NE + r] = sb[gr * (NC / 2u) + c / 2u];
}}
"#
    )
}

/// Step 2 (full-512 BF16 stream export): FRT3 routed experts, the dense route-A arithmetic (frt.rs planes 3) per expert.
/// Per expert e (row = output channel, K = input):
///   P  u32 [E][3][K/32][N]  plane b = bit b of the code (LSB first); bit 4g + i of word (b, c) = bit b of the code of weight 32c + 4g + i
///   D3 f16 [E][K/128][N]    w'[row][k] = 36 * D3[k / 128][row] * (code - 3.5)
///   y = W' x',  x' = blockdiag(H_128 / sqrt(128)) (sgn * x),  sgn f32 [K] shared by every K-sized matrix (`__sign_<K>`)
mod chk;
mod f3_cfg;
mod f3_msl;

pub use chk::chk3;
pub use f3_cfg::*;
pub use f3_msl::*;
