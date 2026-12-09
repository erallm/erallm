//! M-token expert-union BP-SWAR on the Track 9 SEP expert layout (moe_frt.rs: P[e][c][p][row], p = 0..3 = bits 3..0 of the
//! aff4 codes of weights 32c..32c+31; sb[e][g][row] s|b bf16 per 64): the routed experts of an M-token step (MTP verify)
//! read each distinct expert ONCE. Union slots u = t * 10 + j (token t, router rank j, expert eid[u]); slot u owns its expert
//! when no earlier token routes to it, and then computes the dot for every later token t2 that routes to the same expert
//! (its slot j2 there). Per-token arithmetic is independent of M (same prologue / accumulation / reduction order), so the
//! M = 1 instance equals the M-token one bit for bit (Q38_BPU=1 uses it at M = 1 too).
//!   egu: x = mixed[t] (2560), K-slices ks, outputs partials fp[t][sl][10][1280] (k_frsum_act per token)
//!   edn: x = act[t][j] (640), outputs pd[t][j][2560] (the M = 1 pd layout per token, stride 11 x 2560)
use std::fmt::Write;

const D: usize = 2560;
const INTER: usize = 640;

#[derive(Clone, Copy, Debug)]
pub struct Bu {
    pub mt: usize,
    pub ks: usize,
    pub e_tg: usize,
    pub rg: usize,
    pub sgk: usize,
    pub half: bool,
}
impl Bu {
    pub fn egu_name(&self) -> String {
        format!(
            "k_egu_bpu_m{}_ks{}_et{}_rg{}_sg{}{}",
            self.mt,
            self.ks,
            self.e_tg,
            self.rg,
            self.sgk,
            if self.half { "_h" } else { "" }
        )
    }
    pub fn edn_name(&self) -> String {
        format!(
            "k_edn_bpu_m{}_rg{}_sg{}{}",
            self.mt,
            self.rg,
            self.sgk,
            if self.half { "_h" } else { "" }
        )
    }
    pub fn egu_tgs(&self) -> usize {
        self.ks * (self.mt * 10 / self.e_tg) * (2 * INTER / (32 * self.rg))
    }
    pub fn edn_tgs(&self) -> usize {
        self.mt * 10 * (D / (32 * self.rg))
    }
    pub fn threads(&self) -> usize {
        32 * self.rg * self.sgk
    }
}
pub fn bpu_on() -> bool {
    std::env::var("Q38_BPU").map(|v| v != "0").unwrap_or(false)
}
pub fn egu_cfg(mt: usize) -> Bu {
    Bu {
        mt,
        ks: 5,
        e_tg: 5,
        rg: 2,
        sgk: 4,
        half: crate::bpm::half_on(),
    }
}
pub fn edn_cfg(mt: usize) -> Bu {
    Bu {
        mt,
        ks: 1,
        e_tg: 1,
        rg: 5,
        sgk: 4,
        half: crate::bpm::half_on(),
    }
}
/// floats of the egu partials of one token (fp[t] stride)
pub const EGU_PART: usize = 5 * 10 * 2 * INTER;

/// ownership of union slot u (uniform per threadgroup): own, and js[t] = the slot of expert ex in token t (t >= t0)
fn emit_union(s: &mut String, mt: usize) {
    writeln!(
        s,
        "    const uint t0 = u / 10u; const uint ex = eid[u]; bool own = true;"
    )
    .unwrap();
    writeln!(s, "    for (uint tp = 0; tp < t0; tp++) for (uint j = 0; j < 10u; j++) own = own && (eid[tp * 10u + j] != ex);").unwrap();
    writeln!(s, "    uint js[{mt}];").unwrap();
    writeln!(s, "    for (uint t = 0; t < {mt}u; t++) {{ js[t] = 0xFFu; if (t == t0) js[t] = u - t0 * 10u; else if (t > t0) for (uint j = 0; j < 10u; j++) if (eid[t * 10u + j] == ex) js[t] = j; }}").unwrap();
}

/// x prologue of `nx` vectors of kb floats into the transposed order xp[(c * 4 + b) * M + t][lo | hi] + chunk sums XS[t][c]
/// (the bpm.rs FRT4a prologue); x_expr(t) = device pointer of token t's slice
fn emit_prologue(s: &mut String, mt: usize, ncb: usize, nt: usize, xv: &str, x_expr: &str) {
    writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{\n    const uint t = e / {ncb}u, c = e - t * {ncb}u;", mt * ncb).unwrap();
    writeln!(
        s,
        "    device const float4* xq = (device const float4*)(({x_expr}) + c * 32u);"
    )
    .unwrap();
    s.push_str("    const float4 v0 = xq[0], v1 = xq[1], v2 = xq[2], v3 = xq[3], v4 = xq[4], v5 = xq[5], v6 = xq[6], v7 = xq[7];\n");
    s.push_str("    const float4 s4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)); XS[e] = (s4.x + s4.y) + (s4.z + s4.w);\n");
    for (b, comp) in ["x", "y", "z", "w"].iter().enumerate() {
        writeln!(s, "    {{ const uint base = ((c * 4u + {b}u) * {mt}u + t) * 2u; xp[base] = {xv}(v0.{comp}, v2.{comp}, v4.{comp}, v6.{comp}); xp[base + 1u] = {xv}(v1.{comp}, v3.{comp}, v5.{comp}, v7.{comp}); }}").unwrap();
    }
    s.push_str("  }\n");
}

/// the chunk loop of one expert (rows of `row`, NE rows per plane) for all M token vectors -> acc0..acc{M-1}
fn emit_chunks(
    s: &mut String,
    mt: usize,
    ncb: usize,
    sgk: usize,
    c_base: &str,
    xv: &str,
    zero: &str,
) {
    for t in 0..mt {
        writeln!(s, "    float acc{t} = 0.0f;").unwrap();
    }
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = {c_base} + cl;"
    )
    .unwrap();
    s.push_str("      const uint sbv = sb_e[(cg >> 1) * NE + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);\n");
    // plane of bit b at p = 3 - b
    s.push_str("      const uint pb = cg * (4u * NE) + row; const uint q3 = P_e[pb], q2 = P_e[pb + NE], q1 = P_e[pb + 2u * NE], q0 = P_e[pb + 3u * NE];\n");
    for t in 0..mt {
        writeln!(s, "      {xv} d{t} = {zero};").unwrap();
    }
    for b in 0..4 {
        let sh = if b == 0 {
            String::new()
        } else {
            format!(" >> {b}u")
        };
        writeln!(s, "      {{ const uint nib = ((q0{sh}) & 0x11111111u) | (((q1{sh}) & 0x11111111u) << 1u) | (((q2{sh}) & 0x11111111u) << 2u) | (((q3{sh}) & 0x11111111u) << 3u);").unwrap();
        writeln!(s, "        const {xv} qlo = {xv}(as_type<uchar4>(nib & 0x0F0F0F0Fu)), qhi = {xv}(as_type<uchar4>((nib >> 4u) & 0x0F0F0F0Fu));").unwrap();
        writeln!(
            s,
            "        threadgroup const {xv}* xb = xp + (cl * 4u + {b}u) * {}u;",
            2 * mt
        )
        .unwrap();
        for t in 0..mt {
            writeln!(
                s,
                "        {}d{t} = fma(qlo, xb[{}u], fma(qhi, xb[{}u], d{t}));",
                if mt > 1 {
                    format!("if (js[{t}] != 0xFFu) ")
                } else {
                    String::new()
                },
                2 * t,
                2 * t + 1
            )
            .unwrap();
        }
        s.push_str("      }\n");
    }
    for t in 0..mt {
        writeln!(s, "      {{ const float dt = (float(d{t}.x) + float(d{t}.y)) + (float(d{t}.z) + float(d{t}.w)); acc{t} = fma(sc, dt, fma(bb, XS[{}u + cl], acc{t})); }}", t * ncb).unwrap();
    }
    s.push_str("    }\n");
}

/// cross-simdgroup sums of acc0..: tokens with js[t] != 0xFF write y_expr(t)
fn emit_reduce(s: &mut String, mt: usize, nt: usize, sgk: usize, y_expr: &dyn Fn(usize) -> String) {
    for t in 0..mt {
        writeln!(s, "    red[{}u + sg * 32u + lane] = acc{t};", t * nt).unwrap();
    }
    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (sgl == 0) {\n");
    for t in 0..mt {
        writeln!(s, "      if (js[{t}] != 0xFFu) {{ float a = 0.0f; for (uint k = 0; k < {sgk}u; k++) a += red[{}u + (rgi * {sgk}u + k) * 32u + lane]; {} = a; }}", t * nt, y_expr(t)).unwrap();
    }
    s.push_str("    }\n");
}

fn types(half: bool) -> (&'static str, &'static str) {
    if half {
        ("half4", "half4(0.0h)")
    } else {
        ("float4", "float4(0.0f)")
    }
}

pub fn egu(c: &Bu) -> String {
    let (mt, ks) = (c.mt, c.ks);
    let kk = D / ks;
    let ncb = kk / 32;
    let ne = 2 * INTER;
    let rt_n = ne / (32 * c.rg);
    let eg_n = mt * 10 / c.e_tg;
    let nt = c.threads();
    assert!(mt * 10 % c.e_tg == 0 && ne % (32 * c.rg) == 0);
    let (xv, zero) = types(c.half);
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]],", c.egu_name()).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(
        s,
        "  constexpr uint NE = {ne}u, NCT = {}u, NGT = {}u;",
        D / 32,
        D / 64
    )
    .unwrap();
    writeln!(s, "  const uint RT = {rt_n}u, EG = {eg_n}u, sl = tg / (RT * EG), rem = tg - sl * (RT * EG), eg = rem / RT, rt = rem - eg * RT;").unwrap();
    writeln!(s, "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane, k_base = sl * {kk}u, c_base = k_base >> 5;", c.sgk, c.sgk, c.rg).unwrap();
    writeln!(
        s,
        "  threadgroup {xv} xp[{}]; threadgroup float XS[{}]; threadgroup float red[{}];",
        ncb * 4 * mt * 2,
        mt * ncb,
        mt * nt
    )
    .unwrap();
    emit_prologue(&mut s, mt, ncb, nt, xv, &format!("x0 + t * {D}u + k_base"));
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    writeln!(
        s,
        "  for (uint ee = 0; ee < {}u; ee++) {{\n    const uint u = eg * {}u + ee;",
        c.e_tg, c.e_tg
    )
    .unwrap();
    emit_union(&mut s, mt);
    s.push_str("    if (!own) continue;\n");
    s.push_str("    device const uint* P_e = P + (ulong)ex * (NCT * 4u * NE); device const uint* sb_e = sb + (ulong)ex * (NGT * NE);\n");
    emit_chunks(&mut s, mt, ncb, c.sgk, "c_base", xv, zero);
    emit_reduce(&mut s, mt, nt, c.sgk, &|t| {
        format!("y0[{}u + (sl * 10u + js[{t}]) * NE + row]", t * EGU_PART)
    });
    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n}\n");
    s
}

pub fn edn(c: &Bu) -> String {
    let mt = c.mt;
    let ncb = INTER / 32;
    let ne = D;
    let rt_n = ne / (32 * c.rg);
    let nt = c.threads();
    let (xv, zero) = types(c.half);
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]],", c.edn_name()).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(
        s,
        "  constexpr uint NE = {ne}u, NCT = {}u, NGT = {}u;",
        INTER / 32,
        INTER / 64
    )
    .unwrap();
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
        "  threadgroup {xv} xp[{}]; threadgroup float XS[{}]; threadgroup float red[{}];",
        ncb * 4 * mt * 2,
        mt * ncb,
        mt * nt
    )
    .unwrap();
    emit_union(&mut s, mt);
    s.push_str("  if (!own) return;\n");
    // tokens without the expert read slot 0 of their own act (finite values; their results are not written)
    emit_prologue(
        &mut s,
        mt,
        ncb,
        nt,
        xv,
        &format!("x0 + (t * 10u + (js[t] == 0xFFu ? 0u : js[t])) * {INTER}u"),
    );
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    s.push_str("  device const uint* P_e = P + (ulong)ex * (NCT * 4u * NE); device const uint* sb_e = sb + (ulong)ex * (NGT * NE);\n");
    emit_chunks(&mut s, mt, ncb, c.sgk, "0u", xv, zero);
    emit_reduce(&mut s, mt, nt, c.sgk, &|t| {
        format!("y0[{}u + js[{t}] * NE + row]", t * 11 * D)
    });
    s.push_str("}\n");
    s
}

mod bench;
pub use bench::bench;
