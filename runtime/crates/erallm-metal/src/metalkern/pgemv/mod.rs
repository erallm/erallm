//! Persistent / low-occupancy GEMV ("pgemv"): same weight layout and the same per-(row, token) arithmetic as
//! `gemv` (so results are bit-identical to it, and M-token results to M=1), but shaped for a megakernel:
//!
//! * the body is an `inline` MSL function `pgemv_<fmt>_k<K>_m<M>_<opts>(…, sgid, nsg, lane, lut)` that a
//!   persistent kernel calls with *its own* simdgroup numbering: simdgroup `sgid` of `nsg` processes row
//!   groups sgid, sgid+nsg, … (R rows each), so any number of resident simdgroups works;
//! * many loads in flight per thread: all U chunk-loads of the R rows of a row group are issued before any
//!   is used (U = ceil(chunks per row / 32)), and with `ahead` the *next* row group's loads are issued
//!   before the current one is computed (register double buffer);
//! * Q4L: the row group's codebooks are put in a 16·R-float threadgroup LUT slice owned by the simdgroup.
//!
//! A thin wrapper kernel `k_<name>` (grid = `tgs` threadgroups of `simds` simdgroups) is emitted for tests.
use super::gemv::{Fmt, Weights};
use super::mtl::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct POpts {
    pub rows: usize,  // R rows per row group (interleaved per simdgroup)
    pub ahead: bool,  // prefetch the next row group while computing the current one
    pub simds: usize, // simdgroups per threadgroup in the wrapper kernel
    pub tgs: usize, // threadgroups in the wrapper kernel (persistent grid); 0 = one simdgroup per row group
}
impl POpts {
    pub fn tag(&self) -> String {
        format!(
            "r{}{}s{}g{}",
            self.rows,
            if self.ahead { "a" } else { "" },
            self.simds,
            self.tgs
        )
    }
}

fn ftag(f: Fmt) -> &'static str {
    match f {
        Fmt::Q8_0 => "q8",
        Fmt::Q4_0 => "q4",
        Fmt::Q4L => "q4l",
    }
}
pub fn body_name(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    format!(
        "pgemv_{}_k{}_m{}_r{}{}",
        ftag(f),
        k,
        m,
        o.rows,
        if o.ahead { "a" } else { "" }
    )
}
pub fn kernel_name(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    format!("k_{}_{}", body_name(f, k, m, o), o.tag())
}
/// Extensions beyond `POpts` (kept separate so `POpts { .. }` literals keep compiling).
///  * `lanes` = G lanes per row (32 = whole simdgroup per row, the plain body); see `msl_body_e`.
///  * `xres`: x-resident -- each lane loads (and for Q4_0 pre-scales / sums) its x chunks for all M tokens
///    once per call, before the row-group loop, so the loop issues only weight + scale loads. Same arithmetic
///    in the same order, so bit-identical to `xres = false`. Costs U*(16|32)*M floats of registers per lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext {
    pub lanes: usize,
    pub xres: bool,
}
impl Default for Ext {
    fn default() -> Self {
        Ext {
            lanes: 32,
            xres: false,
        }
    }
}
impl Ext {
    pub fn suffix(&self) -> String {
        format!(
            "{}{}",
            if self.lanes == 32 {
                String::new()
            } else {
                format!("_l{}", self.lanes)
            },
            if self.xres { "_x" } else { "" }
        )
    }
}
/// body name with extensions; `Ext::default()` gives the plain `body_name`
pub fn body_name_e(f: Fmt, k: usize, m: usize, o: &POpts, e: Ext) -> String {
    format!("{}{}", body_name(f, k, m, o), e.suffix())
}
pub fn kernel_name_e(f: Fmt, k: usize, m: usize, o: &POpts, e: Ext) -> String {
    format!("k_{}_{}", body_name_e(f, k, m, o, e), o.tag())
}

/// x-resident is used automatically by the plain bodies when the resident x fits in this many floats per lane
pub const AUTO_XRES_FLOATS: usize = 64;
/// resident x floats per lane for G = 32: U * (16 | 32) * M
pub fn xres_floats(f: Fmt, k: usize, m: usize) -> usize {
    (f.row_qbytes(k) / 16).div_ceil(32) * if f == Fmt::Q8_0 { 16 } else { 32 } * m
}
/// (env PGEMV_XRES=0 turns it off, for A/B; bodies are bit-identical either way)
pub fn auto_xres(f: Fmt, k: usize, m: usize) -> bool {
    auto_xres_units(f, k, m) > 0
}
/// how many of the U units the plain body keeps x-resident: as many as fit in AUTO_XRES_FLOATS (the rest -- e.g.
/// the 6-chunk tail of K'=1216 -- is read from L1 in the loop, which no longer thrashes)
pub fn auto_xres_units(f: Fmt, k: usize, m: usize) -> usize {
    if std::env::var("PGEMV_XRES")
        .map(|v| v == "0")
        .unwrap_or(false)
    {
        return 0;
    }
    let u = (f.row_qbytes(k) / 16).div_ceil(32);
    u.min(AUTO_XRES_FLOATS / (if f == Fmt::Q8_0 { 16 } else { 32 } * m))
}

/// the inline device function (what a megakernel includes). Plain name; x-resident when `auto_xres` (bit-identical either way).
pub fn msl_body(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    gen_body(
        f,
        k,
        m,
        o,
        Ext {
            lanes: 32,
            xres: false,
        },
        auto_xres_units(f, k, m),
        &body_name(f, k, m, o),
        false,
        false,
    )
}

/// Body with extensions (`Ext`). Lane groups: G = `lanes` lanes per row (32, 16, 8, 4, 2). G = 32 is the plain body (byte-identical).
/// G < 32: the simdgroup is split into S = 32/G slots; slot s = lane / G owns the R consecutive rows
/// rg*R .. rg*R+R-1 of "row group" rg = g*S + s (g = sgid, sgid+nsg, ... < rows/(R*S)); lane sub = lane % G handles
/// chunks sub, sub+G, ... (U = ceil(chunks/G) per row), and the per-row reduction is an xor butterfly over the G
/// lanes (offsets G/2 .. 1). Store line: `{ float v = a{i}_{t}; v += simd_shuffle_xor(v, G/2); ...; if (sub == 0) y[t * rows + rg * R + i] = v; }`.
/// Q4L: lut = 16*R*S floats per simdgroup. Results are bit-identical across M (not to G = 32).
pub fn msl_body_e(f: Fmt, k: usize, m: usize, o: &POpts, e: Ext) -> String {
    gen_body(
        f,
        k,
        m,
        o,
        e,
        if e.xres { usize::MAX } else { 0 },
        &body_name_e(f, k, m, o, e),
        false,
        false,
    )
}

/// Split body for cross-barrier weight prefetch (G = 32, plain naming base `n = body_name(f, k, m, o)`):
///   struct `{n}_pft`                      -- the first row group's weight registers (R*U uint4 + R*U float)
///   `{n}_prefetch(qs, dsc, rows, sgid, lane, thread {n}_pft& pf)`   -- issue the loads of row group `sgid`
///   `{n}_run(qs, dsc, cb, x, y, rows, sgid, nsg, lane, lut, thread const {n}_pft& pf)` -- the body, using pf
///       for its first row group (same store lines as the plain body, bit-identical results).
/// Call `_prefetch` for the *next* phase's matrix before the grid barrier (weights don't depend on activations),
/// keep `pf` live across the barrier, then `_run` after it. Uses the same auto x-resident rule as `msl_body`.
pub fn msl_body_pf(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    gen_body(
        f,
        k,
        m,
        o,
        Ext {
            lanes: 32,
            xres: false,
        },
        auto_xres_units(f, k, m),
        &body_name(f, k, m, o),
        true,
        false,
    )
}
pub fn bodies_source_pf(fmts: &[Fmt], ks: &[usize], ms: &[usize], o: &POpts) -> String {
    let mut s = String::new();
    for &f in fmts {
        for &k in ks {
            for &m in ms {
                s += &msl_body_pf(f, k, m, o);
            }
        }
    }
    s
}
/// xu = number of leading units whose x is resident (clamped to U)
/// Dynamic row-group assignment: `{n}_dyn(qs, dsc, cb, x, y, rows, sgid, nsg, lane, lut, device atomic_uint* ctr)`.
/// The first row group is static (g = sgid, no atomic latency before the first loads); after that simdgroups grab
/// groups nsg + atomic_fetch_add(ctr) (lane 0, fetched one iteration ahead) instead of the static stride, so a
/// slow/time-sliced core takes fewer groups and the tail balances itself. `*ctr` must be 0 when the phase starts. Same store lines,
/// bit-identical results (row assignment does not change any row's arithmetic). G = 32, no `ahead`.
pub fn msl_body_dyn(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    assert!(!o.ahead, "dyn bodies don't support ahead");
    gen_body(
        f,
        k,
        m,
        o,
        Ext {
            lanes: 32,
            xres: false,
        },
        auto_xres_units(f, k, m),
        &body_name(f, k, m, o),
        false,
        true,
    )
}
pub fn bodies_source_dyn(fmts: &[Fmt], ks: &[usize], ms: &[usize], o: &POpts) -> String {
    let mut s = String::new();
    for &f in fmts {
        for &k in ks {
            for &m in ms {
                s += &msl_body_dyn(f, k, m, o);
            }
        }
    }
    s
}
fn lanes_ok(e: Ext) -> bool {
    e.lanes == 32
}
fn gen_body(
    f: Fmt,
    k: usize,
    m: usize,
    o: &POpts,
    e: Ext,
    xu: usize,
    name: &str,
    pf: bool,
    dynq: bool,
) -> String {
    assert!(!(pf && dynq) && (!dynq || (lanes_ok(e) && !o.ahead)));
    let lanes = e.lanes;
    assert!(!pf || lanes == 32, "prefetch split needs G = 32");
    assert!([32, 16, 8, 4, 2].contains(&lanes), "lanes");
    let g32 = lanes == 32;
    let sl = 32 / lanes;
    let ln = if g32 { "lane" } else { "sub" };
    let r = o.rows;
    let nch = f.row_qbytes(k) / 16;
    let u_n = nch.div_ceil(lanes);
    let xu = xu.min(u_n);
    let nw = if f == Fmt::Q8_0 { 16 } else { 32 };
    let comps = ["x", "y", "z", "w"];
    let mut s = String::new();
    let mut l = |x: String| {
        s += &x;
        s += "\n";
    };
    if g32 {
        l(format!("/// y[t*rows + row] for rows of row groups sgid, sgid+nsg, ... ({r} rows each). lut: 16*{r} floats of threadgroup memory owned by this simdgroup (Q4L only)."));
    } else {
        l(format!("/// lane groups: {lanes} lanes per row, {sl} slots x {r} rows per simdgroup iteration. y[t*rows + row]. lut: 16*{} floats of threadgroup memory owned by this simdgroup (Q4L only).", r * sl));
    }
    if pf {
        let mut fl = vec![];
        for u in 0..nch.div_ceil(32) {
            for i in 0..r {
                fl.push(format!("uint4 raw{i}_{u}; float d{i}_{u};"));
            }
        }
        l(format!("struct {name}_pft {{ {} }};", fl.join(" ")));
        l(format!("inline void {name}_run(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,"));
        l(format!("    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut, thread const {name}_pft& pf) {{"));
    } else if dynq {
        l(format!("inline void {name}_dyn(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,"));
        l("    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut, device atomic_uint* ctr) {".into());
    } else {
        l(format!("inline void {name}(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,"));
        l("    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut) {".into());
    }
    l(format!(
        "  const uint K = {k}, NB = {}, QB = {}, R = {r};",
        k / 32,
        f.row_qbytes(k)
    ));
    if g32 {
        l("  uint nrg = rows / R;".into());
    } else {
        l(format!(
            "  const uint S = {sl}; uint slot = lane / {lanes}u, sub = lane % {lanes}u;{}",
            if f == Fmt::Q4L {
                " uint lo = 16u * R * slot;"
            } else {
                ""
            }
        ));
        l("  uint nrg = rows / (R * S);".into());
    }
    let e0 = if f == Fmt::Q8_0 { "16 * c" } else { "32 * c" };
    let xexpr = |t: usize, v: usize| format!("((device const float4*)(x + {t} * K + {e0}))[{v}]");
    // per token: x (or pre-scaled x) and, for Q4_0, sum(x); names get suffix `sfx` ("" in the loop, "_u{u}" when resident)
    let emit_x = |l: &mut dyn FnMut(String), t: usize, sfx: &str, decl: bool| {
        let fl = if decl { "float4 " } else { "" };
        for v in 0..nw / 4 {
            if f == Fmt::Q4_0 {
                l(format!(
                    "    float4 X{t}_{v} = {}; {fl}XS{t}_{v}{sfx} = X{t}_{v} * {};",
                    xexpr(t, v),
                    super::gemv::q4_xscale(v)
                ));
            } else {
                l(format!("    {fl}X{t}_{v}{sfx} = {};", xexpr(t, v)));
            }
        }
        if f == Fmt::Q4_0 {
            let mut sx = String::from("X{t}_0").replace("{t}", &t.to_string());
            for v in 1..8 {
                sx = format!("({sx} + X{t}_{v})");
            }
            l(format!("    float4 sx4_{t} = {sx}; {}SX{t}{sfx} = (sx4_{t}.x + sx4_{t}.y) + (sx4_{t}.z + sx4_{t}.w);", if decl { "float " } else { "" }));
        }
    };
    if xu > 0 {
        for u in 0..xu {
            for t in 0..m {
                if f == Fmt::Q4_0 {
                    l(format!(
                        "  float4 {}; float SX{t}_u{u};",
                        (0..8)
                            .map(|v| format!("XS{t}_{v}_u{u}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                } else {
                    l(format!(
                        "  float4 {};",
                        (0..nw / 4)
                            .map(|v| format!("X{t}_{v}_u{u}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
            l("  {".into());
            l(format!(
                "    uint c = min({ln} + {}u, {}u);",
                lanes * u,
                nch - 1
            ));
            for t in 0..m {
                emit_x(&mut l, t, &format!("_u{u}"), false);
            }
            l("  }".into());
        }
    }
    let rowx = |gg: &str, i: usize| {
        if g32 {
            format!("({gg} * R + {i})")
        } else {
            format!("(rb + {i})")
        }
    };
    // load helper: slot `p` (A = current, B = next) for row group `g`
    let load = |l: &mut dyn FnMut(String), p: &str, g: &str| {
        if g32 {
            l(format!("    {{ uint gg = {g} < nrg ? {g} : 0u;"));
        } else {
            l(format!(
                "    {{ uint gg = {g} < nrg ? {g} : 0u; uint rb = (gg * S + slot) * R;"
            ));
        }
        for u in 0..u_n {
            l(format!(
                "      uint c{u} = min({ln} + {}u, {}u);",
                lanes * u,
                nch - 1
            ));
            for i in 0..r {
                let blk = if f == Fmt::Q8_0 {
                    format!("c{u} / 2")
                } else {
                    format!("c{u}")
                };
                let rw = rowx("gg", i);
                l(format!("      {p}raw{i}_{u} = ((device const uint4*)(qs + {rw} * QB + 16 * c{u}))[0]; {p}d{i}_{u} = (float)dsc[{rw} * NB + {blk}];"));
            }
        }
        l("    }".into());
    };
    for p in if o.ahead { vec!["A", "B"] } else { vec!["A"] } {
        for u in 0..u_n {
            for i in 0..r {
                l(format!("  uint4 {p}raw{i}_{u}; float {p}d{i}_{u};"));
            }
        }
    }
    if pf {
        for u in 0..u_n {
            for i in 0..r {
                l(format!(
                    "  Araw{i}_{u} = pf.raw{i}_{u}; Ad{i}_{u} = pf.d{i}_{u};"
                ));
            }
        }
    } else if o.ahead {
        load(&mut l, "A", "sgid");
    }
    if dynq {
        l("  uint g = sgid;".into());
        l("  while (g < nrg) {".into());
        l("    uint gn_ = 0u; if (lane == 0) gn_ = nsg + atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);".into());
    } else {
        l("  for (uint g = sgid; g < nrg; g += nsg) {".into());
    }
    if !g32 {
        l("    uint rg = g * S + slot;".into());
    }
    if o.ahead {
        load(&mut l, "B", "(g + nsg)");
    } else if !pf {
        load(&mut l, "A", "g");
    }
    if f == Fmt::Q4L && !g32 {
        l(format!(
            "    for (uint j = lane; j < {n}u; j += 32u) lut[j] = (float)cb[g * {n}u + j];",
            n = 16 * r * sl
        ));
        l("    simdgroup_barrier(mem_flags::mem_threadgroup);".into());
    } else if f == Fmt::Q4L {
        l(format!(
            "    if (lane < {}) lut[lane] = (float)cb[(g * R + lane / 16) * 16 + (lane & 15)];",
            16 * r.min(2)
        ));
        if r > 2 {
            l(format!("    for (uint j = lane + 32; j < {}; j += 32) lut[j] = (float)cb[(g * R + j / 16) * 16 + (j & 15)];", 16 * r));
        }
        l("    simdgroup_barrier(mem_flags::mem_threadgroup);".into());
    }
    for i in 0..r {
        for t in 0..m {
            l(format!("    float a{i}_{t} = 0.0f;"));
        }
    }
    for u in 0..u_n {
        let partial = (u + 1) * lanes > nch;
        l("    {".into());
        l(format!(
            "    uint c = min({ln} + {}u, {}u);{}",
            lanes * u,
            nch - 1,
            if partial {
                format!(" bool ok = ({ln} + {}u) < {nch}u;", lanes * u)
            } else {
                String::new()
            }
        ));
        let hoist = m <= 2;
        let res = u < xu;
        let xs = if res { format!("_u{u}") } else { String::new() };
        if hoist && !res {
            for t in 0..m {
                emit_x(&mut l, t, "", true);
            }
        }
        for i in 0..r {
            l(format!(
                "    {{ uint4 raw = Araw{i}_{u}; float d = Ad{i}_{u};"
            ));
            match f {
                Fmt::Q8_0 => {
                    for (v, cc) in comps.iter().enumerate() {
                        l(format!(
                            "    float4 W{v} = float4(as_type<char4>(raw.{cc}));"
                        ));
                    }
                }
                Fmt::Q4_0 => {
                    l(format!("    {}", super::gemv::q4_unpack_u()));
                    for v in 0..8 {
                        l(format!("    {}", super::gemv::q4_w(v)));
                    }
                }
                _ => {
                    l("    uchar4 B0 = as_type<uchar4>(raw.x), B1 = as_type<uchar4>(raw.y), B2 = as_type<uchar4>(raw.z), B3 = as_type<uchar4>(raw.w);".into());
                    for v in 0..8 {
                        let cs: Vec<String> = (0..4)
                            .map(|q| {
                                let e = 4 * v + q;
                                let (byte, hi) = (e % 16, e >= 16);
                                let nib = if hi {
                                    format!("(B{}[{}] >> 4)", byte / 4, byte % 4)
                                } else {
                                    format!("(B{}[{}] & 15)", byte / 4, byte % 4)
                                };
                                if f == Fmt::Q4_0 {
                                    format!("(float){nib} - 8.0f")
                                } else if g32 {
                                    format!("lut[{} + {nib}]", 16 * i)
                                } else {
                                    format!("lut[lo + {} + {nib}]", 16 * i)
                                }
                            })
                            .collect();
                        l(format!("    float4 W{v} = float4({});", cs.join(", ")));
                    }
                }
            }
            for t in 0..m {
                l("    {".into());
                if !hoist && !res {
                    emit_x(&mut l, t, "", true);
                }
                let mut expr = String::from("float4(0.0f)");
                for v in 0..nw / 4 {
                    expr = format!(
                        "fma(W{v}, {}{t}_{v}{xs}, {expr})",
                        if f == Fmt::Q4_0 { "XS" } else { "X" }
                    );
                }
                if f == Fmt::Q4_0 {
                    l(format!("    {{ float4 s4 = {expr}; float sm = fma(-8.0f, SX{t}{xs}, (s4.x + s4.y) + (s4.z + s4.w));"));
                } else {
                    l(format!(
                        "    {{ float4 s4 = {expr}; float sm = (s4.x + s4.y) + (s4.z + s4.w);"
                    ));
                }
                if partial {
                    l(format!(
                        "      a{i}_{t} = ok ? fma(sm, d, a{i}_{t}) : a{i}_{t}; }}"
                    ));
                } else {
                    l(format!("      a{i}_{t} = fma(sm, d, a{i}_{t}); }}"));
                }
                l("    }".into());
            }
            l("    }".into());
        }
        l("    }".into());
    }
    if g32 {
        for i in 0..r {
            for t in 0..m {
                l(format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}"));
            }
        }
    } else {
        let mut bf = String::new();
        let mut off = lanes / 2;
        while off >= 1 {
            bf += &format!(" v += simd_shuffle_xor(v, {off});");
            off /= 2;
        }
        for i in 0..r {
            for t in 0..m {
                l(format!("    {{ float v = a{i}_{t};{bf} if (sub == 0) y[{t} * rows + rg * R + {i}] = v; }}"));
            }
        }
    }
    if f == Fmt::Q4L {
        l("    simdgroup_barrier(mem_flags::mem_threadgroup);".into());
    }
    if o.ahead {
        for u in 0..u_n {
            for i in 0..r {
                l(format!(
                    "    Araw{i}_{u} = Braw{i}_{u}; Ad{i}_{u} = Bd{i}_{u};"
                ));
            }
        }
    } else if pf {
        l("    if (g + nsg < nrg)".into());
        load(&mut l, "A", "(g + nsg)");
    }
    if dynq {
        l("    g = simd_broadcast_first(gn_);".into());
    }
    l("  }".into());
    l("}".into());
    if pf {
        l(format!("inline void {name}_prefetch(device const uchar* qs, device const half* dsc, uint rows, uint sgid, uint lane, thread {name}_pft& pf) {{"));
        l(format!(
            "  const uint NB = {}, QB = {}, R = {r};",
            k / 32,
            f.row_qbytes(k)
        ));
        l("  uint nrg = rows / R;".into());
        load(&mut l, "pf.", "sgid");
        l("}".into());
    }
    s
}

/// wrapper kernel for tests/benchmarks
pub fn msl_kernel(f: Fmt, k: usize, m: usize, o: &POpts) -> String {
    gen_kernel(
        f,
        k,
        m,
        o,
        Ext::default(),
        &body_name(f, k, m, o),
        &kernel_name(f, k, m, o),
    )
}
pub fn msl_kernel_e(f: Fmt, k: usize, m: usize, o: &POpts, e: Ext) -> String {
    gen_kernel(
        f,
        k,
        m,
        o,
        e,
        &body_name_e(f, k, m, o, e),
        &kernel_name_e(f, k, m, o, e),
    )
}
fn gen_kernel(f: Fmt, k: usize, m: usize, o: &POpts, e: Ext, b: &str, kn: &str) -> String {
    let _ = (f, k, m);
    let lr = o.rows * (32 / e.lanes);
    format!("kernel void {}(device const uchar* qs [[buffer(0)]], device const half* dsc [[buffer(1)]], device const char* cb [[buffer(2)]],
    device const float* x [[buffer(3)]], device float* y [[buffer(4)]], constant uint& rows [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  threadgroup float lut[{}];
  {b}(qs, dsc, cb, x, y, rows, tg * {s} + sg, ntg * {s}, lane, lut + sg * {});
}}
", kn, 16 * lr * o.simds, 16 * lr, s = o.simds)
}

mod dispatch;
pub use dispatch::{bodies_source, bodies_source_e, PGemv};
