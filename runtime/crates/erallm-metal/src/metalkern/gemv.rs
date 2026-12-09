//! GEMV kernels: MSL generated per (format, K, M) with all shapes as compile-time constants.
//!
//! Weight layout ("split planes", row-major, everything 16-B aligned):
//!   qs : Q8_0 [rows][K] int8          Q4_0/Q4L [rows][K/2] bytes, ggml nibble order per 32-block
//!                                      (byte j of a block: lo nibble = element j, hi nibble = element j+16)
//!   d  : [rows][K/32] f16 block scales
//!   cb : Q4L only, [rows][16] int8 codebook (value = cb[nibble]); Q4_0 value = nibble - 8
//! Activations: f32, token-major x[m][K]; output y[m][rows] (f32).
//!
//! Work split: one simdgroup per R rows; lane l handles the 16-byte chunks l, l+32, l+64, ... of each row
//! (Q8: half a block, Q4: one block). Per chunk: s = sum_e fma(w_e, x_e) in element order from 0, then
//! acc = fma(s, d_block, acc); y = simd_sum(acc). The M-token kernel runs exactly this per token
//! (same chunk->lane map, same order, same reduction), so **y for every (row, token) is bit-identical
//! between the M=1 kernel and the M-token kernel** (`gbench test`).
use super::mtl::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt {
    Q8_0,
    Q4_0,
    Q4L,
}
impl Fmt {
    pub fn row_qbytes(self, k: usize) -> usize {
        match self {
            Fmt::Q8_0 => k,
            _ => k / 2,
        }
    }
    /// total bytes streamed per row (quants + scales + codebook)
    pub fn row_bytes(self, k: usize) -> usize {
        self.row_qbytes(k) + k / 32 * 2 + if self == Fmt::Q4L { 16 } else { 0 }
    }
    fn tag(self) -> &'static str {
        match self {
            Fmt::Q8_0 => "q8",
            Fmt::Q4_0 => "q4",
            Fmt::Q4L => "q4l",
        }
    }
}

/// kernel shape options. None of them changes the arithmetic of a (row, token) result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opts {
    pub simds: usize, // simdgroups per threadgroup
    pub rows: usize,  // rows per simdgroup
    pub stage: bool,  // stage x in threadgroup memory (else read x from device through L1)
    pub tile: usize,  // staging budget in bytes (stage only)
}
impl Default for Opts {
    fn default() -> Self {
        Opts {
            simds: 4,
            rows: 2,
            stage: false,
            tile: 4096,
        }
    }
}
impl Opts {
    pub fn rows_per_tg(&self) -> usize {
        self.simds * self.rows
    }
    pub fn tag_pub(&self) -> String {
        self.tag()
    }
    fn tag(&self) -> String {
        format!(
            "s{}r{}{}",
            self.simds,
            self.rows,
            if self.stage {
                format!("t{}", self.tile)
            } else {
                "d".into()
            }
        )
    }
}

pub fn kernel_name(f: Fmt, k: usize, m: usize, o: &Opts) -> String {
    format!("gemv_{}_k{}_m{}_{}", f.tag(), k, m, o.tag())
}

/// MSL source for one kernel (straight-line code generated here; no local arrays).
///
/// Lane l of a simdgroup owns the 16-B chunks l, l+32, l+64, ... ("iterations") of each of its 2 rows.
/// x is staged in threadgroup memory in tiles (as many iterations x tokens as fit in 32 KB), shared by the
/// TG's 8 simdgroups (16 rows). The weight chunks of the *next* tile are loaded before the current tile's
/// barrier so the two memory round trips overlap.
pub fn msl(f: Fmt, k: usize, m: usize, o: &Opts) -> String {
    let r = o.rows;
    let simds = o.simds;
    let rows_per_tg = || o.rows_per_tg();
    let nch = f.row_qbytes(k) / 16;
    let iters = nch.div_ceil(32);
    let nw = if f == Fmt::Q8_0 { 16 } else { 32 }; // x elements per chunk
    let et = 32 * nw; // x elements per iteration
    let name = kernel_name(f, k, m, o);
    let nthr = 32 * simds;
    let tglut = true;
    let lut_bytes = if f == Fmt::Q4L && tglut {
        64 * rows_per_tg()
    } else {
        0
    };
    let budget = if o.stage {
        o.tile.max(et * 4).min(32768 - lut_bytes)
    } else {
        usize::MAX / 4
    };
    // tile plan: (it0, it1, t0, tn). Prefer all tokens per tile; split tokens only if one iteration doesn't fit.
    let per_it_tok = et * 4;
    let mut plan = vec![];
    if m * per_it_tok <= budget {
        let tit = (budget / (m * per_it_tok)).min(iters);
        let mut i0 = 0;
        while i0 < iters {
            let i1 = (i0 + tit).min(iters);
            plan.push((i0, i1, 0, m));
            i0 = i1;
        }
    } else {
        let gmax = budget / per_it_tok;
        let ng = m.div_ceil(gmax);
        for it in 0..iters {
            for g in 0..ng {
                let a = g * m / ng;
                plan.push((it, it + 1, a, (g + 1) * m / ng - a));
            }
        }
    }
    if !o.stage {
        plan = vec![(0, iters, 0, m)];
    }
    let tile_f4 = plan
        .iter()
        .map(|p| (p.1 - p.0) * p.3 * et / 4)
        .max()
        .unwrap();
    let mut s = String::new();
    let mut l = |x: String| {
        s += &x;
        s += "\n";
    };
    l(format!("kernel void {name}(device const uchar* qs [[buffer(0)]], device const half* dsc [[buffer(1)]], device const char* cb [[buffer(2)]],"));
    l("    device const float* x [[buffer(3)]], device float* y [[buffer(4)]], constant uint& rows [[buffer(5)]],".into());
    l("    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {".into());
    l(format!(
        "  const uint K = {k}, NB = {}, QB = {};",
        k / 32,
        f.row_qbytes(k)
    ));
    if o.stage {
        l(format!("  threadgroup float4 xt[{tile_f4}];"));
    }
    l(format!("  uint row0 = (tg * {simds} + sg) * {r};"));
    l("  bool act = row0 < rows; if (!act) row0 = 0;".into());
    for i in 0..r {
        for t in 0..m {
            l(format!("  float a{i}_{t} = 0.0f;"));
        }
    }
    if f == Fmt::Q4L {
        if tglut {
            l(format!("  threadgroup float lut[{}];", 16 * rows_per_tg()));
            l(format!("  for (uint j = tid; j < {}; j += {nthr}) {{ uint rr = tg * {} + j / 16; lut[j] = rr < rows ? (float)cb[rr * 16 + (j & 15)] : 0.0f; }}", 16 * rows_per_tg(), rows_per_tg()));
            if !o.stage {
                l("  threadgroup_barrier(mem_flags::mem_threadgroup);".into());
            }
        } else {
            for i in 0..r {
                l(format!(
                    "  float cbv{i} = (float)cb[(row0 + {i}) * 16 + (lane & 15)];"
                ));
            }
        }
    }
    let blk = |it: usize| {
        if f == Fmt::Q8_0 {
            format!("c{it} / 2")
        } else {
            format!("c{it}")
        }
    };
    let mut loaded = vec![false; iters];
    let emit_loads = |l: &mut dyn FnMut(String), it0: usize, it1: usize, loaded: &mut Vec<bool>| {
        for it in it0..it1 {
            if loaded[it] {
                continue;
            }
            loaded[it] = true;
            l(format!(
                "  uint c{it} = min(lane + {}u, {}u);",
                32 * it,
                nch - 1
            ));
            for i in 0..r {
                l(format!("  uint4 raw{i}_{it} = ((device const uint4*)(qs + (row0 + {i}) * QB + 16 * c{it}))[0];"));
                l(format!(
                    "  float d{i}_{it} = (float)dsc[(row0 + {i}) * NB + {}];",
                    blk(it)
                ));
            }
        }
    };
    if o.stage {
        emit_loads(&mut l, plan[0].0, plan[0].1, &mut loaded);
    }
    for (pi, &(it0, it1, t0, tn)) in plan.iter().enumerate() {
        if o.stage {
            if let Some(nx) = plan.get(pi + 1) {
                emit_loads(&mut l, nx.0, nx.1, &mut loaded);
            }
        }
        if o.stage && pi > 0 {
            l("  threadgroup_barrier(mem_flags::mem_threadgroup);".into());
        }
        // stage x[t0..t0+tn][it0*et .. it1*et) ; tile layout [token][element]
        let base = it0 * et;
        let valid = (k - base).min((it1 - it0) * et);
        let span = (it1 - it0) * et / 4;
        if o.stage {
            l(format!("  for (uint j = tid; j < {}; j += {nthr}) {{ uint t = j / {}, v = j % {}; xt[t * {span} + v] = ((device const float4*)(x + (t + {t0}) * K + {base}))[v]; }}",
                      tn * valid / 4, valid / 4, valid / 4));
            l("  threadgroup_barrier(mem_flags::mem_threadgroup);".into());
        }
        for it in it0..it1 {
            let partial = (it + 1) * 32 > nch;
            l("  {".into());
            if !o.stage {
                emit_loads(&mut l, it, it + 1, &mut loaded);
            }
            if partial {
                l(format!(
                    "    bool ok = act && (lane + {}u) < {nch}u;",
                    32 * it
                ));
            } else {
                l("    bool ok = act;".into());
            }
            let e0 = if f == Fmt::Q8_0 {
                format!("16 * c{it}")
            } else {
                format!("32 * c{it}")
            };
            l(format!("    uint el = ({e0} - {base}) / 4;"));
            for i in 0..r {
                l("    {".into());
                l(format!("    uint4 raw = raw{i}_{it}; float d = d{i}_{it};"));
                match f {
                    Fmt::Q8_0 => {
                        for (v, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                            l(format!(
                                "    float4 W{v} = float4(as_type<char4>(raw.{comp}));"
                            ));
                        }
                    }
                    Fmt::Q4_0 => {
                        l(format!("    {}", q4_unpack_u()));
                        for v in 0..8 {
                            l(format!("    {}", q4_w(v)));
                        }
                    }
                    _ => {
                        l("    uchar4 B0 = as_type<uchar4>(raw.x), B1 = as_type<uchar4>(raw.y), B2 = as_type<uchar4>(raw.z), B3 = as_type<uchar4>(raw.w);".into());
                        for v in 0..8 {
                            let comps: Vec<String> = (0..4)
                                .map(|u| {
                                    let e = 4 * v + u;
                                    let (byte, hi) = (e % 16, e >= 16);
                                    let nib = if hi {
                                        format!("(B{}[{}] >> 4)", byte / 4, byte % 4)
                                    } else {
                                        format!("(B{}[{}] & 15)", byte / 4, byte % 4)
                                    };
                                    match f {
                                        Fmt::Q4_0 => format!("(float){nib} - 8.0f"),
                                        _ => {
                                            if tglut {
                                                format!("lut[(sg * {r} + {i}) * 16 + {nib}]")
                                            } else {
                                                format!("simd_shuffle(cbv{i}, (ushort){nib})")
                                            }
                                        }
                                    }
                                })
                                .collect();
                            l(format!("    float4 W{v} = float4({});", comps.join(", ")));
                        }
                    }
                }
                for t in t0..t0 + tn {
                    let mut expr = String::from("float4(0.0f)");
                    let mut sx = String::new();
                    for v in 0..nw / 4 {
                        let xv = if o.stage {
                            format!("xt[{} + el + {v}]", (t - t0) * span)
                        } else {
                            format!("((device const float4*)(x + {t} * K + {e0}))[{v}]")
                        };
                        if f == Fmt::Q4_0 {
                            expr = format!("fma(W{v}, ({xv}) * {}, {expr})", q4_xscale(v));
                            sx = if v == 0 {
                                format!("({xv})")
                            } else {
                                format!("({sx} + ({xv}))")
                            };
                        } else {
                            expr = format!("fma(W{v}, {xv}, {expr})");
                        }
                    }
                    if f == Fmt::Q4_0 {
                        l(format!("    {{ float4 s4 = {expr}; float4 sx4 = {sx}; float sm = fma(-8.0f, (sx4.x + sx4.y) + (sx4.z + sx4.w), (s4.x + s4.y) + (s4.z + s4.w));"));
                    } else {
                        l(format!(
                            "    {{ float4 s4 = {expr}; float sm = (s4.x + s4.y) + (s4.z + s4.w);"
                        ));
                    }
                    l(format!(
                        "      a{i}_{t} = ok ? fma(sm, d, a{i}_{t}) : a{i}_{t}; }}"
                    ));
                }
                l("    }".into());
            }
            l("  }".into());
        }
    }
    l("  if (!act) return;".into());
    for i in 0..r {
        for t in 0..m {
            l(format!("  {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + row0 + {i}] = v; }}"));
        }
    }
    l("}".into());
    s
}

/// Q4_0 "mask" dequant (both kernel families): nibbles are masked in place inside 16-bit halves, never
/// shifted: W_e = (float)(U & (0xF << sh_e)) = q_e * 2^sh_e, and x is pre-scaled by 2^-sh_e, so every
/// product W_e * xs_e is exactly q_e * x_e (barring x underflow below 2^-110). The -8 offset is applied once
/// per chunk: s = fma(-8, sum(x), dot(q, x)).
pub(crate) fn q4_shift(e: usize) -> usize {
    let (byte, hi) = (e % 16, e >= 16);
    8 * (byte % 2) + if hi { 4 } else { 0 }
}
/// `float4 W{v}` for chunk elements 4v..4v+3, from `ushort U0..U7` (U_h = bytes 2h, 2h+1 of the chunk)
pub(crate) fn q4_w(v: usize) -> String {
    let cs: Vec<String> = (0..4)
        .map(|q| {
            let e = 4 * v + q;
            let byte = e % 16;
            format!("(float)(U{} & 0x{:x})", byte / 2, 0xFu32 << q4_shift(e))
        })
        .collect();
    format!("float4 W{v} = float4({});", cs.join(", "))
}
pub(crate) fn q4_unpack_u() -> &'static str {
    "ushort2 H0 = as_type<ushort2>(raw.x), H1 = as_type<ushort2>(raw.y), H2 = as_type<ushort2>(raw.z), H3 = as_type<ushort2>(raw.w); ushort U0 = H0.x, U1 = H0.y, U2 = H1.x, U3 = H1.y, U4 = H2.x, U5 = H2.y, U6 = H3.x, U7 = H3.y;"
}
/// the per-v pre-scale vector of x
pub(crate) fn q4_xscale(v: usize) -> String {
    let cs: Vec<String> = (0..4)
        .map(|q| format!("{:e}f", 2f32.powi(-(q4_shift(4 * v + q) as i32))))
        .collect();
    format!("float4({})", cs.join(", "))
}

pub const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// a set of compiled GEMV pipelines
pub struct Gemv {
    pipes: Vec<((Fmt, usize, usize), Pipeline)>,
    pub opts: Opts,
}
impl Gemv {
    /// compile kernels for all (fmt, K, M) combinations given, default options
    pub fn new(d: &Device, fmts: &[Fmt], ks: &[usize], ms: &[usize]) -> Result<Gemv, String> {
        Self::with_opts(d, fmts, ks, ms, Opts::default())
    }
    pub fn with_opts(
        d: &Device,
        fmts: &[Fmt],
        ks: &[usize],
        ms: &[usize],
        o: Opts,
    ) -> Result<Gemv, String> {
        let mut src = PRELUDE.to_string();
        let mut keys = vec![];
        for &f in fmts {
            for &k in ks {
                for &m in ms {
                    src += &msl(f, k, m, &o);
                    keys.push((f, k, m));
                }
            }
        }
        let lib = d.library(&src)?;
        let mut pipes = vec![];
        for key in keys {
            pipes.push((
                key,
                d.pipeline(&lib, &kernel_name(key.0, key.1, key.2, &o))?,
            ));
        }
        Ok(Gemv { pipes, opts: o })
    }
    pub fn pipes(&self) -> impl Iterator<Item = &((Fmt, usize, usize), Pipeline)> {
        self.pipes.iter()
    }
    pub fn pipe(&self, f: Fmt, k: usize, m: usize) -> &Pipeline {
        &self
            .pipes
            .iter()
            .find(|p| p.0 == (f, k, m))
            .expect("kernel not compiled")
            .1
    }
    /// encode y[m][rows] = W x[m] into `c`. rows % (R*4) == 0 for the Qwen shapes; partial SGs are masked.
    pub fn encode(
        &self,
        c: &mut Cmd,
        w: &Weights,
        x: &Buffer,
        xoff: usize,
        y: &Buffer,
        yoff: usize,
        m: usize,
    ) {
        let p = self.pipe(w.fmt, w.k, m);
        let rows = w.rows as u32;
        let tgs = w.rows.div_ceil(self.opts.rows_per_tg());
        c.pipeline(p)
            .buf(0, &w.buf, w.off_qs)
            .buf(1, &w.buf, w.off_d)
            .buf(2, &w.buf, w.off_cb)
            .buf(3, x, xoff)
            .buf(4, y, yoff)
            .bytes(5, &rows)
            .dispatch(sz(tgs, 1, 1), sz(32 * self.opts.simds, 1, 1));
    }
}

/// one weight matrix in one buffer: [qs][d][cb], each plane 256-B aligned
pub struct Weights {
    pub fmt: Fmt,
    pub rows: usize,
    pub k: usize,
    pub buf: Buffer,
    pub off_qs: usize,
    pub off_d: usize,
    pub off_cb: usize,
}
impl Weights {
    /// qs / d (f16 bits) / cb exactly as described in the module docs
    pub fn new(
        dev: &Device,
        fmt: Fmt,
        rows: usize,
        k: usize,
        qs: &[u8],
        d: &[u16],
        cb: &[i8],
    ) -> Weights {
        assert_eq!(qs.len(), rows * fmt.row_qbytes(k));
        assert_eq!(d.len(), rows * k / 32);
        let al = |v: usize| (v + 255) & !255;
        let off_d = al(qs.len());
        let off_cb = al(off_d + 2 * d.len());
        let total = off_cb
            + if fmt == Fmt::Q4L {
                assert_eq!(cb.len(), rows * 16);
                cb.len()
            } else {
                16
            };
        let mut buf = dev.buffer(total);
        let b = buf.bytes_mut();
        b[..qs.len()].copy_from_slice(qs);
        for (i, v) in d.iter().enumerate() {
            b[off_d + 2 * i..off_d + 2 * i + 2].copy_from_slice(&v.to_le_bytes())
        }
        if fmt == Fmt::Q4L {
            for (i, v) in cb.iter().enumerate() {
                b[off_cb + i] = *v as u8
            }
        }
        Weights {
            fmt,
            rows,
            k,
            buf,
            off_qs: 0,
            off_d,
            off_cb,
        }
    }
    pub fn bytes(&self) -> usize {
        self.rows * self.fmt.row_bytes(self.k)
    }
}
