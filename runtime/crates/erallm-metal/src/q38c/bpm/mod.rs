//! q38-5zi: BP-SWAR-M (Track 12, research_r6_metal_g2/src/bp_swar.rs) in the q38c FRT layouts, for the M = 2 MTP verify step:
//! one weight read serves all M tokens (the per-token FRT loop reads the dense weights M times).
//! Weights: exactly the frt.rs buffers (planes back to back P_b at b * NC * N, word [c * N + row], bit i = bit b of weight
//! 32 c + i; FRT3: d f16 [K/gs][N] (w = 36 d (q - 3.5), x rotated in the prologue x' = blockdiag(H_128)(sgn * x) / sqrt(128));
//! FRT4a: s|b bf16 pair u32 [K/64][N] (w = s q + b, no rotation)).
//! Register transpose: per chunk of 32 weights and bit position b (0..3) the nibble word
//!   nib8 = OR_p ((P_p >> b) & 0x11111111) << p  ->  nibble j = code of weight 4 j + b
//! so the even nibbles (bytes of nib8 & 0x0F0F0F0F) are the codes of weights b, 8+b, 16+b, 24+b and the odd ones 4+b, ...;
//! the prologue stores x in that order (xp[(c * 4 + b) * M + t] = (lo, hi) vectors) plus the chunk sums XS (zero points).
//! Activations x of token t: x0 + t * st.x + sl * st.y (st.y: the K-slice stride of the [slice][token][1024] layout);
//! output rows row < NV of token t: y0[sl * st.w + t * st.z + row].
//! Q38_BPM_HALF=1: half xp / half4 chunk accumulators (Radar R15 BP-SWAR-HALF4-UCHAR4; 2x TG memory less), else fp32.
use std::fmt::Write;

#[derive(Clone, Copy, Debug)]
/// rm: rows per lane (1 / 2: one x read from threadgroup memory serves rm rows)
/// hx: x stored as half in threadgroup memory, fp32 FMAs (half the TG traffic; x rounded to half like the FRT-HT tables)
/// fold: unsliced K = 2560 site split into 2 K slices (half the x threadgroup memory); slice partials go to pp [2][M][N] and
/// the later-finishing threadgroup of each row tile writes y = p0 + p1 (fixed order, deterministic; self-resetting ctr[rt])
pub struct Bcfg {
    pub k: usize,
    pub n: usize,
    pub nv: usize,
    pub ks: usize,
    pub rg: usize,
    pub sgk: usize,
    pub planes: usize,
    pub gs: usize,
    pub hb: usize,
    pub mt: usize,
    pub half: bool,
    pub rm: usize,
    pub hx: bool,
    pub fold: bool,
    pub unpk: bool,
    pub pf: bool,
    pub dot: bool,
}
impl Bcfg {
    pub fn name(&self) -> String {
        format!(
            "k_bpm{}_k{}_n{}_ks{}_rg{}_sg{}_r{}_m{}{}",
            self.planes,
            self.k,
            self.n,
            self.ks,
            self.rg,
            self.sgk,
            self.rm,
            self.mt,
            if self.half {
                "_h"
            } else if self.hx {
                "_hx"
            } else {
                ""
            }
        ) + if self.planes == 3 && self.hb == 0 {
            "_pr"
        } else {
            ""
        } + if self.fold { "_f" } else { "" }
            + if self.unpk { "_u" } else { "" }
            + if self.pf { "_p" } else { "" }
            + if self.dot { "_d" } else { "" }
    }
    pub fn tgs(&self) -> usize {
        self.n / (32 * self.rg * self.rm) * self.ks
    }
    pub fn threads(&self) -> usize {
        32 * self.rg * self.sgk
    }
    /// threadgroup bytes of kernel(): xp + XS, plus red when xp is too small to hold it (Apple GPU limit 32 KB)
    pub fn tg_bytes(&self) -> usize {
        let ncs = self.k / self.ks / 32;
        let xp = ncs * 4 * self.mt * 2 * if self.half || self.hx { 8 } else { 16 };
        let red = 4 * self.rm * self.mt * self.threads();
        xp + 4 * self.mt * ncs + if xp >= red { 0 } else { red }
    }
    pub fn fits(&self) -> bool {
        self.tg_bytes() <= 32768
    }
}

pub fn half_on() -> bool {
    std::env::var("Q38_BPM_HALF")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// Q38_BPM (default m): M > 1 FRT dense GEMVs through BP-SWAR-M instead of the per-token FRT loop
/// opt-in (Q38_BPM_KS2=1): the K = 2560 sites as 2 K slices + in-kernel fold (G1 13:00: m3 gin 67 vs 72, shexp gu 9.3 vs 16.6 us)
static KS2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub fn set_ks2(on: bool) {
    KS2.store(on as u8, std::sync::atomic::Ordering::Relaxed)
}
pub fn ks2_on() -> bool {
    let v = KS2.load(std::sync::atomic::Ordering::Relaxed);
    if v != 255 {
        return v == 1;
    }
    let on = std::env::var("Q38_BPM_KS2")
        .map(|v| v != "0")
        .unwrap_or(false);
    set_ks2(on);
    on
}
/// Q38_BPM: unset = m (default, S4 13:00: M = 3 MTP step -1.7..3.6 ms); 0 = off; 1 = M > 1 and the M = 1 FRT sites through BPM (MTP verify == plain decode bit for bit);
/// m = M > 1 only (M = 1 keeps the faster FRT kernels; MTP vs plain differ in fp32 summation order)
/// (runtime override via set_mode for in-process A/B; the kernels are compiled from the env value at load)
static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub fn parse_mode(v: &str) -> u8 {
    match v.trim_end_matches(['k', 'e', 'u']) {
        "1" => 1,
        "m" | "M" => 2,
        _ => 0,
    }
}
/// A/B label: 0 | m | 1, suffix k = KS2 fold on (e.g. mk)
/// suffix u (after k) = UD kernels (Q38_BPM_UD); suffix e (last) = timing probe eng::EID_SAME (wrong output)
pub fn set_label(v: &str) {
    let e = v.ends_with('e');
    let v = v.trim_end_matches('e');
    let u = v.ends_with('u');
    let v = v.trim_end_matches('u');
    set_ud(u);
    crate::eng::EID_SAME.store(e, std::sync::atomic::Ordering::Relaxed);
    set_mode(parse_mode(v));
    set_ks2(v.ends_with('k'))
}
pub fn set_mode(m: u8) {
    MODE.store(m, std::sync::atomic::Ordering::Relaxed)
}
fn bpm_mode() -> u8 {
    let m = MODE.load(std::sync::atomic::Ordering::Relaxed);
    if m != 255 {
        return m;
    }
    let m = parse_mode(std::env::var("Q38_BPM").as_deref().unwrap_or("m"));
    set_mode(m);
    m
}
pub fn bpm_on() -> bool {
    bpm_mode() != 0
}
pub fn bpm_m1() -> bool {
    bpm_mode() == 1
}
/// BPM for this site at mt tokens: on, and the mt kernel fits threadgroup memory (else the per-token FRT fallback)
pub fn use_bpm(k: usize, n: usize, planes: usize, mt: usize) -> bool {
    bpm_on() && cfg(k, n, planes, mt).fits()
}

/// Q38_BPM_UD=1: UNPK + DOT kernel variant (default off: microbench m3 gin -7% but in-model m3 step +1.5% (mtpab 13:33); runtime switch for A/B, label suffix u)
static UD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub fn set_ud(on: bool) {
    UD.store(on as u8, std::sync::atomic::Ordering::Relaxed)
}
pub fn ud_on() -> bool {
    let v = UD.load(std::sync::atomic::Ordering::Relaxed);
    if v != 255 {
        return v == 1;
    }
    let on = std::env::var("Q38_BPM_UD")
        .map(|v| v != "0")
        .unwrap_or(false);
    set_ud(on);
    on
}
/// sites: K = 2560 / 640 unsplit (ks 1), out_proj K = 6144 in its six 1024 slices (the M-token K-sliced layout)
pub fn cfg(k: usize, n: usize, planes: usize, mt: usize) -> Bcfg {
    cfg_u(k, n, planes, mt, ks2_on(), ud_on())
}
pub fn cfg_f(k: usize, n: usize, planes: usize, mt: usize, ks2: bool) -> Bcfg {
    cfg_u(k, n, planes, mt, ks2, ud_on())
}
/// memoized (cfg_raw reads its tuning env knobs; this runs per dense dispatch at M > 1)
pub fn cfg_u(k: usize, n: usize, planes: usize, mt: usize, ks2: bool, ud: bool) -> Bcfg {
    static C: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, usize, usize, usize, bool, bool), Bcfg>>,
    > = std::sync::OnceLock::new();
    C.get_or_init(Default::default)
        .lock()
        .unwrap()
        .entry((k, n, planes, mt, ks2, ud))
        .or_insert_with(|| cfg_raw(k, n, planes, mt, ks2, ud))
        .clone()
}
fn cfg_raw(k: usize, n: usize, planes: usize, mt: usize, ks2: bool, ud: bool) -> Bcfg {
    let fold = ks2 && k == 2560;
    let ks = match k {
        6144 => 6,
        2560 if fold => 2,
        2560 | 640 => 1,
        _ => panic!("BP-SWAR-M: no K = {k} site"),
    };
    // Q38_BPM_RG / Q38_BPM_SG: row groups per threadgroup / K-split simdgroups (tuning; M = 1 and M = 2 must agree)
    let rgw: usize = std::env::var("Q38_BPM_RG")
        .map(|v| v.parse().unwrap())
        .unwrap_or(2);
    let rg = if n % (32 * rgw) == 0 {
        rgw
    } else if n % 64 == 0 {
        2
    } else {
        1
    };
    let sgw: usize = std::env::var("Q38_BPM_SG")
        .map(|v| v.parse().unwrap())
        .unwrap_or(8);
    let sgk = (k / ks / 32).min(sgw).min(1024 / (32 * rg));
    let nv = if n == 16512 { 16480 } else { n };
    // Q38_BPM_PREROT=1 (FRT3): x arrives rotated (blockdiag(H_128)(sgn x) / sqrt(128)); no in-kernel FWHT
    let pr = std::env::var("Q38_BPM_PREROT")
        .map(|v| v != "0")
        .unwrap_or(false);
    let (gs, hb) = if planes == 4 {
        (64, 0)
    } else {
        (
            if k % 128 == 0 { 128 } else { 64 },
            if pr { 0 } else { 128 },
        )
    };
    // Q38_BPM_RM (default 1): rows per lane where N allows >= 100 threadgroups
    let rmw: usize = std::env::var("Q38_BPM_RM")
        .map(|v| v.parse().unwrap())
        .unwrap_or(1);
    let rm = if rmw == 2 && n % (64 * rg) == 0 && n / (64 * rg) >= 100 {
        2
    } else {
        1
    };
    let hx = std::env::var("Q38_BPM_HX")
        .map(|v| v != "0")
        .unwrap_or(false);
    Bcfg {
        k,
        n,
        nv,
        ks,
        rg,
        sgk,
        planes,
        gs,
        hb,
        mt,
        half: half_on(),
        rm,
        hx: hx && !half_on(),
        fold,
        // with UD: Q38_BPM_UNPK (default 1) codes via unpack_unorm4x8_to_float (q / 255; x 255 folded per chunk) instead of uchar4 -> float4
        unpk: ud
            && std::env::var("Q38_BPM_UNPK")
                .map(|v| v != "0")
                .unwrap_or(true)
            && !half_on()
            && planes == 3,
        // Q38_BPM_PF=1 (falsified 13:20: m3 +19%, more live registers): the next chunk's plane words / scale are loaded into registers before the current chunk's math
        pf: std::env::var("Q38_BPM_PF")
            .map(|v| v != "0")
            .unwrap_or(false),
        // with UD: Q38_BPM_DOT (default 1, fp32): scalar chunk accumulators d += dot(qlo, xlo) + dot(qhi, xhi) (fewer live registers)
        dot: ud
            && std::env::var("Q38_BPM_DOT")
                .map(|v| v != "0")
                .unwrap_or(true)
            && !half_on(),
    }
}

pub fn kernel(c: &Bcfg) -> String {
    let (kk, n, rg, sgk, mt, rm) = (c.k / c.ks, c.n, c.rg, c.sgk, c.mt, c.rm);
    assert!(c.k % c.ks == 0 && kk % c.gs == 0 && n % (32 * rg * rm) == 0);
    let (ncs, nct, nt, cpg) = (kk / 32, c.k / 32, c.threads(), c.gs / 32);
    let aff = c.planes == 4;
    let np = c.planes;
    let (xt, xv, dv, zero) = if c.half {
        ("half", "half4", "half4", "half4(0.0h)")
    } else if c.hx {
        ("half", "half4", "float4", "float4(0.0f)")
    } else {
        ("float", "float4", "float4", "float4(0.0f)")
    };
    // qv: code vector type (= the FMA type); ld(i): x vector i of xb as the FMA type
    let qv = if c.half { "half4" } else { "float4" };
    let ld = |i: usize| {
        if c.hx {
            format!("float4(xb[{i}u])")
        } else {
            format!("xb[{i}u]")
        }
    };
    let mut s = String::new();
    writeln!(s, "kernel void {}(device const uint* P [[buffer(0)]], device const {} * sc [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]],", c.name(), if aff { "uint" } else { "half" }).unwrap();
    writeln!(
        s,
        "  device const float* sgn [[buffer(4)]], constant uint4& st [[buffer(5)]],{}",
        if c.fold {
            " device float* pp [[buffer(6)]], device atomic_uint* ctr [[buffer(7)]],"
        } else {
            ""
        }
    )
    .unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint RT = {n}u / {}u, sl = tg / RT, rt = tg - sl * RT, rgi = sg / {sgk}u, sgl = sg - rgi * {sgk}u, c0 = sl * {ncs}u;", 32 * rg * rm).unwrap();
    for r in 0..rm {
        writeln!(
            s,
            "  const uint row{r} = ((rt * {rg}u + rgi) * {rm}u + {r}u) * 32u + lane;"
        )
        .unwrap();
    }
    for b in 0..np {
        writeln!(s, "  device const uint* P{b} = P + {}u;", b * nct * n).unwrap();
    }
    writeln!(
        s,
        "  threadgroup {xv} xp[{}];\n  threadgroup float XS[{}];",
        ncs * 4 * mt * 2,
        mt * ncs
    )
    .unwrap();
    writeln!(s, "  threadgroup {xt}* xph = (threadgroup {xt}*)xp;").unwrap();
    if c.hb > 0 {
        // FRT3: lane holds elements e0..e0+3 of a 128 span; FWHT (strides 1, 2 in registers, 4..64 by shuffles), scale 1/sqrt(128),
        // then scatter into the transposed order + 8-lane chunk sums
        assert!(c.hb == 128 && kk % 128 == 0, "slice {kk}");
        let nsg = nt / 32;
        let isq = format!("{:.9e}f", 1.0 / 128f64.sqrt());
        for t in 0..mt {
            writeln!(
                s,
                "  for (uint b0 = sg * 128u; b0 < {kk}u; b0 += {}u) {{",
                nsg * 128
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
            s += "    float cs = (v.x + v.y) + (v.z + v.w); cs += simd_shuffle_xor(cs, ushort(1)); cs += simd_shuffle_xor(cs, ushort(2)); cs += simd_shuffle_xor(cs, ushort(4));\n";
            writeln!(
                s,
                "    const uint c = e0 >> 5u, g = lane & 7u; if (g == 0u) XS[{}u + c] = cs;",
                t * ncs
            )
            .unwrap();
            for (j, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                writeln!(s, "    xph[((((c * 4u + {j}u) * {mt}u + {t}u) * 2u + (g & 1u)) * 4u) + (g >> 1u)] = {xt}(v.{comp});").unwrap();
            }
            s += "  }\n";
        }
    } else {
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{\n    const uint t = e / {ncs}u, c = e - t * {ncs}u;", mt * ncs).unwrap();
        writeln!(s, "    device const float4* xq = (device const float4*)(x0 + t * st.x + sl * st.y + c * 32u);").unwrap();
        s += "    const float4 v0 = xq[0], v1 = xq[1], v2 = xq[2], v3 = xq[3], v4 = xq[4], v5 = xq[5], v6 = xq[6], v7 = xq[7];\n";
        s += "    const float4 s4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)); XS[e] = (s4.x + s4.y) + (s4.z + s4.w);\n";
        for (b, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            writeln!(s, "    {{ const uint base = ((c * 4u + {b}u) * {mt}u + t) * 2u; xp[base] = {xv}(v0.{comp}, v2.{comp}, v4.{comp}, v6.{comp}); xp[base + 1u] = {xv}(v1.{comp}, v3.{comp}, v5.{comp}, v7.{comp}); }}").unwrap();
        }
        s += "  }\n";
    }
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    for r in 0..rm {
        for t in 0..mt {
            writeln!(s, "  float acc{r}_{t} = 0.0f;").unwrap();
        }
    }
    // sgk <= ncs, so chunk sgl always exists (prefetch prologue unguarded)
    if c.pf {
        for r in 0..rm {
            for b in 0..np {
                writeln!(s, "  uint q{r}_{b} = P{b}[(c0 + sgl) * {n}u + row{r}];").unwrap();
            }
            if aff {
                writeln!(s, "  uint qs{r} = sc[((c0 + sgl) >> 1) * {n}u + row{r}];").unwrap();
            } else {
                writeln!(
                    s,
                    "  half qs{r} = sc[((c0 + sgl) / {cpg}u) * {n}u + row{r}];"
                )
                .unwrap();
            }
        }
    }
    writeln!(
        s,
        "  for (uint c = sgl; c < {ncs}u; c += {sgk}u) {{\n    const uint cg = c0 + c;"
    )
    .unwrap();
    if c.pf {
        for r in 0..rm {
            for b in 0..np {
                writeln!(s, "    const uint p{r}_{b} = q{r}_{b};").unwrap();
            }
            if aff {
                writeln!(s, "    const uint sbv{r} = qs{r};").unwrap();
            } else {
                writeln!(s, "    const half sh{r} = qs{r};").unwrap();
            }
        }
        writeln!(s, "    if (c + {sgk}u < {ncs}u) {{").unwrap();
        for r in 0..rm {
            for b in 0..np {
                writeln!(s, "      q{r}_{b} = P{b}[(cg + {sgk}u) * {n}u + row{r}];").unwrap();
            }
            if aff {
                writeln!(s, "      qs{r} = sc[((cg + {sgk}u) >> 1) * {n}u + row{r}];").unwrap();
            } else {
                writeln!(
                    s,
                    "      qs{r} = sc[((cg + {sgk}u) / {cpg}u) * {n}u + row{r}];"
                )
                .unwrap();
            }
        }
        s += "    }\n";
    }
    for r in 0..rm {
        if !c.pf {
            for b in 0..np {
                writeln!(s, "    const uint p{r}_{b} = P{b}[cg * {n}u + row{r}];").unwrap();
            }
        }
        if aff {
            if !c.pf {
                writeln!(s, "    const uint sbv{r} = sc[(cg >> 1) * {n}u + row{r}];").unwrap();
            }
            writeln!(s, "    const float s{r} = as_type<float>(sbv{r} << 16), bb{r} = as_type<float>(sbv{r} & 0xffff0000u);").unwrap();
        } else if c.pf {
            writeln!(s, "    const float s{r} = 36.0f * float(sh{r});").unwrap();
        } else {
            writeln!(
                s,
                "    const float s{r} = 36.0f * float(sc[(cg / {cpg}u) * {n}u + row{r}]);"
            )
            .unwrap();
        }
        for t in 0..mt {
            if c.dot {
                writeln!(s, "    float d{r}_{t} = 0.0f;").unwrap();
            } else {
                writeln!(s, "    {dv} d{r}_{t} = {zero};").unwrap();
            }
        }
    }
    for b in 0..4 {
        writeln!(
            s,
            "    {{ threadgroup const {xv}* xb = xp + (c * 4u + {b}u) * {}u;",
            2 * mt
        )
        .unwrap();
        for r in 0..rm {
            // plane p bit b + 4j -> nibble j bit p: mask in place, then one shift by p - b (none when p == b); same nib as
            // ((p >> b) & 0x11111111) << p
            let term = |p: usize| {
                let m = 0x11111111u32 << b;
                let base = format!("(p{r}_{p} & 0x{m:08x}u)");
                if p > b {
                    format!("({base} << {}u)", p - b)
                } else if p < b {
                    format!("({base} >> {}u)", b - p)
                } else {
                    base
                }
            };
            let mut e = term(0);
            for p in 1..np {
                e = format!("{e} | {}", term(p));
            }
            writeln!(s, "      {{ const uint nib = {e};").unwrap();
            if c.unpk {
                writeln!(s, "        const float4 qlo = unpack_unorm4x8_to_float(nib & 0x0F0F0F0Fu), qhi = unpack_unorm4x8_to_float((nib >> 4u) & 0x0F0F0F0Fu);").unwrap();
            } else {
                writeln!(s, "        const {qv} qlo = {qv}(as_type<uchar4>(nib & 0x0F0F0F0Fu)), qhi = {qv}(as_type<uchar4>((nib >> 4u) & 0x0F0F0F0Fu));").unwrap();
            }
            for t in 0..mt {
                if c.dot {
                    writeln!(
                        s,
                        "        d{r}_{t} += dot(qlo, {}) + dot(qhi, {});",
                        ld(2 * t),
                        ld(2 * t + 1)
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "        d{r}_{t} = fma(qlo, {}, fma(qhi, {}, d{r}_{t}));",
                        ld(2 * t),
                        ld(2 * t + 1)
                    )
                    .unwrap();
                }
            }
            s += "      }\n";
        }
        s += "    }\n";
    }
    for t in 0..mt {
        writeln!(s, "    {{ const float xs = XS[{}u + c];", t * ncs).unwrap();
        for r in 0..rm {
            writeln!(s, "      {{ const float dt = {}{};", if c.dot { format!("d{r}_{t}") } else { format!("((float(d{r}_{t}.x) + float(d{r}_{t}.y)) + (float(d{r}_{t}.z) + float(d{r}_{t}.w)))") }, if c.unpk { " * 255.0f" } else { "" }).unwrap();
            if aff {
                writeln!(
                    s,
                    "        acc{r}_{t} = fma(s{r}, dt, fma(bb{r}, xs, acc{r}_{t})); }}"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "        acc{r}_{t} = fma(s{r}, fma(-3.5f, xs, dt), acc{r}_{t}); }}"
                )
                .unwrap();
            }
        }
        s += "    }\n";
    }
    s += "  }\n";
    // cross-simdgroup reduction: reuse xp when it holds rm x M x threads floats
    let xp_bytes = ncs * 4 * mt * 2 * 4 * if c.half || c.hx { 2 } else { 4 };
    if xp_bytes >= 4 * rm * mt * nt {
        s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  threadgroup float* red = (threadgroup float*)xp;\n";
    } else {
        writeln!(s, "  threadgroup float red[{}];", rm * mt * nt).unwrap();
    }
    for r in 0..rm {
        for t in 0..mt {
            writeln!(
                s,
                "  red[{}u + sg * 32u + lane] = acc{r}_{t};",
                (r * mt + t) * nt
            )
            .unwrap();
        }
    }
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    if c.fold {
        assert!(c.ks == 2);
        for r in 0..rm {
            for t in 0..mt {
                writeln!(s, "  float f{r}_{t} = 0.0f;").unwrap();
            }
        }
        s += "  if (sgl == 0) {\n";
        for r in 0..rm {
            for t in 0..mt {
                writeln!(s, "    {{ float a = 0.0f; for (uint k = 0; k < {sgk}u; k++) a += red[{}u + (rgi * {sgk}u + k) * 32u + lane]; f{r}_{t} = a; pp[(sl * {mt}u + {t}u) * {n}u + row{r}] = a; }}", (r * mt + t) * nt).unwrap();
            }
        }
        s += "  }\n";
        s += "  threadgroup uint is_last[1];\n  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";
        s += "  if (tid == 0u) {\n    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n";
        s += "    const uint done = atomic_fetch_add_explicit(ctr + rt, 1u, memory_order_relaxed) + 1u;\n    is_last[0] = (done == 2u) ? 1u : 0u;\n";
        s += "    if (is_last[0] != 0u) { atomic_store_explicit(ctr + rt, 0u, memory_order_relaxed); atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }\n  }\n";
        s += "  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n  if (is_last[0] == 0u) return;\n";
        s += "  if (sgl == 0) {\n";
        for r in 0..rm {
            writeln!(s, "    if (row{r} < {}u) {{", c.nv).unwrap();
            for t in 0..mt {
                // fixed order: slice 0 partial + slice 1 partial (own partial from registers, the other from pp)
                writeln!(s, "      {{ const float o = pp[((1u - sl) * {mt}u + {t}u) * {n}u + row{r}]; y0[{t}u * st.z + row{r}] = (sl == 0u) ? (f{r}_{t} + o) : (o + f{r}_{t}); }}").unwrap();
            }
            s += "    }\n";
        }
        s += "  }\n}\n";
        return s;
    }
    s += "  if (sgl == 0) {\n";
    for r in 0..rm {
        writeln!(s, "    if (row{r} < {}u) {{", c.nv).unwrap();
        for t in 0..mt {
            writeln!(s, "      {{ float a = 0.0f; for (uint k = 0; k < {sgk}u; k++) a += red[{}u + (rgi * {sgk}u + k) * 32u + lane]; y0[sl * st.w + {t}u * st.z + row{r}] = a; }}", (r * mt + t) * nt).unwrap();
        }
        s += "    }\n";
    }
    s += "  }\n}\n";
    s
}

mod bench;
pub use bench::bench;
