//! Route A dense tier: Four-Russians 3-bit GEMV (Track 8 t8_a2 FRT, big/research_r4_gate1/rk/src/fr_part.rs), q38c form.
//! Weights (transformed space, Track 5 E2 export): symmetric uniform 3-bit codes k in 0..7, w' = 36 d (k - 3.5), one f16 d
//! per 128-group; inputs x' = blockdiag(H_128) (sign * x) produced by the upstream kernel (fused FWHT).
//!   sum_e (k_e - 3.5) x_e = sum_b 2^b T[nib_b(e..e+3)],  T[m] = 1/2 sum_{i<4} (m_i ? +x_i : -x_i)   (4 weights per lookup)
//! Layout (chunk-major, lane = row): plane words P_b[c * N + row] (bit 4g+i = bit b of the code of weight 32c + 4g + i),
//! three planes back to back (P_b at b * NC * N), d at [(c / (gs/32)) * N + row] (f16; gs = 128, K = 320: 64).
//! TG = RG row groups of 32 rows x SGK simdgroups (K split inside the TG), the slice tables (KK/4 x 16 floats) built once per
//! TG in threadgroup memory; grid = RT x KS (KS K-slices -> partials y[sl * N + row], summed in fixed order by k_frsum).
use std::fmt::Write;

#[derive(Clone, Copy, Debug)]
/// planes 3: symmetric uniform 3-bit (route A, d f16 per gs, optional in-kernel rotation hb); planes 4: MLX affine aff4g64
/// (FRT4a, Track 8 t8_a2b: w = s q + b, unsigned table U[m] = sum_{i in m} x_i plus per-chunk sum(x); s|b = bf16 pair u32 per 64)
/// ht: half-precision subset tables (Q38_FRT_HT=1: K = 2560 / 640 sites then run unsplit, ks = 1, no partials / k_frsum)
/// xm: token count of the K-sliced input layout (M tokens: slice sl of token t at x + (sl * xm + t) * K / KS, partials to
/// y[(sl * xm + t) * N + row]; the caller offsets x / y by token t; xm = 1: the plain M = 1 layout)
pub struct Cfg {
    pub k: usize,
    pub n: usize,
    pub ks: usize,
    pub rg: usize,
    pub sgk: usize,
    pub gs: usize,
    pub hb: usize,
    pub planes: usize,
    pub ht: bool,
    pub xm: usize,
}
impl Cfg {
    pub fn name(&self) -> String {
        format!(
            "k_frt{}_k{}_n{}_ks{}_rg{}_sg{}_g{}_h{}{}{}",
            self.planes,
            self.k,
            self.n,
            self.ks,
            self.rg,
            self.sgk,
            self.gs,
            self.hb,
            if self.ht { "_ht" } else { "" },
            if self.xm > 1 {
                format!("_x{}", self.xm)
            } else {
                String::new()
            }
        )
    }
    pub fn tgs(&self) -> usize {
        self.n / (32 * self.rg) * self.ks
    }
    pub fn threads(&self) -> usize {
        32 * self.rg * self.sgk
    }
}

/// q38c site shapes (route A): rows / K of the rotated GEMVs
pub fn cfg_for(k: usize, n: usize, planes: usize) -> Cfg {
    // K split so the per-TG table (K/KS x 4 floats) stays <= 16 KB and there are >= ~160 threadgroups
    let ht = std::env::var("Q38_FRT_HT")
        .map(|v| v != "0")
        .unwrap_or(false);
    let ks = match k {
        10240 => 10,
        6144 => 6,
        2560 => {
            if ht {
                1
            } else if n >= 10240 {
                2
            } else {
                4
            }
        }
        640 => {
            if ht {
                1
            } else {
                5
            }
        }
        _ => 1,
    };
    // Q38_FRT_RG: row groups (of 32 rows) per threadgroup sharing one table, where the rows divide
    let rgw: usize = std::env::var("Q38_FRT_RG")
        .map(|v| v.parse().unwrap())
        .unwrap_or(2);
    let rg = if n % (32 * rgw) == 0 {
        rgw
    } else if n % 64 == 0 {
        2
    } else {
        1
    };
    let sgk = (k / ks / 32).min(8);
    if planes == 4 {
        return Cfg {
            k,
            n,
            ks,
            rg,
            sgk,
            gs: 64,
            hb: 0,
            planes,
            ht,
            xm: 1,
        };
    }
    let gs = if k % 128 == 0 { 128 } else { 64 };
    Cfg {
        k,
        n,
        ks,
        rg,
        sgk,
        gs,
        hb: gs,
        planes: 3,
        ht,
        xm: 1,
    }
}

pub fn kernel(c: &Cfg) -> String {
    let (kk, n, rg, sgk) = (c.k / c.ks, c.n, c.rg, c.sgk);
    assert!(c.k % c.ks == 0 && kk % c.gs == 0, "slice {kk}");
    assert!(n % (32 * rg) == 0, "rows {n} / {}", 32 * rg);
    let ncs = kk / 32;
    let nct = c.k / 32;
    let nt = c.threads();
    let cpg = c.gs / 32;
    let nm = c.name();
    let aff = c.planes == 4;
    let np = c.planes;
    assert!(np == 3 || (aff && c.hb == 0 && c.gs == 64));
    let mut s = String::new();
    writeln!(s, "kernel void {nm}(device const uint* P [[buffer(0)]], device const {} * sc [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const float* sgn [[buffer(4)]],", if aff { "uint" } else { "half" }).unwrap();
    writeln!(s, "  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{").unwrap();
    writeln!(s, "  const uint RT = {n}u / {}u, sl = tg / RT, rt = tg - sl * RT, rgi = sg / {sgk}u, sgl = sg - rgi * {sgk}u, row = (rt * {rg}u + rgi) * 32u + lane, c0 = sl * {ncs}u;", 32 * rg).unwrap();
    writeln!(s, "  device const float* x = x0 + sl * {}u;", kk * c.xm).unwrap();
    for b in 0..np {
        writeln!(s, "  device const uint* P{b} = P + {}u;", b * nct * n).unwrap();
    }
    let tt = if c.ht { "half" } else { "float" };
    writeln!(s, "  threadgroup {tt} T[{}];", kk * 4).unwrap();
    // in-prologue rotation x' = blockdiag(H_hb)(sign * x) of this TG's K slice (hb = 0: x already rotated)
    let (xsrc, half) = if c.hb > 0 {
        assert!(kk % c.hb == 0 && c.hb.is_power_of_two());
        writeln!(s, "  threadgroup float xs[{kk}];").unwrap();
        if std::env::var("Q38_FRT_TGFWHT").is_ok() {
            // reference form: 7 threadgroup-memory butterfly stages
            writeln!(
                s,
                "  for (uint i = tid; i < {kk}u; i += {nt}u) xs[i] = x[i] * sgn[sl * {kk}u + i];"
            )
            .unwrap();
            let mut h = 1;
            while h < c.hb {
                writeln!(s, "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (uint p = tid; p < {}u; p += {nt}u) {{ const uint i = (p / {h}u) * {}u + p % {h}u; const float a = xs[i], b = xs[i + {h}u]; xs[i] = a + b; xs[i + {h}u] = a - b; }}", kk / 2, 2 * h).unwrap();
                h *= 2;
            }
        } else {
            // simdgroup form: lane l holds elements 4l..4l+3 of a 128-element span (hb / 4 lanes per block): butterflies with
            // stride 1, 2 in registers, strides 4 .. hb/2 by simd_shuffle_xor (lane masks 1 .. hb/8); no barrier until the end
            assert!(kk % 128 == 0 || kk == 320, "slice {kk}");
            let nsg = nt / 32;
            writeln!(s, "  for (uint b0 = sg * 128u; b0 < {kk}u; b0 += {}u) {{ if (b0 + 4u * lane < {kk}u) {{", nsg * 128).unwrap();
            writeln!(s, "    const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)(x + e0) * *(device const float4*)(sgn + sl * {kk}u + e0);").unwrap();
            s += "    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n";
            let mut m = 1;
            while 4 * m < c.hb {
                writeln!(s, "    {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
                m *= 2;
            }
            s += "    *(threadgroup float4*)(xs + e0) = v; } }\n";
        }
        s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        ("xs", format!("{:.9e}f", 0.5 / (c.hb as f64).sqrt()))
    } else {
        ("x", "0.5f".to_string())
    };
    writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ const uint g = e >> 4, m = e & 15u; {} const float* xp = {xsrc} + 4u * g;", kk * 4, if c.hb > 0 { "threadgroup" } else { "device" }).unwrap();
    if aff {
        // unsigned subset sums (same expression order as Track 8 fr2_msl) + the slice's 32-chunk sums of x
        writeln!(s, "    T[e] = {tt}((((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f)) + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f))); }}").unwrap();
        writeln!(s, "  threadgroup float XS[{ncs}];\n  for (uint c = tid; c < {ncs}u; c += {nt}u) {{ device const float4* xp = (device const float4*)(x + c * 32u);").unwrap();
        s += "    float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7])); XS[c] = (a.x + a.y) + (a.z + a.w); }\n";
    } else {
        writeln!(s, "    T[e] = {tt}({half} * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]))); }}").unwrap();
    }
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  float acc = 0.0f;\n";
    writeln!(s, "  for (uint c = sgl; c < {ncs}u; c += {sgk}u) {{").unwrap();
    s += "    const uint cg = c0 + c;";
    for b in 0..np {
        write!(s, " const uint p{b} = P{b}[cg * {n}u + row];").unwrap();
    }
    if aff {
        writeln!(s, "\n    const uint sbv = sc[(cg >> 1) * {n}u + row]; const float s = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);").unwrap();
    } else {
        writeln!(
            s,
            "\n    const float s = 36.0f * float(sc[(cg / {cpg}u) * {n}u + row]);"
        )
        .unwrap();
    }
    s += "    float d = 0.0f;\n";
    for g in 0..8 {
        let sh = 4 * g;
        let nb = |p: &str| {
            if sh == 0 {
                format!("({p} & 15u)")
            } else {
                format!("(({p} >> {sh}u) & 15u)")
            }
        };
        let mut e = format!("float(t[{}])", nb("p0"));
        for b in 1..np {
            e = format!(
                "fma({}.0f, float(t[{}]), {e})",
                1 << b,
                nb(&format!("p{b}"))
            );
        }
        writeln!(
            s,
            "    {{ threadgroup const {tt}* t = T + (c * 8u + {g}u) * 16u; d += {e}; }}"
        )
        .unwrap();
    }
    s += if aff {
        "    acc = fma(s, d, fma(bb, XS[c], acc));\n  }\n"
    } else {
        "    acc = fma(s, d, acc);\n  }\n"
    };
    // the rotation buffer xs is dead after the table build: reuse it for the cross-simdgroup reduction when it is large enough
    if c.hb > 0 && kk >= nt {
        writeln!(s, "  threadgroup float* red = xs;").unwrap();
    } else {
        writeln!(s, "  threadgroup float red[{nt}];").unwrap();
    }
    writeln!(
        s,
        "  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);"
    )
    .unwrap();
    writeln!(s, "  if (sgl == 0) {{ float a = 0.0f; for (uint k = 0; k < {sgk}u; k++) a += red[(rgi * {sgk}u + k) * 32u + lane]; y0[sl * {}u + row] = a; }}\n}}", n * c.xm).unwrap();
    s
}

/// y[r] = sum over KS slice partials (fixed order); grid ceil(N / 256) x 256
pub fn sum_kernel() -> String {
    "kernel void k_frsum(device const float* p [[buffer(0)]], device float* y [[buffer(1)]], constant uint2& nk [[buffer(2)]], uint r [[thread_position_in_grid]]) {\n  if (r < nk.x) { float a = 0.0f; for (uint s = 0; s < nk.y; s++) a += p[s * nk.x + r]; y[r] = a; }\n}\n".into()
}

/// FRT4a layout pass of an MLX affine 4-bit matrix: q u32 [N][K/8] (weight e = nibble e % 8 of word e / 8), s / b bf16 [N][K/64]
/// -> (planes u32 [4][K/32][N], s|b u32 [K/64][N] (s low half, b high half: the q38c sb convention))
pub fn pack4(q: &[u32], sc: &[u16], bi: &[u16], n: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let (nc, ng) = (k / 32, k / 64);
    let mut p = vec![0u32; 4 * nc * n];
    for r in 0..n {
        for c in 0..nc {
            for w in 0..4 {
                let u = q[r * (k / 8) + c * 4 + w];
                for j in 0..8 {
                    let v = (u >> (4 * j)) & 15;
                    let i = (w * 8 + j) as u32;
                    for b in 0..4 {
                        p[b * nc * n + c * n + r] |= ((v >> b) & 1) << i;
                    }
                }
            }
        }
    }
    let mut sb = vec![0u32; ng * n];
    for r in 0..n {
        for g in 0..ng {
            sb[g * n + r] = sc[r * ng + g] as u32 | (bi[r * ng + g] as u32) << 16;
        }
    }
    (p, sb)
}

/// host-side layout pass: codes [N][K] (0..7) + d [N][K/128] (f16 bits) -> (planes u32 [3][K/32][N], d chunk-major [K/128][N])
pub fn pack(codes: &[u8], d: &[u16], n: usize, k: usize, gs: usize) -> (Vec<u32>, Vec<u16>) {
    let nc = k / 32;
    let mut p = vec![0u32; 3 * nc * n];
    for r in 0..n {
        for c in 0..nc {
            for i in 0..32 {
                let q = codes[r * k + c * 32 + i] as u32;
                for b in 0..3 {
                    p[b * nc * n + c * n + r] |= ((q >> b) & 1) << i;
                }
            }
        }
    }
    let ng = k / gs;
    let mut dd = vec![0u16; ng * n];
    for r in 0..n {
        for g in 0..ng {
            dd[g * n + r] = d[r * ng + g];
        }
    }
    (p, dd)
}

/// f32 -> f16 bits (round to nearest even; normal range, as the exported d values are)
pub fn f2h(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7fffff;
    if e <= 0 {
        return s;
    }
    let (mut h, r) = (((e as u32) << 10) | (m >> 13), m & 0x1fff);
    if r > 0x1000 || (r == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    s | h as u16
}
pub fn h2f(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        return f32::from_bits(s)
            + if m == 0 {
                0.0
            } else {
                (m as f32) * 2f32.powi(-24) * if s != 0 { -1.0 } else { 1.0 }
            };
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

/// in-place normalized FWHT (Sylvester natural order, = xf.had(n) @ v)
pub fn fwht(v: &mut [f64]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f64).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}
