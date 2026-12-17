//! MLX affine GEMV bodies ("apgemv") for the big model (q38c): w = s*q + b per group of `gs` weights,
//! q unsigned (8-bit: 0..255, 4-bit: 0..15), s and b bf16.
//!
//! Layout (thread 1's `big/q38c/src/layout.rs`, unchanged):
//! * `qs`: row-major, rows of K*bits/8 bytes, 16-byte aligned rows. 4-bit: inside every u32 the low nibbles hold elements
//!   0..3 and the high nibbles 4..7, so `w & 0x0f0f0f0f` / `(w >> 4) & 0x0f0f0f0f` give two x-ordered uchar4.
//! * `sb`: one u32 per (row, group) = s_bf16 | b_bf16 << 16, row-major [rows][K/gs].
//!
//! Body = the pgemv design and contract: simdgroup `sgid` of `nsg` takes row groups sgid, sgid+nsg, ... (R rows each),
//! lane l owns 16-byte chunks l, l+32, ..., all chunk loads of the row group are issued first, x-resident when it fits.
//! Per (row, chunk): d = Σ q·x over the chunk (4-way float4 fma chain), Σx over the chunk is shared by the R rows, and
//! `a = fma(s, d, fma(b, Σx, a))`. Results are bit-identical across M (spec/MTP verify) and across R / grid.
//!
//! Signature (plain):  `inline void NAME(device const uchar* qs, device const uint* sb, device const float* x, device float* y,`
//!                     `    uint rows, uint sgid, uint nsg, uint lane) {`
//! Signature (gather): `inline void NAME(device const uchar* qs, device const uint* sb, device const uint* eids, device const float* x, device float* y,`
//!                     `    uint rows, uint sgid, uint nsg, uint lane) {`
//!   Virtual row v lives in block e = v / RPB (RPB rows per block, compile-time) at local row v % RPB of expert eids[e];
//!   expert ex's matrix starts at qs + ex * EQB bytes and sb + ex * ESB words. R must divide RPB.
//! Unchanged from pgemv: the `  uint nrg = rows / R;` line, the `  }\n}\n` ending, and the store line
//! `    { float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }`.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aff {
    A8,
    A4,
}
impl Aff {
    pub fn bits(self) -> usize {
        match self {
            Aff::A8 => 8,
            Aff::A4 => 4,
        }
    }
    /// weights per 16-byte chunk
    pub fn wpc(self) -> usize {
        128 / self.bits()
    }
    pub fn row_qbytes(self, k: usize) -> usize {
        k * self.bits() / 8
    }
    fn tag(self) -> &'static str {
        match self {
            Aff::A8 => "a8",
            Aff::A4 => "a4",
        }
    }
}

/// one body variant
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AOpts {
    pub rows: usize, // R rows per row group
    pub gs: usize,   // quantization group size (64 for this model)
    /// gathered rows: Some((RPB, EQB, ESB)) = rows per block, qs bytes and sb words per expert matrix
    pub gather: Option<(usize, usize, usize)>,
}

/// Resident-input (`xres`) codegen policy for affine GEMV bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XresPolicy {
    /// Inherit ambient `PGEMV_XRES` (`"0"` disables resident `x`; unset or any other value enables).
    Inherit,
    /// Force resident `x` enabled regardless of `PGEMV_XRES`.
    Enabled,
    /// Force resident `x` disabled regardless of `PGEMV_XRES`.
    Disabled,
}

impl XresPolicy {
    /// Map an optional override string (`Q38_M2_XRES`, `Q38_A4_XRES`) to an explicit policy.
    ///
    /// - `None` (absent / non-Unicode) -> [`Self::Inherit`]
    /// - `Some("0")` -> [`Self::Disabled`]
    /// - `Some("")` or any other string -> [`Self::Enabled`]
    pub fn from_override_str(val: Option<&str>) -> Self {
        match val {
            None => Self::Inherit,
            Some("0") => Self::Disabled,
            Some(_) => Self::Enabled,
        }
    }
}

/// resident x floats per lane budget (same rule as pgemv)
pub const AUTO_XRES_FLOATS: usize = 64;
pub fn xres_units_with(a: Aff, k: usize, m: usize, xres: XresPolicy) -> usize {
    let disabled = match xres {
        XresPolicy::Inherit => std::env::var("PGEMV_XRES")
            .map(|v| v == "0")
            .unwrap_or(false),
        XresPolicy::Enabled => false,
        XresPolicy::Disabled => true,
    };
    if disabled {
        return 0;
    }
    (a.row_qbytes(k) / 16)
        .div_ceil(32)
        .min(AUTO_XRES_FLOATS / (a.wpc() * m))
}
pub fn xres_units(a: Aff, k: usize, m: usize) -> usize {
    xres_units_with(a, k, m, XresPolicy::Inherit)
}

pub fn body_name(a: Aff, k: usize, m: usize, o: &AOpts) -> String {
    format!(
        "apgemv_{}_k{}_g{}_m{}_r{}{}",
        a.tag(),
        k,
        o.gs,
        m,
        o.rows,
        match o.gather {
            Some((rpb, _, _)) => format!("_gx{rpb}"),
            None => String::new(),
        }
    )
}

#[allow(clippy::too_many_lines)]
pub fn msl_body_with(a: Aff, k: usize, m: usize, o: &AOpts, xres: XresPolicy) -> String {
    let r = o.rows;
    let qb = a.row_qbytes(k);
    assert!(qb.is_multiple_of(16), "row bytes {qb} not a multiple of 16");
    let wpc = a.wpc();
    assert!(
        o.gs.is_multiple_of(wpc) && k.is_multiple_of(o.gs),
        "group size"
    );
    let cpg = o.gs / wpc;
    let ng = k / o.gs;
    let nch = qb / 16;
    let u_n = nch.div_ceil(32);
    let xu = xres_units_with(a, k, m, xres);
    let nv = wpc / 4; // float4 per chunk
    if let Some((rpb, _, _)) = o.gather {
        assert!(rpb % r == 0, "R must divide rows per block")
    }
    let name = body_name(a, k, m, o);
    let mut s = String::new();
    let mut l = |x: String| {
        s += &x;
        s += "\n";
    };
    l(format!(
        "/// MLX affine {}-bit g{} GEMV, K={k}, M={m}, R={r}{}: y[t*rows + row]",
        a.bits(),
        o.gs,
        if o.gather.is_some() {
            ", gathered rows"
        } else {
            ""
        }
    ));
    if o.gather.is_some() {
        l(format!("inline void {name}(device const uchar* qs, device const uint* sb, device const uint* eids, device const float* x, device float* y,"));
    } else {
        l(format!("inline void {name}(device const uchar* qs, device const uint* sb, device const float* x, device float* y,"));
    }
    l("    uint rows, uint sgid, uint nsg, uint lane) {".into());
    l(format!(
        "  const uint K = {k}, QB = {qb}, NG = {ng}, R = {r};"
    ));
    l("  uint nrg = rows / R;".into());
    // x (per unit u, token t): X{t}_{v}{sfx} float4 and XT{t}{sfx} = chunk sum
    let emit_x = |l: &mut dyn FnMut(String), t: usize, sfx: &str, decl: bool| {
        let f4 = if decl { "float4 " } else { "" };
        for v in 0..nv {
            l(format!(
                "    {f4}X{t}_{v}{sfx} = ((device const float4*)(x + {t} * K + {wpc} * c))[{v}];"
            ));
        }
        let mut sx = format!("X{t}_0{sfx}");
        for v in 1..nv {
            sx = format!("({sx} + X{t}_{v}{sfx})");
        }
        l(format!(
            "    {{ float4 st_ = {sx}; XT{t}{sfx} = (st_.x + st_.y) + (st_.z + st_.w); }}"
        ));
    };
    for u in 0..xu {
        for t in 0..m {
            l(format!(
                "  float4 {}; float XT{t}_u{u};",
                (0..nv)
                    .map(|v| format!("X{t}_{v}_u{u}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        l("  {".into());
        l(format!(
            "    uint c = min(lane + {}u, {}u);",
            32 * u,
            nch - 1
        ));
        for t in 0..m {
            emit_x(&mut l, t, &format!("_u{u}"), false);
        }
        l("  }".into());
    }
    for u in 0..u_n {
        for i in 0..r {
            l(format!("  uint4 W{i}_{u}; uint SB{i}_{u};"));
        }
    }
    l("  for (uint g = sgid; g < nrg; g += nsg) {".into());
    // row-group base pointers
    match o.gather {
        Some((rpb, eqb, esb)) => {
            l(format!("    uint v0_ = g * R, e_ = v0_ / {rpb}u, lr_ = v0_ - e_ * {rpb}u; ulong ex_ = (ulong)eids[e_];"));
            l(format!("    device const uchar* qb_ = qs + ex_ * {eqb}ul + (ulong)lr_ * QB; device const uint* sbb_ = sb + ex_ * {esb}ul + (ulong)lr_ * NG;"));
        }
        None => l("    device const uchar* qb_ = qs + (ulong)(g * R) * QB; device const uint* sbb_ = sb + (ulong)(g * R) * NG;".into()),
    }
    for u in 0..u_n {
        l(format!(
            "    {{ uint c{u} = min(lane + {}u, {}u);",
            32 * u,
            nch - 1
        ));
        for i in 0..r {
            l(format!("      W{i}_{u} = ((device const uint4*)(qb_ + {i} * QB + 16 * c{u}))[0]; SB{i}_{u} = sbb_[{i} * NG + c{u} / {cpg}u];"));
        }
        l("    }".into());
    }
    for i in 0..r {
        for t in 0..m {
            l(format!("    float a{i}_{t} = 0.0f;"));
        }
    }
    for u in 0..u_n {
        let partial = (u + 1) * 32 > nch;
        let res = u < xu;
        let sfx = if res { format!("_u{u}") } else { String::new() };
        l("    {".into());
        if partial {
            l(format!("    bool ok = (lane + {}u) < {nch}u;", 32 * u));
        }
        if !res {
            l(format!(
                "    uint c = min(lane + {}u, {}u);",
                32 * u,
                nch - 1
            ));
            for t in 0..m {
                l(format!("    float XT{t};"));
                emit_x(&mut l, t, "", true);
            }
        }
        for i in 0..r {
            l(format!("    {{ uint4 w = W{i}_{u}; uint sbv = SB{i}_{u}; float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);"));
            match a {
                Aff::A8 => {
                    for (v, cc) in ["x", "y", "z", "w"].iter().enumerate() {
                        l(format!(
                            "    float4 Q{v} = float4(as_type<uchar4>(w.{cc}));"
                        ));
                    }
                }
                Aff::A4 => {
                    for (j, cc) in ["x", "y", "z", "w"].iter().enumerate() {
                        l(format!("    float4 Q{} = float4(as_type<uchar4>(w.{cc} & 0x0f0f0f0fu)), Q{} = float4(as_type<uchar4>((w.{cc} >> 4) & 0x0f0f0f0fu));", 2 * j, 2 * j + 1));
                    }
                }
            }
            for t in 0..m {
                let mut e = String::from("float4(0.0f)");
                for v in 0..nv {
                    e = format!("fma(Q{v}, X{t}_{v}{sfx}, {e})");
                }
                l(format!(
                    "    {{ float4 s4 = {e}; float d = (s4.x + s4.y) + (s4.z + s4.w);"
                ));
                if partial {
                    l(format!("      a{i}_{t} = ok ? fma(sc, d, fma(bi, XT{t}{sfx}, a{i}_{t})) : a{i}_{t}; }}"));
                } else {
                    l(format!(
                        "      a{i}_{t} = fma(sc, d, fma(bi, XT{t}{sfx}, a{i}_{t})); }}"
                    ));
                }
            }
            l("    }".into());
        }
        l("    }".into());
    }
    for i in 0..r {
        for t in 0..m {
            l(format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}"));
        }
    }
    l("  }".into());
    l("}".into());
    s
}

#[allow(dead_code)]
pub fn msl_body(a: Aff, k: usize, m: usize, o: &AOpts) -> String {
    msl_body_with(a, k, m, o, XresPolicy::Inherit)
}

/// MSL of the bodies for (fmt, K, M) combinations with one AOpts and explicit `XresPolicy`.
pub fn bodies_source_with(
    fmts: &[Aff],
    ks: &[usize],
    ms: &[usize],
    o: &AOpts,
    xres: XresPolicy,
) -> String {
    let mut s = String::new();
    for &a in fmts {
        for &k in ks {
            for &m in ms {
                s += &msl_body_with(a, k, m, o, xres);
            }
        }
    }
    s
}

/// MSL of the bodies for (fmt, K, M) combinations with one AOpts
pub fn bodies_source(fmts: &[Aff], ks: &[usize], ms: &[usize], o: &AOpts) -> String {
    bodies_source_with(fmts, ks, ms, o, XresPolicy::Inherit)
}

#[cfg(test)]
mod contract {
    use super::*;
    #[test]
    fn affine_contract() {
        for a in [Aff::A8, Aff::A4] {
            for k in [320usize, 640, 2048, 2560] {
                for m in [1usize, 2] {
                    for r in [1usize, 2, 4] {
                        for gather in [None, Some((1280usize, 1usize << 20, 1usize << 16))] {
                            let o = AOpts {
                                rows: r,
                                gs: 64,
                                gather,
                            };
                            let src = msl_body(a, k, m, &o);
                            let n = body_name(a, k, m, &o);
                            let x = if gather.is_some() {
                                "device const uint* eids, "
                            } else {
                                ""
                            };
                            assert!(src.contains(&format!("inline void {n}(device const uchar* qs, device const uint* sb, {x}device const float* x, device float* y,\n    uint rows, uint sgid, uint nsg, uint lane) {{")));
                            assert!(
                                src.contains("  uint nrg = rows / R;\n")
                                    && src.ends_with("  }\n}\n")
                            );
                            for i in 0..r {
                                for t in 0..m {
                                    assert!(src.contains(&format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}")));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn xres_policy_mapping_and_explicit_body_generation() {
        assert_eq!(XresPolicy::from_override_str(None), XresPolicy::Inherit);
        assert_eq!(
            XresPolicy::from_override_str(Some("0")),
            XresPolicy::Disabled
        );
        assert_eq!(XresPolicy::from_override_str(Some("")), XresPolicy::Enabled);
        assert_eq!(
            XresPolicy::from_override_str(Some("1")),
            XresPolicy::Enabled
        );
        assert_eq!(
            XresPolicy::from_override_str(Some("yes")),
            XresPolicy::Enabled
        );

        let o = AOpts {
            rows: 1,
            gs: 64,
            gather: None,
        };
        assert_eq!(xres_units_with(Aff::A8, 1024, 1, XresPolicy::Disabled), 0);
        assert!(xres_units_with(Aff::A8, 1024, 1, XresPolicy::Enabled) > 0);
        let disabled = bodies_source_with(&[Aff::A8], &[1024], &[1], &o, XresPolicy::Disabled);
        let enabled = bodies_source_with(&[Aff::A8], &[1024], &[1], &o, XresPolicy::Enabled);
        assert!(!disabled.contains("_u0"));
        assert!(enabled.contains("_u0"));
        assert_ne!(disabled, enabled);
        assert_eq!(
            bodies_source(&[Aff::A8], &[1024], &[1], &o),
            bodies_source_with(&[Aff::A8], &[1024], &[1], &o, XresPolicy::Inherit)
        );
    }
}
