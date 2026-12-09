//! q38c-local M-token A8 GEMV body for the MTP verify step (M = 2), per-lane arithmetic IDENTICAL to
//! metalkern::affine's A8 body (lane l owns the 16-byte chunks l, l+32, ..; d = 4-way float4 fma chain;
//! a = fma(s, d, fma(b, XT, a)); simd_sum), so its rows are bit-identical to the M = 1 body.
//! Difference: the x chunk sums XT of the non-resident x units are computed ONCE per threadgroup (prologue into
//! threadgroup memory, same expression ((X0 + X1) + X2) + X3 -> (x + y) + (z + w)) instead of once per row group:
//! at K = 2560, M = 2 only 2 of the 5 x units fit in registers, and re-summing the other 3 units per row cost
//! ~90 of ~400 ALU ops per row group.
use crate::metalkern::affine::xres_units;
use crate::metalkern::affine::Aff;

pub fn name(k: usize, m: usize, r: usize, xu: usize) -> String {
    format!("q38m_a8_k{k}_m{m}_r{r}_x{xu}")
}

/// (body name, MSL). `xu`: resident x units (None = metalkern's rule)
pub fn body(k: usize, m: usize, r: usize, xu: Option<usize>) -> (String, String) {
    let a = Aff::A8;
    let gs = 64;
    let qb = a.row_qbytes(k);
    let wpc = a.wpc();
    let cpg = gs / wpc;
    let ng = k / gs;
    let nch = qb / 16;
    let u_n = nch.div_ceil(32);
    let xu = xu.unwrap_or_else(|| xres_units(a, k, m)).min(u_n);
    let nv = wpc / 4;
    let nm = name(k, m, r, xu);
    let mut s = String::new();
    let mut l = |x: String| {
        s += &x;
        s += "\n";
    };
    l(format!("inline void {nm}(device const uchar* qs, device const uint* sb, device const float* x, device float* y,"));
    l("    uint rows, uint sgid, uint nsg, uint lane, threadgroup const float* XTS) {".into());
    l(format!(
        "  const uint K = {k}, QB = {qb}, NG = {ng}, R = {r};"
    ));
    l("  uint nrg = rows / R;".into());
    let emit_x = |l: &mut dyn FnMut(String), t: usize, sfx: &str, decl: bool| {
        let f4 = if decl { "float4 " } else { "" };
        for v in 0..nv {
            l(format!(
                "    {f4}X{t}_{v}{sfx} = ((device const float4*)(x + {t} * K + {wpc} * c))[{v}];"
            ));
        }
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
            l(format!("    XT{t}_u{u} = XTS[{t} * {nch} + c];"));
        }
        l("  }".into());
    }
    for u in 0..u_n {
        for i in 0..r {
            l(format!("  uint4 W{i}_{u}; uint SB{i}_{u};"));
        }
    }
    l("  for (uint g = sgid; g < nrg; g += nsg) {".into());
    l("    device const uchar* qb_ = qs + (ulong)(g * R) * QB; device const uint* sbb_ = sb + (ulong)(g * R) * NG;".into());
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
                l(format!("    float XT{t} = XTS[{t} * {nch} + c];"));
                emit_x(&mut l, t, "", true);
            }
        }
        for i in 0..r {
            l(format!("    {{ uint4 w = W{i}_{u}; uint sbv = SB{i}_{u}; float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);"));
            for (v, cc) in ["x", "y", "z", "w"].iter().enumerate() {
                l(format!(
                    "    float4 Q{v} = float4(as_type<uchar4>(w.{cc}));"
                ));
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
    (nm, s)
}

/// plain wrapper (all rows) with the XT prologue: 256-thread threadgroups
pub fn wrapper(kname: &str, body: &str, k: usize, m: usize, rows: usize) -> String {
    let nch = k / 16;
    format!(
        r#"kernel void {kname}(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsgt [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {{
  threadgroup float XTS[{m} * {nch}];
  for (uint i = tid; i < {m}u * {nch}u; i += 32u * nsgt) {{
    const uint t = i / {nch}u, c = i % {nch}u;
    device const float4* xp = (device const float4*)(x + t * {k}u + 16u * c);
    const float4 st_ = ((xp[0] + xp[1]) + xp[2]) + xp[3];
    XTS[i] = (st_.x + st_.y) + (st_.z + st_.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {body}(qs, sb, x, y, {rows}u, tg * nsgt + sg, ntg * nsgt, lane, XTS);
}}
"#
    )
}
