//! HC 5->2 (hc2.rs) for M tokens in one pass over the HC weights (MTP verify), BP-SWAR register transpose instead of the
//! subset tables (no 10 KB table per token): Q38_HC2M=1 (M = 1 uses the same kernels, so M = 2 equals two M = 1 steps).
//!   k_hc2m_nd_f{3,4}_m{M}: 80 TGs x 256: grouped RMSNorm + inject partials + down (K = 10240 in 16 slices of 640) per token
//!   k_hc2m_mo_f{3,4}_m{M}: 80 TGs x 256 (f3) / 512 (f4): mid + up + sigmoid mix + inject gates per token
//! Token strides: h / n 4 x 2560, blkp 16 x 4, part 16 x 320, mixed 2560, inj 4 (buffers bound at token 0).
//! Same buffer indices as the hc2.rs kernels; appended to the hc2.rs library (uses its norm_slice / helpers).
use std::fmt::Write;

/// Q38_HC2M_SHFL (default on): the FWHTs of the f3 kernels in simdgroup shuffles instead of barrier-separated stages
pub fn shfl_on() -> bool {
    std::env::var("Q38_HC2M_SHFL")
        .map(|v| v != "0")
        .unwrap_or(true)
}
/// stages hh = 1 (pairs (0,1), (2,3)) and hh = 2 (pairs (0,2), (1,3)) of a lane's 4 consecutive elements
const FWHT4: &str = "    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n";
/// Q38_HC2M_BN (default off: in-model nd M=3 -0.6 us/call, ~0.06 ms/step, M=1 not better): the M tokens' RMSNorm / inject rows and the final reductions batched (one barrier
/// per phase instead of per token; wn / wi loaded once for all tokens); per-token arithmetic unchanged (bit-identical)
pub fn bn_on() -> bool {
    std::env::var("Q38_HC2M_BN")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// norm_slice_640 for mt tokens (h / n_out stride 10240, blkp stride 64, xs stride 640); red[0 .. 8 mt) RMS, red[64 ..) inject
fn norm_m(s: &mut String, mt: usize) {
    s.push_str(
        "  { const uint s_ = sl >> 2, base = s_ * FD + (sl & 3u) * 640u;
",
    );
    for t in 0..mt {
        writeln!(s, "    float ss{t} = 0.0f, ia{t} = 0.0f;").unwrap();
    }
    s.push_str("    for (uint u = 0u; u < 10u; u++) { const uint ix = s_ * FD + tid + 256u * u;");
    for t in 0..mt {
        write!(
            s,
            " {{ float v = h[{}u + ix]; ss{t} += v * v; }}",
            t * 10240
        )
        .unwrap();
    }
    s.push_str(
        " }
",
    );
    for t in 0..mt {
        writeln!(
            s,
            "    ss{t} = simd_sum(ss{t}); if (lane == 0u) red[{}u + sg] = ss{t};",
            t * 8
        )
        .unwrap();
    }
    s.push_str(
        "    threadgroup_barrier(mem_flags::mem_threadgroup);
",
    );
    for t in 0..mt {
        let o = t * 8;
        writeln!(s, "    const float r{t} = rsqrt(((red[{o}u] + red[{}u] + red[{}u] + red[{}u]) + (red[{}u] + red[{}u] + red[{}u] + red[{}u])) / float(FD) + FEPS);", o + 1, o + 2, o + 3, o + 4, o + 5, o + 6, o + 7).unwrap();
    }
    s.push_str("    for (uint i = tid; i < 640u; i += 256u) { const float wnv = bff(wn[base + i]); const float wiv = (rt < 4u) ? bff(wi[rt * FH + base + i]) : 0.0f;
");
    for t in 0..mt {
        writeln!(s, "      {{ float xv = h[{o}u + base + i] * r{t} * wnv; xs[{}u + i] = xv; if (rt == 0u) n_out[{o}u + base + i] = xv; if (rt < 4u) ia{t} += wiv * xv; }}", t * 640, o = t * 10240).unwrap();
    }
    s.push_str(
        "    }
    if (rt < 4u) {",
    );
    for t in 0..mt {
        write!(
            s,
            " ia{t} = simd_sum(ia{t}); if (lane == 0u) red[{}u + sg] = ia{t};",
            64 + t * 8
        )
        .unwrap();
    }
    s.push_str(
        " }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rt < 4u && tid == 0u) {",
    );
    for t in 0..mt {
        let o = 64 + t * 8;
        write!(s, " blkp[{}u + sl * 4u + rt] = (red[{o}u] + red[{}u] + red[{}u] + red[{}u]) + (red[{}u] + red[{}u] + red[{}u] + red[{}u]);", t * 64, o + 1, o + 2, o + 3, o + 4, o + 5, o + 6, o + 7).unwrap();
    }
    s.push_str(
        " }
  }
",
    );
}
pub fn hc2m_on() -> bool {
    std::env::var("Q38_HC2M").map(|v| v != "0").unwrap_or(true)
}
pub fn nd_name(np: usize, mt: usize) -> String {
    format!("k_hc2m_nd_f{np}_m{mt}")
}
pub fn mo_name(np: usize, mt: usize) -> String {
    format!("k_hc2m_mo_f{np}_m{mt}")
}
pub fn mo_threads(np: usize) -> u64 {
    if np == 3 {
        256
    } else {
        512
    }
}

/// transposed x (xp[(c * 4 + b) * M + t] = (lo, hi)) + chunk sums XS[t][c] of nc chunks of 32 per token from src (stride ts)
fn transpose(s: &mut String, mt: usize, nc: usize, nt: usize, src: &str, ts: usize, scale: &str) {
    writeln!(
        s,
        "  for (uint e = tid; e < {}u; e += {nt}u) {{ const uint t = e / {nc}u, c = e - t * {nc}u;",
        mt * nc
    )
    .unwrap();
    writeln!(s, "    threadgroup const float4* xq = (threadgroup const float4*)({src} + t * {ts}u + c * 32u);").unwrap();
    writeln!(s, "    const float4 v0 = xq[0]{scale}, v1 = xq[1]{scale}, v2 = xq[2]{scale}, v3 = xq[3]{scale}, v4 = xq[4]{scale}, v5 = xq[5]{scale}, v6 = xq[6]{scale}, v7 = xq[7]{scale};").unwrap();
    s.push_str("    const float4 s4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)); XS[e] = (s4.x + s4.y) + (s4.z + s4.w);\n");
    for (b, comp) in ["x", "y", "z", "w"].iter().enumerate() {
        writeln!(s, "    {{ const uint base = ((c * 4u + {b}u) * {mt}u + t) * 2u; xp[base] = float4(v0.{comp}, v2.{comp}, v4.{comp}, v6.{comp}); xp[base + 1u] = float4(v1.{comp}, v3.{comp}, v5.{comp}, v7.{comp}); }}").unwrap();
    }
    s.push_str("  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}

/// one chunk c (local, transposed x) of rows `row`: planes at P + b * pstride + cg * nrow + row -> acc{t}
fn chunk(s: &mut String, mt: usize, np: usize, nrow: &str, pstride: &str, scale_expr: &str) {
    for b in 0..np {
        writeln!(
            s,
            "    const uint p{b} = P[{b}u * {pstride} + cg * {nrow} + row];"
        )
        .unwrap();
    }
    s.push_str(scale_expr);
    for t in 0..mt {
        writeln!(s, "    float4 d{t} = float4(0.0f);").unwrap();
    }
    for b in 0..4 {
        let sh = if b == 0 {
            String::new()
        } else {
            format!(" >> {b}u")
        };
        let mut e = format!("((p0{sh}) & 0x11111111u)");
        for p in 1..np {
            e = format!("{e} | (((p{p}{sh}) & 0x11111111u) << {p}u)");
        }
        writeln!(s, "    {{ const uint nib = {e};").unwrap();
        s.push_str("      const float4 qlo = float4(as_type<uchar4>(nib & 0x0F0F0F0Fu)), qhi = float4(as_type<uchar4>((nib >> 4u) & 0x0F0F0F0Fu));\n");
        writeln!(
            s,
            "      threadgroup const float4* xb = xp + (c * 4u + {b}u) * {}u;",
            2 * mt
        )
        .unwrap();
        for t in 0..mt {
            writeln!(
                s,
                "      d{t} = fma(qlo, xb[{}u], fma(qhi, xb[{}u], d{t}));",
                2 * t,
                2 * t + 1
            )
            .unwrap();
        }
        s.push_str("    }\n");
    }
}
fn chunk_acc(s: &mut String, mt: usize, np: usize, nc: usize) {
    for t in 0..mt {
        writeln!(
            s,
            "    {{ const float dt = (d{t}.x + d{t}.y) + (d{t}.z + d{t}.w), xs = XS[{}u + c];",
            t * nc
        )
        .unwrap();
        if np == 4 {
            writeln!(s, "      acc{t} = fma(sc, dt, fma(bb, xs, acc{t})); }}").unwrap();
        } else {
            writeln!(s, "      acc{t} = fma(sc, fma(-3.5f, xs, dt), acc{t}); }}").unwrap();
        }
    }
}

pub fn nd(np: usize, mt: usize) -> String {
    let mut s = String::new();
    let (wt, extra, o) = if np == 3 {
        ("half", "device const float* sgn [[buffer(5)]], ", 6)
    } else {
        ("uint", "", 5)
    };
    writeln!(s, "kernel void {}(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]], device const ushort* wi [[buffer(2)]],", nd_name(np, mt)).unwrap();
    writeln!(s, "    device const uint* P [[buffer(3)]], device const {wt}* W [[buffer(4)]], {extra}device float* n_out [[buffer({o})]], device float* blkp [[buffer({})]], device float* part [[buffer({})]],", o + 1, o + 2).unwrap();
    s.push_str("    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n");
    s.push_str("  const uint sl = tg / 5u, rt = tg - sl * 5u, rgi = sg >> 2, sgl = sg & 3u, row = (rt * 2u + rgi) * 32u + lane, c0 = sl * 20u;\n");
    writeln!(
        s,
        "  threadgroup float xs[{}], red[256], XS[{}]; threadgroup float4 xp[{}];",
        640 * mt,
        20 * mt,
        20 * 4 * mt * 2
    )
    .unwrap();
    let bn = bn_on();
    if bn {
        norm_m(&mut s, mt);
    } else {
        for t in 0..mt {
            writeln!(s, "  norm_slice(h + {o}u, wn, wi, n_out + {o}u, blkp + {b}u, xs + {x}u, red, sl, rt, tid, lane, sg);", o = t * 10240, b = t * 64, x = t * 640).unwrap();
        }
    }
    let scale = if np == 3 && shfl_on() {
        // sign + FWHT-128 per simdgroup (block of 128 = 32 lanes x 4): stages 1, 2 in registers, 4 .. 64 by simd_shuffle_xor;
        // same stage order and butterfly operands as the barrier version below (bit-identical), no threadgroup barriers
        writeln!(s, "  for (uint blk = sg; blk < {}u; blk += 8u) {{ const uint t = blk / 5u, bo = (blk - t * 5u) * 128u + lane * 4u;", 5 * mt).unwrap();
        s.push_str("    threadgroup float* xb = xs + t * 640u + bo; device const float* sb = sgn + sl * 640u + bo;\n");
        s.push_str(
            "    float4 v = float4(xb[0] * sb[0], xb[1] * sb[1], xb[2] * sb[2], xb[3] * sb[3]);\n",
        );
        s.push_str(FWHT4);
        s.push_str("    for (uint mk = 1u; mk < 32u; mk <<= 1) { const float4 o = simd_shuffle_xor(v, (ushort)mk); v = (lane & mk) ? o - v : v + o; }\n");
        s.push_str("    xb[0] = v.x; xb[1] = v.y; xb[2] = v.z; xb[3] = v.w;\n  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        " * 0.08838834764831845f"
    } else if np == 3 {
        // sign + FWHT-128 of every token's 640-slice (5 blocks of 128), scaled by 1/sqrt(128) in the transpose
        writeln!(
            s,
            "  for (uint i = tid; i < {}u; i += 256u) xs[i] *= sgn[sl * 640u + i % 640u];",
            640 * mt
        )
        .unwrap();
        s.push_str("  for (uint hh = 1u; hh < 128u; hh <<= 1) {\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        writeln!(s, "    for (uint p = tid; p < {}u; p += 256u) {{ const uint t = p / 320u, q = p - t * 320u, i = t * 640u + (q / hh) * (2u * hh) + (q % hh);", 320 * mt).unwrap();
        s.push_str("      const float a = xs[i], b = xs[i + hh]; xs[i] = a + b; xs[i + hh] = a - b; }\n  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        " * 0.08838834764831845f"
    } else {
        ""
    };
    transpose(&mut s, mt, 20, 256, "xs", 640, scale);
    for t in 0..mt {
        writeln!(s, "  float acc{t} = 0.0f;").unwrap();
    }
    s.push_str("  for (uint c = sgl; c < 20u; c += 4u) {\n    const uint cg = c0 + c;\n");
    let se = if np == 3 {
        "    const float sc = 36.0f * float(W[(cg >> 2) * 320u + row]);\n"
    } else {
        "    const uint sbv = W[(cg >> 1) * 320u + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);\n"
    };
    chunk(&mut s, mt, np, "320u", "102400u", se);
    chunk_acc(&mut s, mt, np, 20);
    s.push_str("  }\n");
    if bn {
        // xs (640 mt floats) is free after the transpose barrier: per-token reduction slots of 256
        for t in 0..mt {
            writeln!(s, "  xs[{}u + sg * 32u + lane] = acc{t};", t * 256).unwrap();
        }
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (sgl == 0u) {\n");
        for t in 0..mt {
            let o = t * 256;
            writeln!(s, "    part[{}u + sl * 320u + row] = (xs[{o}u + (rgi * 4u) * 32u + lane] + xs[{o}u + (rgi * 4u + 1u) * 32u + lane]) + (xs[{o}u + (rgi * 4u + 2u) * 32u + lane] + xs[{o}u + (rgi * 4u + 3u) * 32u + lane]);", t * 5120).unwrap();
        }
        s.push_str("  }\n}\n");
        return s;
    }
    for t in 0..mt {
        writeln!(
            s,
            "  red[sg * 32u + lane] = acc{t}; threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
        writeln!(s, "  if (sgl == 0u) part[{}u + sl * 320u + row] = (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane]) + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);", t * 5120).unwrap();
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    s.push_str("}\n");
    s
}

pub fn mo(np: usize, mt: usize) -> String {
    let mut s = String::new();
    let nk = if np == 3 { 2 } else { 4 }; // K-split simdgroups per stream
    let nt = 32 * 4 * nk;
    let (wt, extra, o) = if np == 3 {
        ("half", "device const float* sgn [[buffer(3)]], ", 4)
    } else {
        ("uint", "", 3)
    };
    writeln!(s, "kernel void {}(device const float* part [[buffer(0)]], device const uint* P [[buffer(1)]], device const {wt}* W [[buffer(2)]], {extra}", mo_name(np, mt)).unwrap();
    writeln!(s, "    device const float* n [[buffer({o})]], device const float* blkp [[buffer({})]], device float* mixed [[buffer({})]], device float* inj [[buffer({})]],", o + 1, o + 2, o + 3).unwrap();
    s.push_str("    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n");
    writeln!(
        s,
        "  threadgroup float m[{}], red[{nt}], XS[{}]; threadgroup float4 xp[{}];",
        320 * mt,
        10 * mt,
        10 * 4 * mt * 2
    )
    .unwrap();
    writeln!(s, "  for (uint i = tid; i < {}u; i += {nt}u) {{ const uint t = i / 320u, j = i - t * 320u; float a = 0.0f; for (uint s = 0u; s < 16u; s++) a += part[t * 5120u + s * 320u + j];", 320 * mt).unwrap();
    writeln!(
        s,
        "    m[i] = siluf(a * 0.25f){}; }}",
        if np == 3 { " * sgn[j]" } else { "" }
    )
    .unwrap();
    let scale = if np == 3 && shfl_on() {
        // FWHT-64 per simdgroup (32 lanes x 2): stage 1 in registers, 2 .. 32 by simd_shuffle_xor (bit-identical, see nd)
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        writeln!(s, "  for (uint blk = sg; blk < {}u; blk += {}u) {{ threadgroup float* mb = m + (blk / 5u) * 320u + (blk % 5u) * 64u + lane * 2u;", 5 * mt, nt / 32).unwrap();
        s.push_str("    float2 v = float2(mb[0], mb[1]); v = float2(v.x + v.y, v.x - v.y);\n");
        s.push_str("    for (uint mk = 1u; mk < 32u; mk <<= 1) { const float2 o = simd_shuffle_xor(v, (ushort)mk); v = (lane & mk) ? o - v : v + o; }\n");
        s.push_str("    mb[0] = v.x; mb[1] = v.y;\n  }\n");
        " * 0.125f"
    } else if np == 3 {
        s.push_str("  for (uint hh = 1u; hh < 64u; hh <<= 1) {\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        writeln!(s, "    for (uint p = tid; p < {}u; p += {nt}u) {{ const uint t = p / 160u, q = p - t * 160u, i = t * 320u + (q / hh) * (2u * hh) + (q % hh);", 160 * mt).unwrap();
        s.push_str(
            "      const float a = m[i], b = m[i + hh]; m[i] = a + b; m[i + hh] = a - b; }\n  }\n",
        );
        " * 0.125f"
    } else {
        ""
    };
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    transpose(&mut s, mt, 10, nt, "m", 320, scale);
    writeln!(
        s,
        "  const uint st = sg / {nk}u, ks = sg - st * {nk}u, row = st * FD + tg * 32u + lane;"
    )
    .unwrap();
    for t in 0..mt {
        writeln!(s, "  float acc{t} = 0.0f;").unwrap();
    }
    writeln!(
        s,
        "  for (uint c = ks; c < 10u; c += {nk}u) {{\n    const uint cg = c;"
    )
    .unwrap();
    let se = if np == 3 {
        "    const float sc = 36.0f * float(W[(cg >> 1) * FH + row]);\n"
    } else {
        "    const uint sbv = W[(cg >> 1) * FH + row]; const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);\n"
    };
    chunk(&mut s, mt, np, "FH", "(10u * FH)", se);
    chunk_acc(&mut s, mt, np, 10);
    s.push_str("  }\n");
    let upr = |r: &str, k: &str| {
        if nk == 2 {
            format!("{r}[({k} * 2u) * 32u + lane] + {r}[({k} * 2u + 1u) * 32u + lane]")
        } else {
            format!("({r}[({k} * 4u) * 32u + lane] + {r}[({k} * 4u + 1u) * 32u + lane]) + ({r}[({k} * 4u + 2u) * 32u + lane] + {r}[({k} * 4u + 3u) * 32u + lane])")
        }
    };
    let up = |k: &str| upr("red", k);
    if bn_on() && nt <= 320 {
        // m (320 mt floats) is free after the transpose barrier: per-token reduction slots of nt
        for t in 0..mt {
            writeln!(s, "  m[{}u + sg * 32u + lane] = acc{t};", t * nt).unwrap();
        }
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        for t in 0..mt {
            let r = format!("(m + {}u)", t * nt);
            writeln!(s, "  if (sg == 0u) {{ const uint j = tg * 32u + lane; float a = 0.0f; for (uint k = 0u; k < 4u; k++) {{ float up_v = {}; a += sgf(up_v) * n[{}u + k * FD + j]; }} mixed[{}u + j] = a * 0.25f; }}", upr(&r, "k"), t * 10240, t * 2560).unwrap();
            writeln!(s, "  if (tg == 0u && tid < 4u) {{ float b = 0.0f; for (uint p = 0u; p < 16u; p++) b += blkp[{}u + p * 4u + tid]; inj[{}u + tid] = 2.0f * sgf(b * 0.25f); }}", t * 64, t * 4).unwrap();
        }
        s.push_str("}\n");
        return s;
    }
    for t in 0..mt {
        writeln!(
            s,
            "  red[sg * 32u + lane] = acc{t}; threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
        writeln!(s, "  if (sg == 0u) {{ const uint j = tg * 32u + lane; float a = 0.0f; for (uint k = 0u; k < 4u; k++) {{ float up_v = {}; a += sgf(up_v) * n[{}u + k * FD + j]; }} mixed[{}u + j] = a * 0.25f; }}", up("k"), t * 10240, t * 2560).unwrap();
        writeln!(s, "  if (tg == 0u && tid < 4u) {{ float b = 0.0f; for (uint p = 0u; p < 16u; p++) b += blkp[{}u + p * 4u + tid]; inj[{}u + tid] = 2.0f * sgf(b * 0.25f); }}", t * 64, t * 4).unwrap();
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    s.push_str("}\n");
    s
}

/// all variants (planes 3 / 4, M = 1 / mmax), to append to the hc2.rs library source
pub fn msl(mmax: usize) -> String {
    let mut s = String::new();
    for np in [3, 4] {
        for mt in 1..=mmax {
            s += &nd(np, mt);
            s += &mo(np, mt);
        }
    }
    s
}

/// `q38c hc2mbench`: k_hc2m_nd / mo f3 (M = 1 .. MMAX), barrier FWHT vs shuffle FWHT on random inputs: bit-exact check + time
pub fn bench() {
    use metal::*;
    use std::time::Instant;
    let mm = crate::eng::MMAX;
    let mut src = crate::hc2::msl();
    // Q38_HC2MB_VAR: the env switch compared (default Q38_HC2M_SHFL; e.g. Q38_HC2M_BN)
    let var = std::env::var("Q38_HC2MB_VAR").unwrap_or("Q38_HC2M_SHFL".into());
    std::env::set_var(&var, "0");
    for mt in 1..=mm {
        src += &nd(3, mt);
        src += &mo(3, mt);
    }
    std::env::set_var(&var, "1");
    for mt in 1..=mm {
        src += &nd(3, mt).replace(
            &format!("{}(", nd_name(3, mt)),
            &format!("{}_sh(", nd_name(3, mt)),
        );
        src += &mo(3, mt).replace(
            &format!("{}(", mo_name(3, mt)),
            &format!("{}_sh(", mo_name(3, mt)),
        );
    }
    std::env::remove_var(&var);
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut r = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let f32b =
        |v: Vec<f32>| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, sh);
    let u32b =
        |v: Vec<u32>| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, sh);
    let u16b =
        |v: Vec<u16>| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 2) as u64, sh);
    let h = f32b(
        (0..mm * 10240)
            .map(|_| (r() % 2001) as f32 / 1000.0 - 1.0)
            .collect(),
    );
    let wn = u16b((0..10240).map(|_| 0x3f80 + (r() % 64) as u16).collect());
    let wi = u16b(
        (0..4 * 10240)
            .map(|_| 0x3c00 + (r() % 512) as u16)
            .collect(),
    );
    let pd = u32b((0..3 * 320 * 320).map(|_| r() as u32).collect());
    let wd = u16b((0..80 * 320).map(|_| 0x1c00 + (r() % 256) as u16).collect());
    let pu = u32b((0..3 * 10 * 10240).map(|_| r() as u32).collect());
    let wu = u16b(
        (0..5 * 10240)
            .map(|_| 0x1c00 + (r() % 256) as u16)
            .collect(),
    );
    let mut sgn = |k: usize| {
        f32b(
            (0..k)
                .map(|_| if r() & 1 == 0 { 1.0 } else { -1.0 })
                .collect(),
        )
    };
    let (s10, s320) = (sgn(10240), sgn(320));
    let mk = |n: usize| dev.new_buffer((n * 4) as u64, sh);
    let bufs: Vec<[Buffer; 5]> = (0..2)
        .map(|_| {
            [
                mk(mm * 10240),
                mk(mm * 64),
                mk(mm * 5120),
                mk(mm * 2560),
                mk(mm * 4),
            ]
        })
        .collect(); // n, blkp, part, mixed, inj
    let rd = |b: &Buffer| unsafe {
        std::slice::from_raw_parts(b.contents() as *const u32, b.length() as usize / 4).to_vec()
    };
    for mt in 1..=mm {
        let mut tm = [[0f64; 2]; 2];
        for v in 0..2 {
            let sfx = if v == 0 { "" } else { "_sh" };
            let (pn, po) = (
                pso(&format!("{}{sfx}", nd_name(3, mt))),
                pso(&format!("{}{sfx}", mo_name(3, mt))),
            );
            let b = &bufs[v];
            let enc = |e: &ComputeCommandEncoderRef, which: usize| {
                if which == 0 {
                    e.set_compute_pipeline_state(&pn);
                    for (i, x) in [&h, &wn, &wi, &pd, &wd, &s10, &b[0], &b[1], &b[2]]
                        .iter()
                        .enumerate()
                    {
                        e.set_buffer(i as u64, Some(x), 0);
                    }
                    e.dispatch_thread_groups(MTLSize::new(80, 1, 1), MTLSize::new(256, 1, 1));
                } else {
                    e.set_compute_pipeline_state(&po);
                    for (i, x) in [&b[2], &pu, &wu, &s320, &b[0], &b[1], &b[3], &b[4]]
                        .iter()
                        .enumerate()
                    {
                        e.set_buffer(i as u64, Some(x), 0);
                    }
                    e.dispatch_thread_groups(
                        MTLSize::new(80, 1, 1),
                        MTLSize::new(mo_threads(3), 1, 1),
                    );
                }
            };
            {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                enc(e, 0);
                enc(e, 1);
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            for which in 0..2 {
                tm[v][which] = (0..3)
                    .map(|_| {
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        for _ in 0..200 {
                            enc(e, which);
                        }
                        e.end_encoding();
                        let t = Instant::now();
                        cb.commit();
                        cb.wait_until_completed();
                        t.elapsed().as_secs_f64() / 200.0 * 1e6
                    })
                    .fold(f64::INFINITY, f64::min);
            }
        }
        let same = (0..5).all(|i| rd(&bufs[0][i]) == rd(&bufs[1][i]));
        println!(
            "M={mt}: nd {:.2} -> {:.2} us, mo {:.2} -> {:.2} us ({var} 0 -> 1), outputs {}",
            tm[0][0],
            tm[1][0],
            tm[0][1],
            tm[1][1],
            if same { "bit-exact" } else { "DIFF" }
        );
    }
}
