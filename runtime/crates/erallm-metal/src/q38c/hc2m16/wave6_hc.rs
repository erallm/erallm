//! ADR-0003 Metal Wave 6C / 6E-3 (`ERALLM_METAL_WAVE6_HC_PF=1`, default off): HC4 prefill on FP16 simdgroup MMA
//! with `MTILE = 64` token tiles, a fused residual write + RMSNorm, and no 16-slice `part` round trip. Separate
//! `wave6_hc.metal` library (compiled only when the toggle is on); the baseline `hc2m16` MMA8 / MMA16 sources and
//! the HC weights (`w.down`, `w.up` in the MMA8 `a8` layout, `w.norm`, `w.inj`) are reused unchanged.
//!
//! Dispatch chain for `M` prefill rows (`FH = 4 * FD`, `NG_TOT = FH / 64`, `NG = FLOW / 64`):
//! 1. [`WR_NORM`], grid `(4, M)` x 256: optional `h += br * prev_inj` write-back, per-stream RMSNorm, `n_h16` (FP16)
//!    into `Scr::n`, FP32 per-64 group sums of the FP16 values (`xg_down`, `cfg.z` floats into `Scr::n`), and the
//!    4 inject dot products per stream (`blkp[(t * 4 + s) * 4 + r]`).
//! 2. [`DOWN`], grid `(FLOW / 64, ceil(M / 64))` x 128: 4 SGs = 2 token groups (32 tokens) x 2 row groups (32 rows),
//!    each over the whole `FH` K range (no K split), epilogue `silu(acc / 4)` to `m_h16` (FP16, `Scr::part`) plus
//!    two 32-row FP32 partial sums per `(token, 64-row group)` (`xg_up`, 256 B aligned after `m_h16`).
//! 3. [`UP`], grid `(FD / 32, ceil(M / 64))` x 256: 8 SGs = 2 token groups x 4 streams over the whole `FLOW`,
//!    epilogue `mixed = sum_s sigmoid(up_s) * n_h16_s / 4`; threadgroup column 0 also writes `inj = 2 sigmoid(...)`.
//!
//! Wave 6E-3: the MMA `B` operand is read straight from the row-major FP16 `n_h16` / `m_h16` with token rows clamped
//! to `M_tot - 1` (no K-loop threadgroup staging or barrier; clamped columns are never stored), and each `A` row
//! tile is unpacked once per 8x8 K sub-block for all 4 token tiles (`ROW_PASS` rows per pass, `Q[ROW_PASS][4]`).
//! Threadgroup memory is only the epilogue tile (`TG_SMEM_BYTES`), with an XOR of row bits 3..4 by
//! `(token >> 1) & 3` so the fragment stores / row reads hit distinct banks.
use std::fmt::Write;

pub const WR_NORM: &str = "k_hc_w6_wr_norm";
pub const DOWN: &str = "k_hc_w6_down_h16";
pub const UP: &str = "k_hc_w6_up_h16";
/// The `wave6_hc.metal` entry points (all three are required whenever the toggle is on).
pub const KERNELS: [&str; 3] = [WR_NORM, DOWN, UP];
/// Token rows per `DOWN` / `UP` threadgroup.
pub const MTILE: usize = 64;
/// Threadgroup sizes of the three kernels.
pub const WR_NORM_THREADS: usize = 256;
pub const DOWN_THREADS: usize = 128;
pub const UP_THREADS: usize = 256;
/// Threadgroup memory of `DOWN` / `UP` (the epilogue tile, `2048` floats); `WR_NORM` uses far less.
pub const TG_SMEM_BYTES: usize = 8192;
/// `A` row tiles unpacked per pass over one 64-K group (`Q[ROW_PASS][4]` live FP32 tiles next to `C[4][4]`).
/// Wave 6F-2: 4 = one pass, so every `B` element is loaded once per 64-K group (bit-identical to 1 / 2).
pub const ROW_PASS: usize = 4;

/// Model-shape preconditions of the Wave 6C kernels (`hc` streams, `d` = `FD`, `low` = `FLOW`).
pub fn validate_shape(d: usize, low: usize, hc: usize) -> Result<(), String> {
    if hc != 4 {
        return Err(format!(
            "Wave 6C HC prefill needs hc == 4 streams (got hc={hc})"
        ));
    }
    // Astra R1 B2: the upper bound first, so `4 * d` below cannot overflow (`d <= 16128`).
    if d == 0 || d > 16128 || d % 256 != 0 || (4 * d) % 1024 != 0 {
        return Err(format!(
            "Wave 6C HC prefill needs d % 256 == 0, (4 * d) % 1024 == 0 and d <= 16128 (got d={d})"
        ));
    }
    if low == 0 || low % 64 != 0 {
        return Err(format!(
            "Wave 6C HC prefill needs low % 64 == 0 and low > 0 (got low={low})"
        ));
    }
    Ok(())
}

/// One 8x8 MMA sub-block step list: (`uint2` component, low shift, high shift) of k-sub-block `j = 0..3`.
const SUB: [(&str, u32, u32); 4] = [("x", 0, 8), ("x", 16, 24), ("y", 0, 8), ("y", 16, 24)];

/// Fragment coordinates of the 8x8 `simdgroup_matrix` thread elements (`(fm, fn)` and `(fm, fn + 1)`), the clamped
/// absolute token of both columns of each of the SG's 4 token tiles (`tk{b}{e}`, `base` = first SG token), and
/// the 16 zeroed FP32 accumulators `C{i}{b}`.
fn fragments(s: &mut String, base: &str) {
    *s += "    const uint qid = lane / 4u;\n    const uint fm  = (qid & 4u) + ((lane / 2u) % 4u);\n    const uint fn  = (qid & 2u) * 2u + (lane % 2u) * 2u;\n";
    for b in 0..4 {
        for e in 0..2 {
            writeln!(
                s,
                "    const uint tk{b}{e} = min({base} + {}u + fn, M_tot - 1u);",
                8 * b + e
            )
            .unwrap();
        }
    }
    *s += "    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f)";
    for i in 0..4 {
        for b in 0..4 {
            if i + b > 0 {
                write!(s, ", C{i}{b} = C00").unwrap();
            }
        }
    }
    *s += ";\n";
}

/// Operand sources of one projection: `src` FP16 rows of `ld` halves, `nc` / `ng` 32-chunks / 64-groups per weight
/// row, and `xg(tk)` the FP32 group-`gg` sum of the FP16 values of token `tk`.
struct Opnd<'a> {
    src: &'a str,
    ld: &'a str,
    nc: &'a str,
    ng: &'a str,
    xg: &'a dyn Fn(&str) -> String,
}

/// One 64-K group `gg` (`kg = gg * 64 + fm` in scope) in `4 / rp` row passes: per pass, `Q{ii}{b}` (FP32) +=
/// `A{ii}` (FP16 codes of row tile `i = pass * rp + ii`, unpacked once per sub-block) x `B` (token tile `b`, read
/// from `src` at the clamped rows), then `C{i}{b} = fma(sc, Q, fma(bi, xg, C))`.
fn group(s: &mut String, ind: &str, rp: usize, o: &Opnd<'_>) {
    for pass in 0..4 / rp {
        let qs: Vec<String> = (0..rp)
            .flat_map(|ii| (0..4).map(move |b| format!("Q{ii}{b}")))
            .collect();
        writeln!(
            s,
            "{ind}{{\n{ind}    simdgroup_float8x8 {} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), {};",
            qs[0],
            qs[1..]
                .iter()
                .map(|q| format!("{q} = Q00"))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
        for cc in 0..2 {
            writeln!(s, "{ind}    {{").unwrap();
            for ii in 0..rp {
                writeln!(
                    s,
                    "{ind}        const uint2 w{ii} = Wp[((t0 + {}u) * {} + gg * 2u + {cc}u) * 32u + lane];",
                    pass * rp + ii,
                    o.nc
                )
                .unwrap();
            }
            for (j, (comp, sh0, sh1)) in SUB.iter().enumerate() {
                let decl: Vec<String> = (0..rp).map(|ii| format!("A{ii}")).collect();
                writeln!(
                    s,
                    "{ind}        {{\n{ind}            simdgroup_half8x8 {}, B;",
                    decl.join(", ")
                )
                .unwrap();
                for ii in 0..rp {
                    writeln!(s, "{ind}            A{ii}.thread_elements()[0] = half((w{ii}.{comp} >> {sh0}u) & 255u); A{ii}.thread_elements()[1] = half((w{ii}.{comp} >> {sh1}u) & 255u);").unwrap();
                }
                let ko = cc * 32 + j * 8;
                for b in 0..4 {
                    writeln!(
                        s,
                        "{ind}            B.thread_elements()[0] = {src}[tk{b}0 * {ld} + kg + {ko}u]; B.thread_elements()[1] = {src}[tk{b}1 * {ld} + kg + {ko}u];",
                        src = o.src,
                        ld = o.ld
                    )
                    .unwrap();
                    for ii in 0..rp {
                        writeln!(
                            s,
                            "{ind}            simdgroup_multiply_accumulate(Q{ii}{b}, A{ii}, B, Q{ii}{b});"
                        )
                        .unwrap();
                    }
                }
                writeln!(s, "{ind}        }}").unwrap();
            }
            writeln!(s, "{ind}    }}").unwrap();
        }
        for ii in 0..rp {
            let i = pass * rp + ii;
            writeln!(s, "{ind}    const uint sv{ii} = Wsb[(row0 + {}u + fm) * {} + gg]; const float sc{ii} = as_type<float>(sv{ii} << 16), bi{ii} = as_type<float>(sv{ii} & 0xffff0000u);", 8 * i, o.ng).unwrap();
        }
        for b in 0..4 {
            writeln!(
                s,
                "{ind}    {{\n{ind}        const float xg0 = {}, xg1 = {};",
                (o.xg)(&format!("tk{b}0")),
                (o.xg)(&format!("tk{b}1"))
            )
            .unwrap();
            for ii in 0..rp {
                let i = pass * rp + ii;
                for e in 0..2 {
                    writeln!(s, "{ind}        C{i}{b}.thread_elements()[{e}] = fma(sc{ii}, Q{ii}{b}.thread_elements()[{e}], fma(bi{ii}, xg{e}, C{i}{b}.thread_elements()[{e}]));").unwrap();
                }
            }
            writeln!(s, "{ind}    }}").unwrap();
        }
        writeln!(s, "{ind}}}").unwrap();
    }
}

/// Epilogue store of token tiles `bs` into `sm[(slot + 8 * bl + fn + e) * rows + ((row_base + 8 i + fm) ^ rsw)]`.
fn sm_store(s: &mut String, ind: &str, bs: &[usize], slot: &str, rows: usize, row_base: &str) {
    for (bl, &b) in bs.iter().enumerate() {
        for i in 0..4 {
            for e in 0..2 {
                writeln!(s, "{ind}sm[({slot}{}u + fn) * {rows}u + (({row_base}{}u + fm) ^ rsw)] = C{i}{b}.thread_elements()[{e}];", 8 * bl + e, 8 * i).unwrap();
            }
        }
    }
}

/// Standalone `wave6_hc.metal` for `FD = d`, `FLOW = low`, `FEPS = eps` (shape-checked by [`validate_shape`]).
pub fn msl_for(d: usize, low: usize, eps: f32) -> String {
    msl_with(d, low, eps, ROW_PASS)
}

/// [`msl_for`] with `rp` `A` row tiles per pass (`rp` in `{1, 2, 4}`; 4 = all rows, `Q[4][4]`).
pub fn msl_with(d: usize, low: usize, eps: f32, rp: usize) -> String {
    validate_shape(d, low, 4).unwrap_or_else(|e| panic!("hc2m16::wave6_hc::msl_for: {e}"));
    assert!(matches!(rp, 1 | 2 | 4), "hc2m16::wave6_hc: row pass {rp}");
    let fh = 4 * d;
    let ng = low / 64;
    let mut s = format!(
        r#"// ADR-0003 Metal Wave 6C / 6E-3 (EVORUN_METAL_WAVE6_HC_PF=1): HC4 prefill FP16 MMA (MTILE = 64) + fused WR / RMSNorm.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr uint FD     = {d}u;
constant constexpr uint FH     = {fh}u;
constant constexpr uint FLOW   = {low}u;
constant constexpr uint NCH    = FD / 256u;
constant constexpr uint NGD    = FD / 64u;
constant constexpr uint NG_TOT = FH / 64u;
constant constexpr uint NC_TOT = FH / 32u;
constant constexpr uint NG     = {ng}u;
constant constexpr uint NC     = FLOW / 32u;
constant constexpr float FEPS  = {eps:e}f;
inline float bff(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float sgf(float v)  {{ return 1.0f / (1.0f + exp(-v)); }}
inline float siluf(float v){{ return v / (1.0f + exp(-v)); }}
"#
    );
    // Kernel 1: one threadgroup per (stream s, token t); cfg = (M, has_wr, xg_off_f32, 0).
    writeln!(s, "kernel void {WR_NORM}(device float* h [[buffer(0)]], device const float* br [[buffer(1)]], device const float* pinj [[buffer(2)]],").unwrap();
    s += "    device const ushort* wn [[buffer(3)]], device const ushort* wi [[buffer(4)]], device half* nh [[buffer(5)]], device float* blkp [[buffer(6)]],\n";
    s += "    constant uint4& cfg [[buffer(7)]], uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n";
    s += "    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    s += r#"    const uint s = tgp.x;
    const uint t = tgp.y;
    if (s >= 4u || t >= cfg.x) return;
    constexpr uint IA = 8u + 8u * NCH;
    threadgroup float red[IA + 32u];
    device float* ht = h + t * FH + s * FD;
    const bool wr = cfg.y != 0u;
    const float pi = wr ? pinj[t * 4u + s] : 0.0f;
    float v[NCH];
    float ss = 0.0f;
    #pragma unroll
    for (uint u = 0u; u < NCH; ++u) {
        const uint j = tid + 256u * u;
        float x = ht[j];
        if (wr) {
            x = x + br[t * FD + j] * pi;
            ht[j] = x;
        }
        v[u] = x;
        ss += x * x;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float inv_rms = rsqrt(tot / float(FD) + FEPS);
    device float* xg = (device float*)nh + cfg.z;
    float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;
    #pragma unroll
    for (uint u = 0u; u < NCH; ++u) {
        const uint idx = s * FD + tid + 256u * u;
        const float xv = v[u] * inv_rms * bff(wn[idx]);
        const half hv = half(xv);
        nh[t * FH + idx] = hv;
        const float gs = simd_sum(float(hv));
        if (lane == 0u) red[8u + u * 8u + sg] = gs;
        ia0 += bff(wi[idx]) * xv;
        ia1 += bff(wi[FH + idx]) * xv;
        ia2 += bff(wi[2u * FH + idx]) * xv;
        ia3 += bff(wi[3u * FH + idx]) * xv;
    }
    ia0 = simd_sum(ia0);
    ia1 = simd_sum(ia1);
    ia2 = simd_sum(ia2);
    ia3 = simd_sum(ia3);
    if (lane == 0u) {
        red[IA + sg] = ia0;
        red[IA + 8u + sg] = ia1;
        red[IA + 16u + sg] = ia2;
        red[IA + 24u + sg] = ia3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NGD) {
        // stream-local group g = 4 u + w is reduced by warps 2 w, 2 w + 1 of pass u
        const uint u = tid >> 2;
        const uint w = tid & 3u;
        xg[t * NG_TOT + s * NGD + tid] = red[8u + u * 8u + 2u * w] + red[8u + u * 8u + 2u * w + 1u];
    } else if (tid >= 252u) {
        const uint r = tid - 252u;
        threadgroup const float* p = red + IA + r * 8u;
        blkp[(t * 4u + s) * 4u + r] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
}
"#;
    // Kernel 2: down projection + silu -> m_h16 / xg_up. SG = (token group mgi = sg >> 1, row group sg & 1).
    writeln!(s, "kernel void {DOWN}(device const half* nh [[buffer(0)]], device const float* xgd [[buffer(1)]], device const uint2* Wp [[buffer(2)]],").unwrap();
    s += "    device const uint* Wsb [[buffer(3)]], device half* mh [[buffer(4)]], device float* xgu [[buffer(5)]], constant uint& M_tot [[buffer(6)]],\n";
    s += "    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    s += r#"    const uint c0 = tgp.y * 64u;
    if (c0 >= M_tot) return;
    const uint M = min(M_tot - c0, 64u);
    const uint mgi = sg >> 1;
    const uint rn = (sg & 1u) * 32u;
    const uint row0 = tgp.x * 64u + rn;
    const uint t0 = row0 >> 3;
    threadgroup float sm[2048];
"#;
    fragments(&mut s, "c0 + mgi * 32u");
    s += "    if (mgi * 32u < M) {\n        for (uint gg = 0u; gg < NG_TOT; ++gg) {\n            const uint kg = gg * 64u + fm;\n";
    let xg_down = |tk: &str| format!("xgd[{tk} * NG_TOT + gg]");
    group(
        &mut s,
        "            ",
        rp,
        &Opnd {
            src: "nh",
            ld: "FH",
            nc: "NC_TOT",
            ng: "NG_TOT",
            xg: &xg_down,
        },
    );
    s += "        }\n    }\n    const uint rsw = (fn >> 1) << 3;\n";
    s += "    for (uint mp = 0u; mp < 2u; ++mp) {\n        if (mp * 32u >= M) break;\n        if (mp != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n        if (mgi == mp) {\n";
    sm_store(&mut s, "            ", &[0, 1, 2, 3], "", 64, "rn + ");
    s += r#"        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 16u; ++u) {
            const uint e = tid + 128u * u;
            const uint tl = e >> 6;
            const uint r = e & 63u;
            const uint t = mp * 32u + tl;
            if (t >= M) break;
            const half hv = half(siluf(sm[tl * 64u + (r ^ (((tl >> 1) & 3u) << 3))] * 0.25f));
            mh[(c0 + t) * FLOW + tgp.x * 64u + r] = hv;
            const float gs = simd_sum(float(hv));
            if (lane == 0u) xgu[((c0 + t) * NG + tgp.x) * 2u + (r >> 5)] = gs;
        }
    }
}
"#;
    // Kernel 3: up projection + sigmoid gate mix -> mixed / inj. SG = (token group mgi = sg >> 2, stream sg & 3).
    writeln!(s, "kernel void {UP}(device const half* mh [[buffer(0)]], device const float* xgu [[buffer(1)]], device const uint2* Wp [[buffer(2)]],").unwrap();
    s += "    device const uint* Wsb [[buffer(3)]], device const half* nh [[buffer(4)]], device const float* blkp [[buffer(5)]], device float* mixed [[buffer(6)]],\n";
    s += "    device float* inj [[buffer(7)]], constant uint& M_tot [[buffer(8)]],\n";
    s += "    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    s += r#"    const uint c0 = tgp.y * 64u;
    if (c0 >= M_tot) return;
    const uint M = min(M_tot - c0, 64u);
    const uint mgi = sg >> 2;
    const uint st = sg & 3u;
    const uint row0 = st * FD + tgp.x * 32u;
    const uint t0 = row0 >> 3;
    threadgroup float sm[2048];
"#;
    fragments(&mut s, "c0 + mgi * 32u");
    s += "    if (mgi * 32u < M) {\n        for (uint gg = 0u; gg < NG; ++gg) {\n            const uint kg = gg * 64u + fm;\n";
    let xg_up =
        |tk: &str| format!("(xgu[({tk} * NG + gg) * 2u] + xgu[({tk} * NG + gg) * 2u + 1u])");
    group(
        &mut s,
        "            ",
        rp,
        &Opnd {
            src: "mh",
            ld: "FLOW",
            nc: "NC",
            ng: "NG",
            xg: &xg_up,
        },
    );
    s += "        }\n    }\n    const uint rsw = (fn >> 1) << 3;\n";
    s += "    for (uint mp = 0u; mp < 4u; ++mp) {\n        if (mp * 16u >= M) break;\n        if (mp != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n        if (mgi == (mp >> 1)) {\n            if ((mp & 1u) == 0u) {\n";
    sm_store(&mut s, "                ", &[0, 1], "st * 16u + ", 32, "");
    s += "            } else {\n";
    sm_store(&mut s, "                ", &[2, 3], "st * 16u + ", 32, "");
    s += r#"            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 2u; ++u) {
            const uint e = tid + 256u * u;
            const uint tl = e >> 5;
            const uint rr = e & 31u;
            const uint t = mp * 16u + tl;
            if (t < M) {
                const uint rs = rr ^ (((tl >> 1) & 3u) << 3);
                const uint j = tgp.x * 32u + rr;
                device const half* nt = nh + (c0 + t) * FH + j;
                float a = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    a += sgf(sm[(q * 16u + tl) * 32u + rs]) * float(nt[q * FD]);
                }
                mixed[(c0 + t) * FD + j] = a * 0.25f;
            }
        }
    }
    if (tgp.x == 0u && tid < M * 4u) {
        const uint t = c0 + (tid >> 2);
        const uint r = tid & 3u;
        const float b = (blkp[(t * 4u + 0u) * 4u + r] + blkp[(t * 4u + 1u) * 4u + r]) + (blkp[(t * 4u + 2u) * 4u + r] + blkp[(t * 4u + 3u) * 4u + r]);
        inj[t * 4u + r] = 2.0f * sgf(b * 0.25f);
    }
}
"#;
    s
}
