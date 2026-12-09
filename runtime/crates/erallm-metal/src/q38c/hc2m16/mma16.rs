use super::*;

/// the 4 row tiles x 2 column halves MMA block of one 32-k chunk: w0..w3 loaded, loads B0/B1 per k-subblock j
/// (cuts live B/A floats from 24 to 6 while preserving exact j=0..3 accumulation order per Q{h}{i}).
fn mma_block_streaming(s: &mut String, ind: &str, ptr_pfx: &str, k_base: &str) {
    for (j, (comp, sh0, sh1)) in [
        ("x", 0u32, 8u32),
        ("x", 16u32, 24u32),
        ("y", 0u32, 8u32),
        ("y", 16u32, 24u32),
    ]
    .iter()
    .enumerate()
    {
        let o = 8 * j;
        writeln!(s, "{ind}{{ simdgroup_float8x8 B0, B1;").unwrap();
        writeln!(s, "{ind}  B0.thread_elements()[0] = v00 ? {ptr_pfx}00[{k_base} + {o}u] : 0.0f; B0.thread_elements()[1] = v01 ? {ptr_pfx}01[{k_base} + {o}u] : 0.0f;").unwrap();
        writeln!(s, "{ind}  B1.thread_elements()[0] = v10 ? {ptr_pfx}10[{k_base} + {o}u] : 0.0f; B1.thread_elements()[1] = v11 ? {ptr_pfx}11[{k_base} + {o}u] : 0.0f;").unwrap();
        writeln!(s, "{ind}  simdgroup_float8x8 A;").unwrap();
        for i in 0..4 {
            writeln!(s, "{ind}  A.thread_elements()[0] = float((w{i}.{comp} >> {sh0}u) & 255u); A.thread_elements()[1] = float((w{i}.{comp} >> {sh1}u) & 255u); simdgroup_multiply_accumulate(Q0{i}, A, B0, Q0{i}); simdgroup_multiply_accumulate(Q1{i}, A, B1, Q1{i});").unwrap();
        }
        writeln!(s, "{ind}}}").unwrap();
    }
}
/// C{h}{i} = fma(sc, Q, fma(bi, xg, C)) with sb row (row0 + 8 i + fm), group `g`, group count `ng`
fn c_update(s: &mut String, ind: &str, g: &str, ng: &str) {
    for i in 0..4 {
        writeln!(s, "{ind}{{ const uint sbv = Wsb[(row0 + {}u + fm) * {ng} + {g}]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);", 8 * i).unwrap();
        for h in 0..2 {
            writeln!(s, "{ind}  C{h}{i}.thread_elements()[0] = fma(sc, Q{h}{i}.thread_elements()[0], fma(bi, xg{h}0, C{h}{i}.thread_elements()[0]));").unwrap();
            writeln!(s, "{ind}  C{h}{i}.thread_elements()[1] = fma(sc, Q{h}{i}.thread_elements()[1], fma(bi, xg{h}1, C{h}{i}.thread_elements()[1]));").unwrap();
        }
        writeln!(s, "{ind}}}").unwrap();
    }
}
fn decl(s: &mut String, ind: &str, p: char) {
    writeln!(s, "{ind}simdgroup_float8x8 {p}00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), {p}01 = {p}00, {p}02 = {p}00, {p}03 = {p}00, {p}10 = {p}00, {p}11 = {p}00, {p}12 = {p}00, {p}13 = {p}00;").unwrap();
}
/// red[(sg * 32 + 8 i + fm) * 8 + fn (+1)] = C{h}{i}
fn red_store(s: &mut String, h: usize) {
    for i in 0..4 {
        writeln!(s, "    buf[(sg * 32u + {o}u + fm) * 8u + fn] = C{h}{i}.thread_elements()[0]; buf[(sg * 32u + {o}u + fm) * 8u + fn + 1u] = C{h}{i}.thread_elements()[1];", o = 8 * i).unwrap();
    }
}
fn fragments(s: &mut String) {
    *s += "    const uint qid = lane / 4u;\n    const uint fm  = (qid & 4u) + ((lane / 2u) % 4u);\n    const uint fn  = (qid & 2u) * 2u + (lane % 2u) * 2u;\n";
    for h in 0..2 {
        let o = 8 * h;
        writeln!(
            s,
            "    const bool v{h}0 = fn + {o}u < M, v{h}1 = fn + {}u < M;",
            o + 1
        )
        .unwrap();
        writeln!(
            s,
            "    const uint t{h}0 = min(fn + {o}u, M - 1u), t{h}1 = min(fn + {}u, M - 1u);",
            o + 1
        )
        .unwrap();
    }
}

#[allow(dead_code)]
pub fn msl() -> String {
    msl_for(2560, 320, 1e-6)
}

pub fn msl_for(d: usize, low: usize, eps: f32) -> String {
    assert!(
        d % 256 == 0 && low % 64 == 0 && (4 * d) % 1024 == 0,
        "hc2m16::msl_for: d={d} low={low}"
    );
    let fh = 4 * d;
    let nch = d / 256;
    let slice = fh / 16;
    let ng_sl = slice / 64;
    let rt_n = low / 64;
    let nwin = ng_sl.div_ceil(4);
    let mo_buf = (16 * low).max(2048);
    assert!(
        mo_buf % 4 == 0,
        "hc2m16::msl_for: mo_buf={mo_buf} not divisible by 4"
    );
    let mo_buf4 = mo_buf / 4;
    let mut s = format!(
        r#"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr uint FD    = {d}u;
constant constexpr uint FH    = {fh}u;
constant constexpr uint FLOW  = {low}u;
constant constexpr uint NCH   = {nch}u;
constant constexpr uint SLICE = {slice}u;
constant constexpr uint NG_SL = {ng_sl}u;
constant constexpr uint RT_N  = {rt_n}u;
constant constexpr uint NWIN  = {nwin}u;
constant constexpr float FEPS = {eps:e}f;
inline float bff(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float sgf(float v)  {{ return 1.0f / (1.0f + exp(-v)); }}
inline float siluf(float v){{ return v / (1.0f + exp(-v)); }}
"#
    );
    writeln!(s, "kernel void {ND}(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]], device const ushort* wi [[buffer(2)]], device const uint2* Wp [[buffer(3)]],").unwrap();
    s += "    device const uint* Wsb [[buffer(4)]], device float* n_out [[buffer(5)]], device float* blkp [[buffer(6)]], device float* part [[buffer(7)]], constant uint& M_in [[buffer(8)]],\n";
    s += "    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    s += r#"    const uint M   = min(M_in, 16u);
    const uint sl  = tg / RT_N;
    const uint rt  = tg - sl * RT_N;
    const uint rgi = sg >> 2;
    const uint sgl = sg & 3u;
    const uint row0 = (rt * 2u + rgi) * 32u;
    const uint t0   = row0 >> 3;
    const uint s    = sl >> 2;
    const uint base = s * FD + (sl & 3u) * SLICE;
    constexpr uint NC_TOT = FH / 32u;
    constexpr uint NG_TOT = FH / 64u;
    threadgroup float buf[4096];
    threadgroup float XG[16 * 4];
    threadgroup float inv_rms[16];
    threadgroup float inj_sum[16];
    for (uint t = 0u; t < M; ++t) {
        device const float* ht = h + t * FH + s * FD;
        float ss = 0.0f;
        for (uint u = 0u; u < NCH; ++u) {
            const float v = ht[tid + 256u * u];
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0u) buf[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float tot = (buf[0] + buf[1] + buf[2] + buf[3]) + (buf[4] + buf[5] + buf[6] + buf[7]);
            inv_rms[t] = rsqrt(tot / float(FD) + FEPS);
            inj_sum[t] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;
    fragments(&mut s);
    decl(&mut s, "    ", 'C');
    s += r#"    const uint g0 = sl * NG_SL;
    for (uint win = 0u; win < NWIN; ++win) {
        const uint g_off = win * 4u;
        const uint n_grp = min(4u, NG_SL - g_off);
        const uint k_len = n_grp * 64u;
        const uint k_off = g_off * 64u;
        for (uint t = 0u; t < M; ++t) {
            float ia = 0.0f;
            if (tid < k_len) {
                const uint idx = base + k_off + tid;
                const float xv = h[t * FH + idx] * inv_rms[t] * bff(wn[idx]);
                buf[t * 256u + tid] = xv;
                if (rt == 0u) n_out[t * FH + idx] = xv;
                if (rt < 4u)  ia = bff(wi[rt * FH + idx]) * xv;
            }
            if (rt < 4u) {
                ia = simd_sum(ia);
                if (lane == 0u) XG[sg] = ia;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    inj_sum[t] += (XG[0] + XG[1] + XG[2] + XG[3]) + (XG[4] + XG[5] + XG[6] + XG[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (rt >= 4u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M * n_grp) {
            const uint t = tid / n_grp;
            const uint g = tid - t * n_grp;
            threadgroup const float4* xp = (threadgroup const float4*)(buf + t * 256u + g * 64u);
            float4 a = float4(0.0f);
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < 16u; k += 4u) {
                a += (xp[k] + xp[k + 1u]) + (xp[k + 2u] + xp[k + 3u]);
            }
            XG[t * 4u + g] = (a.x + a.y) + (a.z + a.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgl < n_grp) {
            const uint gg = g0 + g_off + sgl;
"#;
    decl(&mut s, "            ", 'Q');
    for h in 0..2 {
        for e in 0..2 {
            writeln!(s, "            threadgroup const float* x{h}{e} = buf + t{h}{e} * 256u + sgl * 64u + fm;").unwrap();
        }
    }
    s += "            #pragma unroll\n            for (uint cc = 0u; cc < 2u; ++cc) {\n                const uint c = gg * 2u + cc;\n";
    for i in 0..4 {
        writeln!(
            s,
            "                const uint2 w{i} = Wp[((t0 + {i}u) * NC_TOT + c) * 32u + lane];"
        )
        .unwrap();
    }
    mma_block_streaming(&mut s, "                ", "x", "cc * 32u");
    s += "            }\n";
    for h in 0..2 {
        writeln!(s, "            const float xg{h}0 = v{h}0 ? XG[t{h}0 * 4u + sgl] : 0.0f, xg{h}1 = v{h}1 ? XG[t{h}1 * 4u + sgl] : 0.0f;").unwrap();
    }
    c_update(&mut s, "            ", "gg", "NG_TOT");
    s += "        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n";
    s += "    if (rt < 4u && tid < M) {\n        blkp[(tid * 16u + sl) * 4u + rt] = inj_sum[tid];\n    }\n";
    for h in 0..2 {
        if h == 1 {
            s += "    if (M > 8u) {\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
        red_store(&mut s, h);
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        writeln!(
            s,
            "    for (uint e = tid; e < 64u * {}; e += 256u) {{",
            if h == 0 { "min(M, 8u)" } else { "(M - 8u)" }
        )
        .unwrap();
        s += r#"        const uint t  = e / 64u;
        const uint r  = e - t * 64u;
        const uint rb = r >> 5;
        const uint rr = r & 31u;
        const float sum = (buf[((rb * 4u + 0u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 1u) * 32u + rr) * 8u + t])
                        + (buf[((rb * 4u + 2u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 3u) * 32u + rr) * 8u + t]);
"#;
        writeln!(
            s,
            "        part[((t + {}u) * 16u + sl) * FLOW + rt * 64u + r] = sum;\n    }}",
            8 * h
        )
        .unwrap();
        if h == 1 {
            s += "    }\n";
        }
    }
    s += "}\n";

    writeln!(s, "kernel void {MO}(device const float* part [[buffer(0)]], device const uint2* Wp [[buffer(1)]], device const uint* Wsb [[buffer(2)]], device const float* n [[buffer(3)]],").unwrap();
    s += "    device const float* blkp [[buffer(4)]], device float* mixed [[buffer(5)]], device float* inj [[buffer(6)]], constant uint& M_in [[buffer(7)]],\n";
    s += "    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    writeln!(s, "    const uint M = min(M_in, 16u);\n    constexpr uint NC = FLOW / 32u;\n    constexpr uint NG = FLOW / 64u;\n    threadgroup float buf[{mo_buf}u];\n    threadgroup float XG[16u * NG];").unwrap();
    s += r#"    for (uint e = tid; e < M * FLOW; e += 256u) {
        const uint t = e / FLOW;
        const uint c = e - t * FLOW;
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[(t * 16u + sl) * FLOW + c];
        buf[e] = siluf(a * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M * NG) {
        const uint t = tid / NG;
        const uint g = tid - t * NG;
        threadgroup const float4* mp = (threadgroup const float4*)(buf + t * FLOW + g * 64u);
        float4 a = ((mp[0] + mp[1]) + (mp[2] + mp[3])) + ((mp[4] + mp[5]) + (mp[6] + mp[7]));
        a += ((mp[8] + mp[9]) + (mp[10] + mp[11])) + ((mp[12] + mp[13]) + (mp[14] + mp[15]));
        XG[tid] = (a.x + a.y) + (a.z + a.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s    = sg >> 1;
    const uint ks   = sg & 1u;
    const uint row0 = s * FD + tg * 32u;
    const uint t0   = row0 >> 3;
"#;
    fragments(&mut s);
    decl(&mut s, "    ", 'C');
    for h in 0..2 {
        for e in 0..2 {
            writeln!(
                s,
                "    threadgroup const float* m{h}{e} = buf + t{h}{e} * FLOW + fm;"
            )
            .unwrap();
        }
    }
    s += "    for (uint g = ks; g < NG; g += 2u) {\n";
    decl(&mut s, "        ", 'Q');
    s += "        #pragma unroll\n        for (uint cc = 0u; cc < 2u; ++cc) {\n            const uint c = g * 2u + cc;\n";
    for i in 0..4 {
        writeln!(
            s,
            "            const uint2 w{i} = Wp[((t0 + {i}u) * NC + c) * 32u + lane];"
        )
        .unwrap();
    }
    mma_block_streaming(&mut s, "            ", "m", "c * 32u");
    s += "        }\n";
    for h in 0..2 {
        writeln!(s, "        const float xg{h}0 = v{h}0 ? XG[t{h}0 * NG + g] : 0.0f, xg{h}1 = v{h}1 ? XG[t{h}1 * NG + g] : 0.0f;").unwrap();
    }
    c_update(&mut s, "        ", "g", "NG");
    s += "    }\n";
    for h in 0..2 {
        if h == 1 {
            s += "    if (M > 8u) {\n";
        }
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        red_store(&mut s, h);
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        writeln!(
            s,
            "    if (tid < {} * 32u) {{",
            if h == 0 { "min(M, 8u)" } else { "(M - 8u)" }
        )
        .unwrap();
        s += "        const uint tl = tid >> 5;\n        const uint rr = tid & 31u;\n        const uint j  = tg * 32u + rr;\n        float a = 0.0f;\n";
        writeln!(s, "        const uint t = tl + {}u;", 8 * h).unwrap();
        s += r#"        #pragma unroll
        for (uint st = 0u; st < 4u; ++st) {
            const float up_v = buf[((st * 2u + 0u) * 32u + rr) * 8u + tl]
                             + buf[((st * 2u + 1u) * 32u + rr) * 8u + tl];
            a += sgf(up_v) * n[t * FH + st * FD + j];
        }
        mixed[t * FD + j] = a * 0.25f;
    }
"#;
        if h == 1 {
            s += "    }\n";
        }
    }
    s += r#"    if (tg == 0u && tid < M * 4u) {
        const uint t = tid >> 2;
        const uint r = tid & 3u;
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[(t * 16u + p) * 4u + r];
        inj[t * 4u + r] = 2.0f * sgf(b * 0.25f);
    }
}
"#;
    // M2 prefill 2D-grid HC2 pair (`k_hc2_nd_a8_pf`, `k_hc2_mo_a8_pf`): grid `(gn, ceil(M_tot / 16))` x 256 threads.
    // Reuses L2 weights across all 16-token tiles in one dispatch and replaces 96 serial barriers with SG-parallel simd_sum.
    writeln!(s, "kernel void {ND_PF}(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]], device const ushort* wi [[buffer(2)]], device const uint2* Wp [[buffer(3)]],").unwrap();
    s += "    device const uint* Wsb [[buffer(4)]], device float* n_out [[buffer(5)]], device float* blkp [[buffer(6)]], device float* part [[buffer(7)]], constant uint& M_tot [[buffer(8)]],\n";
    s += "    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    s += r#"    const uint c0 = tgp.y * 16u;
    if (c0 >= M_tot) return;
    const uint M  = min(M_tot - c0, 16u);
    const uint tg = tgp.x;
    h     += c0 * FH;
    n_out += c0 * FH;
    blkp  += c0 * 64u;
    part  += c0 * (16u * FLOW);
    const uint sl  = tg / RT_N;
    const uint rt  = tg - sl * RT_N;
    const uint rgi = sg >> 2;
    const uint sgl = sg & 3u;
    const uint row0 = (rt * 2u + rgi) * 32u;
    const uint t0   = row0 >> 3;
    const uint s    = sl >> 2;
    const uint base = s * FD + (sl & 3u) * SLICE;
    constexpr uint NC_TOT = FH / 32u;
    constexpr uint NG_TOT = FH / 64u;
    threadgroup float4 buf4[1024];
    threadgroup float* buf = (threadgroup float*)buf4;
    threadgroup float XG[16 * 4];
    threadgroup float inv_rms[16];
    threadgroup float inj_sum[16];
    // SG-parallel RMSNorm across up to 16 tokens: 2 tokens/SG, zero intra-loop barriers.
    for (uint tk = sg; tk < M; tk += 8u) {
        device const float* ht = h + tk * FH + s * FD;
        float ss = 0.0f;
        for (uint u = lane; u < FD; u += 32u) {
            const float v = ht[u];
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0u) {
            inv_rms[tk] = rsqrt(ss / float(FD) + FEPS);
            inj_sum[tk] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"#;
    fragments(&mut s);
    decl(&mut s, "    ", 'C');
    s += r#"    const uint g0 = sl * NG_SL;
    for (uint win = 0u; win < NWIN; ++win) {
        const uint g_off = win * 4u;
        const uint n_grp = min(4u, NG_SL - g_off);
        const uint k_len = n_grp * 64u;
        const uint k_off = g_off * 64u;
        if (tid < k_len) {
            const uint idx = base + k_off + tid;
            const float wv = bff(wn[idx]);
            for (uint t = 0u; t < M; ++t) {
                const float xv = h[t * FH + idx] * inv_rms[t] * wv;
                buf[t * 256u + tid] = xv;
                if (rt == 0u) n_out[t * FH + idx] = xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rt < 4u) {
            for (uint tk = sg; tk < M; tk += 8u) {
                float ia = 0.0f;
                for (uint k = lane; k < k_len; k += 32u) {
                    ia += bff(wi[rt * FH + base + k_off + k]) * buf[tk * 256u + k];
                }
                ia = simd_sum(ia);
                if (lane == 0u) inj_sum[tk] += ia;
            }
        }
        if (tid < M * n_grp) {
            const uint t = tid / n_grp;
            const uint g = tid - t * n_grp;
            threadgroup const float4* xp = (threadgroup const float4*)(buf + t * 256u + g * 64u);
            float4 a = float4(0.0f);
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < 16u; k += 4u) {
                a += (xp[k] + xp[k + 1u]) + (xp[k + 2u] + xp[k + 3u]);
            }
            XG[t * 4u + g] = (a.x + a.y) + (a.z + a.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgl < n_grp) {
            const uint gg = g0 + g_off + sgl;
"#;
    decl(&mut s, "            ", 'Q');
    for h in 0..2 {
        for e in 0..2 {
            writeln!(s, "            threadgroup const float* x{h}{e} = buf + t{h}{e} * 256u + sgl * 64u + fm;").unwrap();
        }
    }
    s += "            #pragma unroll\n            for (uint cc = 0u; cc < 2u; ++cc) {\n                const uint c = gg * 2u + cc;\n";
    for i in 0..4 {
        writeln!(
            s,
            "                const uint2 w{i} = Wp[((t0 + {i}u) * NC_TOT + c) * 32u + lane];"
        )
        .unwrap();
    }
    mma_block_streaming(&mut s, "                ", "x", "cc * 32u");
    s += "            }\n";
    for h in 0..2 {
        writeln!(s, "            const float xg{h}0 = v{h}0 ? XG[t{h}0 * 4u + sgl] : 0.0f, xg{h}1 = v{h}1 ? XG[t{h}1 * 4u + sgl] : 0.0f;").unwrap();
    }
    c_update(&mut s, "            ", "gg", "NG_TOT");
    s += "        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n";
    s += "    if (rt < 4u && tid < M) {\n        blkp[(tid * 16u + sl) * 4u + rt] = inj_sum[tid];\n    }\n";
    for h in 0..2 {
        if h == 1 {
            s += "    if (M > 8u) {\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
        red_store(&mut s, h);
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        writeln!(
            s,
            "    for (uint e = tid; e < 64u * {}; e += 256u) {{",
            if h == 0 { "min(M, 8u)" } else { "(M - 8u)" }
        )
        .unwrap();
        s += r#"        const uint t  = e / 64u;
        const uint r  = e - t * 64u;
        const uint rb = r >> 5;
        const uint rr = r & 31u;
        const float sum = (buf[((rb * 4u + 0u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 1u) * 32u + rr) * 8u + t])
                        + (buf[((rb * 4u + 2u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 3u) * 32u + rr) * 8u + t]);
"#;
        writeln!(
            s,
            "        part[((t + {}u) * 16u + sl) * FLOW + rt * 64u + r] = sum;\n    }}",
            8 * h
        )
        .unwrap();
        if h == 1 {
            s += "    }\n";
        }
    }
    s += "}\n";

    writeln!(s, "kernel void {MO_PF}(device const float* part [[buffer(0)]], device const uint2* Wp [[buffer(1)]], device const uint* Wsb [[buffer(2)]], device const float* n [[buffer(3)]],").unwrap();
    s += "    device const float* blkp [[buffer(4)]], device float* mixed [[buffer(5)]], device float* inj [[buffer(6)]], constant uint& M_tot [[buffer(7)]],\n";
    s += "    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    writeln!(s, "    const uint c0 = tgp.y * 16u;\n    if (c0 >= M_tot) return;\n    const uint M = min(M_tot - c0, 16u);\n    const uint tg = tgp.x;\n    part  += c0 * (16u * FLOW);\n    n     += c0 * FH;\n    blkp  += c0 * 64u;\n    mixed += c0 * FD;\n    inj   += c0 * 4u;\n    constexpr uint NC = FLOW / 32u;\n    constexpr uint NG = FLOW / 64u;\n    threadgroup float4 buf4[{mo_buf4}u];\n    threadgroup float* buf = (threadgroup float*)buf4;\n    threadgroup float XG[16u * NG];").unwrap();
    s += r#"    for (uint e = tid; e < M * FLOW; e += 256u) {
        const uint t = e / FLOW;
        const uint c = e - t * FLOW;
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[(t * 16u + sl) * FLOW + c];
        buf[e] = siluf(a * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M * NG) {
        const uint t = tid / NG;
        const uint g = tid - t * NG;
        threadgroup const float4* mp = (threadgroup const float4*)(buf + t * FLOW + g * 64u);
        float4 a = ((mp[0] + mp[1]) + (mp[2] + mp[3])) + ((mp[4] + mp[5]) + (mp[6] + mp[7]));
        a += ((mp[8] + mp[9]) + (mp[10] + mp[11])) + ((mp[12] + mp[13]) + (mp[14] + mp[15]));
        XG[tid] = (a.x + a.y) + (a.z + a.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s    = sg >> 1;
    const uint ks   = sg & 1u;
    const uint row0 = s * FD + tg * 32u;
    const uint t0   = row0 >> 3;
"#;
    fragments(&mut s);
    decl(&mut s, "    ", 'C');
    for h in 0..2 {
        for e in 0..2 {
            writeln!(
                s,
                "    threadgroup const float* m{h}{e} = buf + t{h}{e} * FLOW + fm;"
            )
            .unwrap();
        }
    }
    s += "    for (uint g = ks; g < NG; g += 2u) {\n";
    decl(&mut s, "        ", 'Q');
    s += "        #pragma unroll\n        for (uint cc = 0u; cc < 2u; ++cc) {\n            const uint c = g * 2u + cc;\n";
    for i in 0..4 {
        writeln!(
            s,
            "            const uint2 w{i} = Wp[((t0 + {i}u) * NC + c) * 32u + lane];"
        )
        .unwrap();
    }
    mma_block_streaming(&mut s, "            ", "m", "c * 32u");
    s += "        }\n";
    for h in 0..2 {
        writeln!(s, "        const float xg{h}0 = v{h}0 ? XG[t{h}0 * NG + g] : 0.0f, xg{h}1 = v{h}1 ? XG[t{h}1 * NG + g] : 0.0f;").unwrap();
    }
    c_update(&mut s, "        ", "g", "NG");
    s += "    }\n";
    for h in 0..2 {
        if h == 1 {
            s += "    if (M > 8u) {\n";
        }
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        red_store(&mut s, h);
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        writeln!(
            s,
            "    if (tid < {} * 32u) {{",
            if h == 0 { "min(M, 8u)" } else { "(M - 8u)" }
        )
        .unwrap();
        s += "        const uint tl = tid >> 5;\n        const uint rr = tid & 31u;\n        const uint j  = tg * 32u + rr;\n        float a = 0.0f;\n";
        writeln!(s, "        const uint t = tl + {}u;", 8 * h).unwrap();
        s += r#"        #pragma unroll
        for (uint st = 0u; st < 4u; ++st) {
            const float up_v = buf[((st * 2u + 0u) * 32u + rr) * 8u + tl]
                             + buf[((st * 2u + 1u) * 32u + rr) * 8u + tl];
            a += sgf(up_v) * n[t * FH + st * FD + j];
        }
        mixed[t * FD + j] = a * 0.25f;
    }
"#;
        if h == 1 {
            s += "    }\n";
        }
    }
    s += r#"    if (tg == 0u && tid < M * 4u) {
        const uint t = tid >> 2;
        const uint r = tid & 3u;
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[(t * 16u + p) * 4u + r];
        inj[t * 4u + r] = 2.0f * sgf(b * 0.25f);
    }
}
"#;
    s
}
