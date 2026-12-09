use super::*;

/// Parameterized `k_hc2_{nd,mo}_a8_mma8` (M = 1..8) for any valid `(d, low, eps)` (`d % 256 == 0, low % 64 == 0, 4*d % 1024 == 0`).
#[allow(dead_code)]
pub fn msl_mma8() -> String {
    msl_mma8_for(2560, 320, 1e-6)
}

pub fn msl_mma8_for(d: usize, low: usize, eps: f32) -> String {
    assert!(
        d % 256 == 0 && low % 64 == 0 && (4 * d) % 1024 == 0,
        "hc2m16::msl_mma8_for: d={d} low={low}"
    );
    let fh = 4 * d;
    let nch = d / 256;
    let slice = fh / 16;
    let ng_sl = slice / 64;
    let rt_n = low / 64;
    let nwin = ng_sl.div_ceil(4);
    let mo_buf = (8 * low).max(2048);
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

kernel void {ND8}(
    device const float*  h     [[buffer(0)]],
    device const ushort* wn    [[buffer(1)]],
    device const ushort* wi    [[buffer(2)]],
    device const uint2*  Wp    [[buffer(3)]],
    device const uint*   Wsb   [[buffer(4)]],
    device float*        n_out [[buffer(5)]],
    device float*        blkp  [[buffer(6)]],
    device float*        part  [[buffer(7)]],
    constant uint&       M_in  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{{
    const uint M   = min(M_in, 8u);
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

    threadgroup float buf[2048];
    threadgroup float XG[8 * 4];
    threadgroup float inv_rms[8];
    threadgroup float inj_sum[8];

    for (uint t = 0u; t < M; ++t) {{
        device const float* ht = h + t * FH + s * FD;
        float ss = 0.0f;
        for (uint u = 0u; u < NCH; ++u) {{
            const float v = ht[tid + 256u * u];
            ss += v * v;
        }}
        ss = simd_sum(ss);
        if (lane == 0u) buf[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            const float tot = (buf[0] + buf[1] + buf[2] + buf[3]) + (buf[4] + buf[5] + buf[6] + buf[7]);
            inv_rms[t] = rsqrt(tot / float(FD) + FEPS);
            inj_sum[t] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    const uint qid = lane / 4u;
    const uint fm  = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn  = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool v0  = fn < M;
    const bool v1  = (fn + 1u) < M;
    const uint t_fn0 = min(fn, M - 1u);
    const uint t_fn1 = min(fn + 1u, M - 1u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = C0, C2 = C0, C3 = C0;

    const uint g0 = sl * NG_SL;
    for (uint win = 0u; win < NWIN; ++win) {{
        const uint g_off = win * 4u;
        const uint n_grp = min(4u, NG_SL - g_off);
        const uint k_len = n_grp * 64u;
        const uint k_off = g_off * 64u;

        for (uint t = 0u; t < M; ++t) {{
            float ia = 0.0f;
            if (tid < k_len) {{
                const uint idx = base + k_off + tid;
                const float xv = h[t * FH + idx] * inv_rms[t] * bff(wn[idx]);
                buf[t * 256u + tid] = xv;
                if (rt == 0u) n_out[t * FH + idx] = xv;
                if (rt < 4u)  ia = bff(wi[rt * FH + idx]) * xv;
            }}
            if (rt < 4u) {{
                ia = simd_sum(ia);
                if (lane == 0u) XG[sg] = ia;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {{
                    inj_sum[t] += (XG[0] + XG[1] + XG[2] + XG[3]) + (XG[4] + XG[5] + XG[6] + XG[7]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        if (rt >= 4u) threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < M * n_grp) {{
            const uint t = tid / n_grp;
            const uint g = tid - t * n_grp;
            threadgroup const float4* xp = (threadgroup const float4*)(buf + t * 256u + g * 64u);
            float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
            a += ((xp[8] + xp[9]) + (xp[10] + xp[11])) + ((xp[12] + xp[13]) + (xp[14] + xp[15]));
            XG[t * 4u + g] = (a.x + a.y) + (a.z + a.w);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgl < n_grp) {{
            const uint gg = g0 + g_off + sgl;
            simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Q1 = Q0, Q2 = Q0, Q3 = Q0;

            threadgroup const float* x0 = buf + t_fn0 * 256u + sgl * 64u + fm;
            threadgroup const float* x1 = buf + t_fn1 * 256u + sgl * 64u + fm;

            #pragma unroll
            for (uint cc = 0u; cc < 2u; ++cc) {{
                const uint c = gg * 2u + cc;
                const uint2 w0 = Wp[((t0 + 0u) * NC_TOT + c) * 32u + lane];
                const uint2 w1 = Wp[((t0 + 1u) * NC_TOT + c) * 32u + lane];
                const uint2 w2 = Wp[((t0 + 2u) * NC_TOT + c) * 32u + lane];
                const uint2 w3 = Wp[((t0 + 3u) * NC_TOT + c) * 32u + lane];

                simdgroup_float8x8 B0, B1, B2, B3;
                B0.thread_elements()[0] = v0 ? x0[cc * 32u + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? x1[cc * 32u + 0u]  : 0.0f;
                B1.thread_elements()[0] = v0 ? x0[cc * 32u + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? x1[cc * 32u + 8u]  : 0.0f;
                B2.thread_elements()[0] = v0 ? x0[cc * 32u + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? x1[cc * 32u + 16u] : 0.0f;
                B3.thread_elements()[0] = v0 ? x0[cc * 32u + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? x1[cc * 32u + 24u] : 0.0f;

                {{ const float4 lo = float4(as_type<uchar4>(w0.x)), hi = float4(as_type<uchar4>(w0.y)); simdgroup_float8x8 A;
                  A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q0, A, B0, Q0);
                  A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q0, A, B1, Q0);
                  A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q0, A, B2, Q0);
                  A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q0, A, B3, Q0); }}
                {{ const float4 lo = float4(as_type<uchar4>(w1.x)), hi = float4(as_type<uchar4>(w1.y)); simdgroup_float8x8 A;
                  A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q1, A, B0, Q1);
                  A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q1, A, B1, Q1);
                  A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q1, A, B2, Q1);
                  A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q1, A, B3, Q1); }}
                {{ const float4 lo = float4(as_type<uchar4>(w2.x)), hi = float4(as_type<uchar4>(w2.y)); simdgroup_float8x8 A;
                  A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q2, A, B0, Q2);
                  A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q2, A, B1, Q2);
                  A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q2, A, B2, Q2);
                  A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q2, A, B3, Q2); }}
                {{ const float4 lo = float4(as_type<uchar4>(w3.x)), hi = float4(as_type<uchar4>(w3.y)); simdgroup_float8x8 A;
                  A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q3, A, B0, Q3);
                  A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q3, A, B1, Q3);
                  A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q3, A, B2, Q3);
                  A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q3, A, B3, Q3); }}
            }}

            const float xg0 = v0 ? XG[t_fn0 * 4u + sgl] : 0.0f;
            const float xg1 = v1 ? XG[t_fn1 * 4u + sgl] : 0.0f;

            {{ const uint sbv = Wsb[(row0 + 0u  + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
              C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }}
            {{ const uint sbv = Wsb[(row0 + 8u  + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
              C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }}
            {{ const uint sbv = Wsb[(row0 + 16u + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C2.thread_elements()[0] = fma(sc, Q2.thread_elements()[0], fma(bi, xg0, C2.thread_elements()[0]));
              C2.thread_elements()[1] = fma(sc, Q2.thread_elements()[1], fma(bi, xg1, C2.thread_elements()[1])); }}
            {{ const uint sbv = Wsb[(row0 + 24u + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C3.thread_elements()[0] = fma(sc, Q3.thread_elements()[0], fma(bi, xg0, C3.thread_elements()[0]));
              C3.thread_elements()[1] = fma(sc, Q3.thread_elements()[1], fma(bi, xg1, C3.thread_elements()[1])); }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (rt < 4u && tid < M) {{
        blkp[(tid * 16u + sl) * 4u + rt] = inj_sum[tid];
    }}

    buf[(sg * 32u + 0u  + fm) * 8u + fn] = C0.thread_elements()[0]; buf[(sg * 32u + 0u  + fm) * 8u + fn + 1u] = C0.thread_elements()[1];
    buf[(sg * 32u + 8u  + fm) * 8u + fn] = C1.thread_elements()[0]; buf[(sg * 32u + 8u  + fm) * 8u + fn + 1u] = C1.thread_elements()[1];
    buf[(sg * 32u + 16u + fm) * 8u + fn] = C2.thread_elements()[0]; buf[(sg * 32u + 16u + fm) * 8u + fn + 1u] = C2.thread_elements()[1];
    buf[(sg * 32u + 24u + fm) * 8u + fn] = C3.thread_elements()[0]; buf[(sg * 32u + 24u + fm) * 8u + fn + 1u] = C3.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 64u * M; e += 256u) {{
        const uint t  = e / 64u;
        const uint r  = e - t * 64u;
        const uint rb = r >> 5;
        const uint rr = r & 31u;
        const float sum = (buf[((rb * 4u + 0u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 1u) * 32u + rr) * 8u + t])
                        + (buf[((rb * 4u + 2u) * 32u + rr) * 8u + t] + buf[((rb * 4u + 3u) * 32u + rr) * 8u + t]);
        part[(t * 16u + sl) * FLOW + rt * 64u + r] = sum;
    }}
}}

kernel void {MO8}(
    device const float* part  [[buffer(0)]],
    device const uint2* Wp    [[buffer(1)]],
    device const uint*  Wsb   [[buffer(2)]],
    device const float* n     [[buffer(3)]],
    device const float* blkp  [[buffer(4)]],
    device float*       mixed [[buffer(5)]],
    device float*       inj   [[buffer(6)]],
    constant uint&      M_in  [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{{
    const uint M = min(M_in, 8u);
    constexpr uint NC = FLOW / 32u;
    constexpr uint NG = FLOW / 64u;

    threadgroup float buf[{mo_buf}u];
    threadgroup float XG[8u * NG];

    for (uint e = tid; e < M * FLOW; e += 256u) {{
        const uint t = e / FLOW;
        const uint c = e - t * FLOW;
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[(t * 16u + sl) * FLOW + c];
        buf[e] = siluf(a * 0.25f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * NG) {{
        const uint t = tid / NG;
        const uint g = tid - t * NG;
        threadgroup const float4* mp = (threadgroup const float4*)(buf + t * FLOW + g * 64u);
        float4 a = ((mp[0] + mp[1]) + (mp[2] + mp[3])) + ((mp[4] + mp[5]) + (mp[6] + mp[7]));
        a += ((mp[8] + mp[9]) + (mp[10] + mp[11])) + ((mp[12] + mp[13]) + (mp[14] + mp[15]));
        XG[tid] = (a.x + a.y) + (a.z + a.w);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s    = sg >> 1;
    const uint ks   = sg & 1u;
    const uint row0 = s * FD + tg * 32u;
    const uint t0   = row0 >> 3;

    const uint qid  = lane / 4u;
    const uint fm   = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn   = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool v0   = fn < M;
    const bool v1   = (fn + 1u) < M;
    const uint t_fn0 = min(fn, M - 1u);
    const uint t_fn1 = min(fn + 1u, M - 1u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = C0, C2 = C0, C3 = C0;

    threadgroup const float* m0 = buf + t_fn0 * FLOW + fm;
    threadgroup const float* m1 = buf + t_fn1 * FLOW + fm;

    for (uint g = ks; g < NG; g += 2u) {{
        simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Q1 = Q0, Q2 = Q0, Q3 = Q0;

        #pragma unroll
        for (uint cc = 0u; cc < 2u; ++cc) {{
            const uint c = g * 2u + cc;
            const uint2 w0 = Wp[((t0 + 0u) * NC + c) * 32u + lane];
            const uint2 w1 = Wp[((t0 + 1u) * NC + c) * 32u + lane];
            const uint2 w2 = Wp[((t0 + 2u) * NC + c) * 32u + lane];
            const uint2 w3 = Wp[((t0 + 3u) * NC + c) * 32u + lane];

            simdgroup_float8x8 B0, B1, B2, B3;
            B0.thread_elements()[0] = v0 ? m0[c * 32u + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? m1[c * 32u + 0u]  : 0.0f;
            B1.thread_elements()[0] = v0 ? m0[c * 32u + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? m1[c * 32u + 8u]  : 0.0f;
            B2.thread_elements()[0] = v0 ? m0[c * 32u + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? m1[c * 32u + 16u] : 0.0f;
            B3.thread_elements()[0] = v0 ? m0[c * 32u + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? m1[c * 32u + 24u] : 0.0f;

            {{ const float4 lo = float4(as_type<uchar4>(w0.x)), hi = float4(as_type<uchar4>(w0.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q0, A, B0, Q0);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q0, A, B1, Q0);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q0, A, B2, Q0);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q0, A, B3, Q0); }}
            {{ const float4 lo = float4(as_type<uchar4>(w1.x)), hi = float4(as_type<uchar4>(w1.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q1, A, B0, Q1);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q1, A, B1, Q1);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q1, A, B2, Q1);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q1, A, B3, Q1); }}
            {{ const float4 lo = float4(as_type<uchar4>(w2.x)), hi = float4(as_type<uchar4>(w2.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q2, A, B0, Q2);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q2, A, B1, Q2);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q2, A, B2, Q2);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q2, A, B3, Q2); }}
            {{ const float4 lo = float4(as_type<uchar4>(w3.x)), hi = float4(as_type<uchar4>(w3.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q3, A, B0, Q3);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q3, A, B1, Q3);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q3, A, B2, Q3);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q3, A, B3, Q3); }}
        }}

        const float xg0 = v0 ? XG[t_fn0 * NG + g] : 0.0f;
        const float xg1 = v1 ? XG[t_fn1 * NG + g] : 0.0f;

        {{ const uint sbv = Wsb[(row0 + 0u  + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
          C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }}
        {{ const uint sbv = Wsb[(row0 + 8u  + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
          C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }}
        {{ const uint sbv = Wsb[(row0 + 16u + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C2.thread_elements()[0] = fma(sc, Q2.thread_elements()[0], fma(bi, xg0, C2.thread_elements()[0]));
          C2.thread_elements()[1] = fma(sc, Q2.thread_elements()[1], fma(bi, xg1, C2.thread_elements()[1])); }}
        {{ const uint sbv = Wsb[(row0 + 24u + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C3.thread_elements()[0] = fma(sc, Q3.thread_elements()[0], fma(bi, xg0, C3.thread_elements()[0]));
          C3.thread_elements()[1] = fma(sc, Q3.thread_elements()[1], fma(bi, xg1, C3.thread_elements()[1])); }}
    }}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[(sg * 32u + 0u  + fm) * 8u + fn] = C0.thread_elements()[0]; buf[(sg * 32u + 0u  + fm) * 8u + fn + 1u] = C0.thread_elements()[1];
    buf[(sg * 32u + 8u  + fm) * 8u + fn] = C1.thread_elements()[0]; buf[(sg * 32u + 8u  + fm) * 8u + fn + 1u] = C1.thread_elements()[1];
    buf[(sg * 32u + 16u + fm) * 8u + fn] = C2.thread_elements()[0]; buf[(sg * 32u + 16u + fm) * 8u + fn + 1u] = C2.thread_elements()[1];
    buf[(sg * 32u + 24u + fm) * 8u + fn] = C3.thread_elements()[0]; buf[(sg * 32u + 24u + fm) * 8u + fn + 1u] = C3.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 32u) {{
        const uint t  = tid >> 5;
        const uint rr = tid & 31u;
        const uint j  = tg * 32u + rr;
        float a = 0.0f;
        #pragma unroll
        for (uint st = 0u; st < 4u; ++st) {{
            const float up_v = buf[((st * 2u + 0u) * 32u + rr) * 8u + t]
                             + buf[((st * 2u + 1u) * 32u + rr) * 8u + t];
            a += sgf(up_v) * n[t * FH + st * FD + j];
        }}
        mixed[t * FD + j] = a * 0.25f;
    }}

    if (tg == 0u && tid < M * 4u) {{
        const uint t = tid >> 2;
        const uint r = tid & 3u;
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[(t * 16u + p) * 4u + r];
        inj[t * 4u + r] = 2.0f * sgf(b * 0.25f);
    }}
}}

// M = 1 scalar GEMV on the MMA8 weight layout (zero simdgroup_matrix, 100% active lanes, 3 barriers, ~3.6 KiB smem).
kernel void {ND1}(
    device const float*  h     [[buffer(0)]],
    device const ushort* wn    [[buffer(1)]],
    device const ushort* wi    [[buffer(2)]],
    device const uint2*  Wp    [[buffer(3)]],
    device const uint*   Wsb   [[buffer(4)]],
    device float*        n_out [[buffer(5)]],
    device float*        blkp  [[buffer(6)]],
    device float*        part  [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{{
    const uint sl   = tg / RT_N;
    const uint rt   = tg - sl * RT_N;
    const uint rgi  = sg >> 2;
    const uint sgl  = sg & 3u;
    const uint row0 = (rt * 2u + rgi) * 32u;
    const uint t0   = row0 >> 3;
    const uint s    = sl >> 2;
    const uint base = s * FD + (sl & 3u) * SLICE;
    constexpr uint NC_TOT = FH / 32u;
    constexpr uint NG_TOT = FH / 64u;
    threadgroup float xs[SLICE];
    threadgroup float red[256];
    threadgroup float red_rms[8];
    threadgroup float red_ia[8];
    device const float* hs = h + s * FD;
    float ss = 0.0f;
    for (uint u = 0u; u < NCH; ++u) {{
        const float v = hs[tid + 256u * u];
        ss += v * v;
    }}
    ss = simd_sum(ss);
    if (lane == 0u) red_rms[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((((red_rms[0] + red_rms[1]) + (red_rms[2] + red_rms[3]))
                               + ((red_rms[4] + red_rms[5]) + (red_rms[6] + red_rms[7]))) / float(FD) + FEPS);
    float ia = 0.0f;
    for (uint i = tid; i < SLICE; i += 256u) {{
        const uint idx = base + i;
        const float xv = h[idx] * inv_rms * bff(wn[idx]);
        xs[i] = xv;
        if (rt == 0u) n_out[idx] = xv;
        if (rt < 4u)  ia += bff(wi[rt * FH + idx]) * xv;
    }}
    ia = simd_sum(ia);
    if (lane == 0u) red_ia[sg] = ia;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rt < 4u && tid == 0u) {{
        blkp[sl * 4u + rt] = ((red_ia[0] + red_ia[1]) + (red_ia[2] + red_ia[3]))
                           + ((red_ia[4] + red_ia[5]) + (red_ia[6] + red_ia[7]));
    }}
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    const uint g0  = sl * NG_SL;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint grp = sgl; grp < NG_SL; grp += 4u) {{
        const uint gg = g0 + grp;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, sx = 0.0f;
        #pragma unroll
        for (uint cc = 0u; cc < 2u; ++cc) {{
            const uint c = gg * 2u + cc;
            threadgroup const float* xp = xs + grp * 64u + cc * 32u + fn;
            const float x00 = xp[0],  x01 = xp[1];
            const float x10 = xp[8],  x11 = xp[9];
            const float x20 = xp[16], x21 = xp[17];
            const float x30 = xp[24], x31 = xp[25];
            sx += ((x00 + x01) + (x10 + x11)) + ((x20 + x21) + (x30 + x31));
            {{ const uint2 w = Wp[((t0 + 0u) * NC_TOT + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q0 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q0)))))))); }}
            {{ const uint2 w = Wp[((t0 + 1u) * NC_TOT + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q1 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q1)))))))); }}
            {{ const uint2 w = Wp[((t0 + 2u) * NC_TOT + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q2 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q2)))))))); }}
            {{ const uint2 w = Wp[((t0 + 3u) * NC_TOT + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q3 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q3)))))))); }}
        }}
        q0 += simd_shuffle_xor(q0, 1u); q0 += simd_shuffle_xor(q0, 8u);
        q1 += simd_shuffle_xor(q1, 1u); q1 += simd_shuffle_xor(q1, 8u);
        q2 += simd_shuffle_xor(q2, 1u); q2 += simd_shuffle_xor(q2, 8u);
        q3 += simd_shuffle_xor(q3, 1u); q3 += simd_shuffle_xor(q3, 8u);
        sx += simd_shuffle_xor(sx, 1u); sx += simd_shuffle_xor(sx, 8u);
        if ((lane & 9u) == 0u) {{
            {{ const uint sbv = Wsb[(row0 + 0u  + fm) * NG_TOT + gg];
              c0 = fma(as_type<float>(sbv << 16), q0, fma(as_type<float>(sbv & 0xffff0000u), sx, c0)); }}
            {{ const uint sbv = Wsb[(row0 + 8u  + fm) * NG_TOT + gg];
              c1 = fma(as_type<float>(sbv << 16), q1, fma(as_type<float>(sbv & 0xffff0000u), sx, c1)); }}
            {{ const uint sbv = Wsb[(row0 + 16u + fm) * NG_TOT + gg];
              c2 = fma(as_type<float>(sbv << 16), q2, fma(as_type<float>(sbv & 0xffff0000u), sx, c2)); }}
            {{ const uint sbv = Wsb[(row0 + 24u + fm) * NG_TOT + gg];
              c3 = fma(as_type<float>(sbv << 16), q3, fma(as_type<float>(sbv & 0xffff0000u), sx, c3)); }}
        }}
    }}
    if ((lane & 9u) == 0u) {{
        const uint rb = sg * 32u + fm;
        red[rb + 0u]  = c0;
        red[rb + 8u]  = c1;
        red[rb + 16u] = c2;
        red[rb + 24u] = c3;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {{
        const uint rb = tid >> 5;
        const uint rr = tid & 31u;
        part[sl * FLOW + rt * 64u + tid] = (red[(rb * 4u + 0u) * 32u + rr] + red[(rb * 4u + 1u) * 32u + rr])
                                         + (red[(rb * 4u + 2u) * 32u + rr] + red[(rb * 4u + 3u) * 32u + rr]);
    }}
}}

// M = 1 scalar GEMV mid+up+mix+inject on MMA8 weight layout (zero simdgroup_matrix, 2 barriers, ~2.3 KiB smem).
kernel void {MO1}(
    device const float* part  [[buffer(0)]],
    device const uint2* Wp    [[buffer(1)]],
    device const uint*  Wsb   [[buffer(2)]],
    device const float* n     [[buffer(3)]],
    device const float* blkp  [[buffer(4)]],
    device float*       mixed [[buffer(5)]],
    device float*       inj   [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{{
    constexpr uint NC = FLOW / 32u;
    constexpr uint NG = FLOW / 64u;
    threadgroup float m[FLOW];
    threadgroup float red[256];
    for (uint c = tid; c < FLOW; c += 256u) {{
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[sl * FLOW + c];
        m[c] = siluf(a * 0.25f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s    = sg >> 1;
    const uint ks   = sg & 1u;
    const uint row0 = s * FD + tg * 32u;
    const uint t0   = row0 >> 3;
    const uint qid  = lane >> 2;
    const uint fm   = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn   = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint g = ks; g < NG; g += 2u) {{
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, sx = 0.0f;
        #pragma unroll
        for (uint cc = 0u; cc < 2u; ++cc) {{
            const uint c = g * 2u + cc;
            threadgroup const float* mp = m + c * 32u + fn;
            const float x00 = mp[0],  x01 = mp[1];
            const float x10 = mp[8],  x11 = mp[9];
            const float x20 = mp[16], x21 = mp[17];
            const float x30 = mp[24], x31 = mp[25];
            sx += ((x00 + x01) + (x10 + x11)) + ((x20 + x21) + (x30 + x31));
            {{ const uint2 w = Wp[((t0 + 0u) * NC + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q0 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q0)))))))); }}
            {{ const uint2 w = Wp[((t0 + 1u) * NC + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q1 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q1)))))))); }}
            {{ const uint2 w = Wp[((t0 + 2u) * NC + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q2 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q2)))))))); }}
            {{ const uint2 w = Wp[((t0 + 3u) * NC + c) * 32u + lane];
              const float4 lo = float4(as_type<uchar4>(w.x)), hi = float4(as_type<uchar4>(w.y));
              q3 = fma(hi.w, x31, fma(hi.z, x30, fma(hi.y, x21, fma(hi.x, x20,
                   fma(lo.w, x11, fma(lo.z, x10, fma(lo.y, x01, fma(lo.x, x00, q3)))))))); }}
        }}
        q0 += simd_shuffle_xor(q0, 1u); q0 += simd_shuffle_xor(q0, 8u);
        q1 += simd_shuffle_xor(q1, 1u); q1 += simd_shuffle_xor(q1, 8u);
        q2 += simd_shuffle_xor(q2, 1u); q2 += simd_shuffle_xor(q2, 8u);
        q3 += simd_shuffle_xor(q3, 1u); q3 += simd_shuffle_xor(q3, 8u);
        sx += simd_shuffle_xor(sx, 1u); sx += simd_shuffle_xor(sx, 8u);
        if ((lane & 9u) == 0u) {{
            {{ const uint sbv = Wsb[(row0 + 0u  + fm) * NG + g];
              c0 = fma(as_type<float>(sbv << 16), q0, fma(as_type<float>(sbv & 0xffff0000u), sx, c0)); }}
            {{ const uint sbv = Wsb[(row0 + 8u  + fm) * NG + g];
              c1 = fma(as_type<float>(sbv << 16), q1, fma(as_type<float>(sbv & 0xffff0000u), sx, c1)); }}
            {{ const uint sbv = Wsb[(row0 + 16u + fm) * NG + g];
              c2 = fma(as_type<float>(sbv << 16), q2, fma(as_type<float>(sbv & 0xffff0000u), sx, c2)); }}
            {{ const uint sbv = Wsb[(row0 + 24u + fm) * NG + g];
              c3 = fma(as_type<float>(sbv << 16), q3, fma(as_type<float>(sbv & 0xffff0000u), sx, c3)); }}
        }}
    }}
    if ((lane & 9u) == 0u) {{
        const uint rb = sg * 32u + fm;
        red[rb + 0u]  = c0;
        red[rb + 8u]  = c1;
        red[rb + 16u] = c2;
        red[rb + 24u] = c3;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {{
        const uint j = tg * 32u + tid;
        float a = 0.0f;
        #pragma unroll
        for (uint st = 0u; st < 4u; ++st) {{
            const float up_v = red[(st * 2u + 0u) * 32u + tid] + red[(st * 2u + 1u) * 32u + tid];
            a += sgf(up_v) * n[st * FD + j];
        }}
        mixed[j] = a * 0.25f;
    }}
    if (tg == 0u && tid < 4u) {{
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[p * 4u + tid];
        inj[tid] = 2.0f * sgf(b * 0.25f);
    }}
}}
"#
    );
    let _ = &mut s;
    s
}
