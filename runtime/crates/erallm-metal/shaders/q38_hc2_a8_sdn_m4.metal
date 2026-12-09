#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_hc2_a8_sdn_m4.metal — Round 32 Front 2 (q38-d55.22):
//   Zero-Spill M-Token (`M = 1..4`) Shared-Weight `HC2 a8` (`nd` + `mo`, currently 5.4 ms looped!)
//   & `k_sdn` (`shared_expert.down_proj`, currently 0.83 ms looped!) Metal Kernels for `q38c`!
//
//   100% layout-compatible with `big/q38c/src/hc2.rs` (`Wq` chunk-major uint4 `[K/16][N]`,
//   `Wsb` `[K/64][N]`) & `big/q38c/src/eng.rs` (`k_sdn` K=640, N=2560 A8)!
//   Contract:
//     - Bit-exact `M=1 == M=3` per-token arithmetic (`fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, 0))))`,
//       `fma(sc, d, fma(bi, sx, acc))` — IDENTICAL to `hc2.rs:72-77` & `hc2.rs:283-288`!).
//     - Strict `MaxThr=1024`, `EstRegs <= 64` (NO multi-unit W prefetch, streams ONE `uint4 w` at a time!).
//     - Reads `HC2` `Wq` (`630 MB` across 96 HCs) and `sdn` (`78.6 MB` across 48L) ONCE for M=1..4
//       instead of 3x (`-1.42 GB/step` saved -> cuts 5.40 + 0.83 = 6.23 ms -> ~2.4–2.7 ms, saving -3.5..-3.8 ms!).
// =================================================================================================

constant constexpr uint FD   = 2560u;
constant constexpr uint FH   = 10240u;
constant constexpr uint FLOW = 320u;
constant constexpr float FEPS = 1e-6f;

inline float bff(ushort h) { return as_type<float>(uint(h) << 16); }
inline float sgf(float v)  { return 1.0f / (1.0f + exp(-v)); }
inline float siluf(float v){ return v / (1.0f + exp(-v)); }

// -------------------------------------------------------------------------------------------------
// 1. `k_hc2_nd_a8_m4`: Shared-Weight M-Token (`M = 1..4`) HC2 Norm + Inject + Down (`K=10240 -> N=320`)
//    Grid: 80 TGs x 256 threads (16 slices of 640 x 5 row-tiles of 64; 8 simdgroups/TG = 2 rgi x 4 sgl).
//    TG SRAM: xs[4 * 640] = 10,240 B + red[256] = 1,024 B => 11,264 B (2 TGs/core; if M=3 templated: 8,704 B!).
//    Live registers: acc[4] (4) + w (4) + q0..3 unpacked 1-by-1? Keep q0..3 (16) or 1-by-1 (4) -> ~28 regs <= 64!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_nd_a8_m4(
    device const float*  h     [[buffer(0)]], // [M, 10240]
    device const ushort* wn    [[buffer(1)]], // [10240] bf16
    device const ushort* wi    [[buffer(2)]], // [4, 10240] bf16
    device const uint4*  Wq    [[buffer(3)]], // [640, 320] chunk-major A8
    device const uint*   Wsb   [[buffer(4)]], // [160, 320]
    device float*        n_out [[buffer(5)]], // [M, 10240]
    device float*        blkp  [[buffer(6)]], // [M, 16, 4]
    device float*        part  [[buffer(7)]], // [M, 16, 320]
    constant uint&       M_in  [[buffer(8)]], // 1..4
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint M  = min(M_in, 4u);
    const uint sl = tg / 5u, rt = tg - sl * 5u, rgi = sg >> 2, sgl = sg & 3u;
    const uint row = (rt * 2u + rgi) * 32u + lane;
    const uint s = sl >> 2;
    const uint base = s * FD + (sl & 3u) * 640u;

    threadgroup float xs[4u * 640u]; // 10,240 B
    threadgroup float red[256];      //  1,024 B

    // Prologue: exact `norm_slice_640` per token t=0..M-1 (0-ULP identical to `hc2.rs:16-47`!)
    for (uint t = 0u; t < M; ++t) {
        device const float* ht = h + t * FH;
        float ss = 0.0f;
        for (uint u = 0u; u < 10u; ++u) { float v = ht[s * FD + tid + 256u * u]; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
        float r = rsqrt(tot / float(FD) + FEPS);

        float inj_acc = 0.0f;
        for (uint i = tid; i < 640u; i += 256u) {
            float xv = ht[base + i] * r * bff(wn[base + i]);
            xs[t * 640u + i] = xv;
            if (rt == 0u) n_out[t * FH + base + i] = xv;
            if (rt < 4u) inj_acc += bff(wi[rt * FH + base + i]) * xv;
        }
        if (rt < 4u) {
            inj_acc = simd_sum(inj_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) red[sg] = inj_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
                blkp[(t * 16u + sl) * 4u + rt] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Shared-weight A8 Down matmul: reads Wq & Wsb ONCE across all M tokens!
    const uint g0 = sl * 10u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint grp = sgl; grp < 10u; grp += 4u) {
        const uint gg = g0 + grp;
        const uint sbv = Wsb[gg * FLOW + row];
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float d[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float sx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint cbase = gg * 4u;

        for (uint k = 0u; k < 4u; ++k) {
            const uint4 w = Wq[(cbase + k) * FLOW + row];
            const float4 q0 = float4(as_type<uchar4>(w.x));
            const float4 q1 = float4(as_type<uchar4>(w.y));
            const float4 q2 = float4(as_type<uchar4>(w.z));
            const float4 q3 = float4(as_type<uchar4>(w.w));
            for (uint t = 0u; t < M; ++t) {
                threadgroup const float4* xp = (threadgroup const float4*)(xs + t * 640u + grp * 64u);
                float4 x0 = xp[4u * k], x1 = xp[4u * k + 1u], x2 = xp[4u * k + 2u], x3 = xp[4u * k + 3u];
                float4 p = fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, float4(0.0f)))));
                d[t] += (p.x + p.y) + (p.z + p.w);
                float4 st = (x0 + x1) + (x2 + x3);
                sx[t] += (st.x + st.y) + (st.z + st.w);
            }
        }
        for (uint t = 0u; t < M; ++t) {
            acc[t] = fma(sc, d[t], fma(bi, sx[t], acc[t]));
        }
    }

    // Reduce 4 sgl simdgroups per token through red[256] (zero extra TG SRAM!)
    for (uint t = 0u; t < M; ++t) {
        red[sg * 32u + lane] = acc[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgl == 0u) {
            part[(t * 16u + sl) * FLOW + row] =
                (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
              + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_hc2_mo_a8_m4`: Shared-Weight M-Token (`M = 1..4`) HC2 Mid + Up + Mix + Inj (`K=320 -> N=10240`)
//    Grid: 80 TGs x 512 threads (16 simdgroups/TG: 4 streams x 4 ks), IDENTICAL to `hc2.rs:261-305`!
//    TG SRAM: m[4 * 320] = 5,120 B + red[512] = 2,048 B => 7,168 B (<= 8 KB -> 4 TGs/core!).
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_mo_a8_m4(
    device const float* part  [[buffer(0)]], // [M, 16, 320]
    device const uint4* Wq    [[buffer(1)]], // [20, 10240] chunk-major A8
    device const uint*  Wsb   [[buffer(2)]], // [5, 10240]
    device const float* n     [[buffer(3)]], // [M, 10240]
    device const float* blkp  [[buffer(4)]], // [M, 16, 4]
    device float*       mixed [[buffer(5)]], // [M, 2560]
    device float*       inj   [[buffer(6)]], // [M, 4]
    constant uint&      M_in  [[buffer(7)]], // 1..4
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint M = min(M_in, 4u);
    threadgroup float m_sh[4u * FLOW]; // 5,120 B
    threadgroup float red[512];        // 2,048 B -> Total = 7,168 B (<= 8 KB!)

    for (uint e = tid; e < M * FLOW; e += 512u) {
        const uint t = e / FLOW, c = e - t * FLOW;
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[(t * 16u + sl) * FLOW + c];
        m_sh[e] = siluf(a * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s = sg >> 2, ks = sg & 3u;
    const uint row = s * FD + tg * 32u + lane;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Shared-weight A8 Up matmul: reads Wq & Wsb ONCE across all M tokens!
    for (uint grp = ks; grp < 5u; grp += 4u) {
        const uint sbv = Wsb[grp * FH + row];
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float d[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float sx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint cbase = grp * 4u;
        for (uint k = 0u; k < 4u; ++k) {
            const uint4 w = Wq[(cbase + k) * FH + row];
            const float4 q0 = float4(as_type<uchar4>(w.x));
            const float4 q1 = float4(as_type<uchar4>(w.y));
            const float4 q2 = float4(as_type<uchar4>(w.z));
            const float4 q3 = float4(as_type<uchar4>(w.w));
            for (uint t = 0u; t < M; ++t) {
                threadgroup const float4* mp = (threadgroup const float4*)(m_sh + t * FLOW + grp * 64u);
                float4 x0 = mp[4u * k], x1 = mp[4u * k + 1u], x2 = mp[4u * k + 2u], x3 = mp[4u * k + 3u];
                float4 p = fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, float4(0.0f)))));
                d[t] += (p.x + p.y) + (p.z + p.w);
                float4 st = (x0 + x1) + (x2 + x3);
                sx[t] += (st.x + st.y) + (st.z + st.w);
            }
        }
        for (uint t = 0u; t < M; ++t) acc[t] = fma(sc, d[t], fma(bi, sx[t], acc[t]));
    }

    for (uint t = 0u; t < M; ++t) {
        red[sg * 32u + lane] = acc[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint j = tg * 32u + lane;
            float a = 0.0f;
            for (uint st = 0u; st < 4u; ++st) {
                float up_v = (red[(st * 4u) * 32u + lane] + red[(st * 4u + 1u) * 32u + lane])
                           + (red[(st * 4u + 2u) * 32u + lane] + red[(st * 4u + 3u) * 32u + lane]);
                a += sgf(up_v) * n[t * FH + st * FD + j];
            }
            mixed[t * FD + j] = a * 0.25f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg == 0u && tid < M * 4u) {
        const uint t = tid >> 2, r = tid & 3u;
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[(t * 16u + p) * 4u + r];
        inj[t * 4u + r] = 2.0f * sgf(b * 0.25f);
    }
}

// -------------------------------------------------------------------------------------------------
// 3. `k_sdn_a8_m4`: Shared-Weight M-Token (`M = 1..4`) Shared-Expert Down (`K=640 -> N=2560`, A8)
//    Grid: (ceil(2560 / 8), 1, 1) = 320 TGs, TG: 256 threads (8 simdgroups -> 1 row/sg, R=1!).
//    TG SRAM: x_sh[4 * 640] = 10,240 B + xt_sh[4 * 40] = 640 B => 10,880 B (or M=3: 8,160 B!).
//    Reads 78.6 MB across 48L ONCE instead of 3x (236 MB -> 78.6 MB: 0.83 ms -> ~0.32 ms, -0.51 ms!).
// -------------------------------------------------------------------------------------------------
kernel void k_sdn_a8_m4(
    device const uchar* qs   [[buffer(0)]], // [2560, 640]
    device const uint*  sb   [[buffer(1)]], // [2560, 10] (640 / 64 = 10 groups)
    device const float* sact [[buffer(2)]], // [M, 640]
    device float*       pd   [[buffer(3)]], // [M, 11 * 2560] (writes slot 10 at offset +10*2560 per tok!)
    constant uint&      M_in [[buffer(4)]], // 1..4
    uint tgp  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint M = min(M_in, 4u);
    constexpr uint K = 640u, NCH = 40u, NG = 10u;
    threadgroup float x_sh[4u * K];    // 10,240 B
    threadgroup float xt_sh[4u * NCH]; //    640 B -> 10,880 B (2 TGs/core, 0-ULP FP32!)

    // Stage all M * 40 chunks (160 chunks -> 1 pass across 256 threads!)
    if (tid < M * NCH) {
        const uint t = tid / NCH, c = tid - t * NCH;
        device const float4* src = (device const float4*)(sact + t * K + (c << 4));
        float4 v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
        threadgroup float4* dst = (threadgroup float4*)(x_sh + t * K + (c << 4));
        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        float4 st = ((v0 + v1) + v2) + v3;
        xt_sh[tid] = (st.x + st.y) + (st.z + st.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgp * 8u + sg;
    if (row >= FD) return;

    device const uchar* r_q  = qs + (ulong)row * K;
    device const uint*  r_sb = sb + (ulong)row * NG;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 40 chunks across 32 lanes -> at most 2 iterations per lane!
    for (uint c = lane; c < NCH; c += 32u) {
        const uint4 w = ((device const uint4*)(r_q + (c << 4)))[0];
        const uint sbv = r_sb[c >> 2];
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        const float4 q0 = float4(as_type<uchar4>(w.x));
        const float4 q1 = float4(as_type<uchar4>(w.y));
        const float4 q2 = float4(as_type<uchar4>(w.z));
        const float4 q3 = float4(as_type<uchar4>(w.w));
        for (uint t = 0u; t < M; ++t) {
            threadgroup const float4* xp = (threadgroup const float4*)(x_sh + t * K + (c << 4));
            float4 s4 = fma(q3, xp[3], fma(q2, xp[2], fma(q1, xp[1], fma(q0, xp[0], float4(0.0f)))));
            float d = (s4.x + s4.y) + (s4.z + s4.w);
            acc[t] = fma(sc, d, fma(bi, xt_sh[t * NCH + c], acc[t]));
        }
    }

    for (uint t = 0u; t < M; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) pd[t * (11u * FD) + 10u * FD + row] = v;
    }
}
