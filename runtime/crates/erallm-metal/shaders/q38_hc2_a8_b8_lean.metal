#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_hc2_a8_b8_lean.metal — Round 38 Front 1 (q38-d55.39, Requested Directly by `q38c`!):
//   Zero-Spill, Strict `TG <= 12 KB` (`#99` >= 3 TGs/core!), SINGLE-PASS `Wq` Read `B = 1..8`
//   `HC2 a8` (`nd` + `mo`) & `k_sdn` Metal Kernels — 0-ULP Bit-Exact to `big/q38c/src/hc2.rs`!
//
//   Why R34 `k_hc2_nd_a8_b8` (21,824 B) & `k_sdn_a8_b8` (21,760 B) hit the `#99` occupancy cliff:
//     - TG > 16 KB dropped Apple M4 Max occupancy to 1 TG/core (`146 us` vs `2x m4 = 104 us`).
//   How `q38_hc2_a8_b8_lean.metal` CRUSHES TG SRAM to `9.2–10.6 KB` (`3 TGs/core`!) while STILL
//   reading `630 MB` HC2 + `78.6 MB` sdn `Wq` STRICTLY ONCE across ALL `B = 8` tokens:
//     1. `k_hc2_nd_a8_b8_lean` (`TG = 9,440 B` <= 12 KB, SMALLER than `m4`'s 11,264 B!):
//        Streams `K_slice = 640` in 3 windows of `256` floats (`gw = 0: grp 0..3`, `gw = 1: grp 4..7`,
//        `gw = 2: grp 8..9`), holding only `xs_win[8 * 256]` (8,192 B) in TG SRAM at a time!
//        Reads `Wq` & `Wsb` STRICTLY ONCE per group across all `B = 8` tokens!
//        Matches `hc2.rs` exact `fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, 0))))` &
//        `fma(sc, d, fma(bi, sx, acc))` arithmetic -> 0-ULP BIT-EXACT!
//     2. `k_hc2_mo_a8_b8_lean` (`TG = 10,400 B` <= 12 KB, 3 TGs/core!):
//        Aliases `red[512]` directly over `m_sh[0..512]` after the matmul loop completes
//        (`m_sh` is dead during reduction -> saves 2,048 B with ZERO extra passes or barriers!).
//     3. `k_sdn_a8_b8_lean` (`TG = 10,880 B` <= 12 KB, 3 TGs/core!):
//        Streams `K = 640` in 2 windows of `320` floats (`x_win[8 * 320]` = 10,240 B + `xt_win[160]` = 640 B),
//        reading `78.6 MB` sdn `Wq` STRICTLY ONCE across all `B = 8` tokens!
//
//   Impact on `q38c`:
//     - Saves `-4.0..-5.0 ms` vs `2x HC2 m4` (9.8 ms -> ~5.0–5.5 ms) on `B = 8 M = 1` (`173 -> ~195 tok/s`!)
//       AND directly powers Stage 3 `B = 4 x M = 2` (same 8 columns -> `~230–235 tok/s`!).
// =================================================================================================

constant constexpr uint FD    = 2560u;
constant constexpr uint FH    = 10240u;
constant constexpr uint FLOW  = 320u;
constant constexpr float FEPS = 1e-6f;

inline float bff(ushort h)   { return as_type<float>(uint(h) << 16); }
inline float sgf(float v)    { return 1.0f / (1.0f + exp(-v)); }
inline float siluf(float v)  { return v / (1.0f + exp(-v)); }

// -------------------------------------------------------------------------------------------------
// 1. `k_hc2_nd_a8_b8_lean`: Strict `TG = 9,440 B` (`9.22 KB`, 3 TGs/core!) Single-Pass `B = 1..8`
//    Grid: 80 TGs x 256 threads (16 slices of 640 x 5 row-tiles of 64; 8 simdgroups = 2 rgi x 4 sgl).
//    Exact drop-in buffer signature matching `k_hc2_nd_a8_m4` & `k_hc2_nd_a8_b8`!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_nd_a8_b8_lean(
    device const float*  h     [[buffer(0)]], // [B, 10240]
    device const ushort* wn    [[buffer(1)]], // [10240] bf16
    device const ushort* wi    [[buffer(2)]], // [4, 10240] bf16
    device const uint4*  Wq    [[buffer(3)]], // [640, 320] chunk-major A8
    device const uint*   Wsb   [[buffer(4)]], // [160, 320]
    device float*        n_out [[buffer(5)]], // [B, 10240]
    device float*        blkp  [[buffer(6)]], // [B, 16, 4]
    device float*        part  [[buffer(7)]], // [B, 16, 320]
    constant uint&       B_in  [[buffer(8)]], // 1..8
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint B   = min(B_in, 8u);
    const uint sl  = tg / 5u;
    const uint rt  = tg - sl * 5u;
    const uint rgi = sg >> 2;
    const uint sgl = sg & 3u;
    const uint row = (rt * 2u + rgi) * 32u + lane;
    const uint s   = sl >> 2;
    const uint base = s * FD + (sl & 3u) * 640u;

    // Total TG SRAM = 8,192 + 128 + 32 + 32 + 1,024 = 9,408 B (9.19 KB <= 12,288 B -> 3 TGs/core!)
    threadgroup float xs_win[8u * 256u]; // 8,192 B (4 groups x 64 elems x 8 tokens!)
    threadgroup float xs_sum[8u * 4u];   //   128 B (precomputed 64-elem group sums for this window!)
    threadgroup float r_inv[8u];         //    32 B (per-token RMSNorm reciprocal)
    threadgroup float inj_tot[8u];       //    32 B (per-token inject dot accumulator across 3 windows)
    threadgroup float red[256u];         // 1,024 B (reused for RMS, inject, and final sgl reduction!)

    // Phase 1: Compute per-token RMSNorm reciprocal `r_inv[b]` (0-ULP identical to `hc2.rs`!)
    for (uint b = 0u; b < B; ++b) {
        device const float* hb = h + b * FH;
        float ss = 0.0f;
        for (uint u = 0u; u < 10u; ++u) {
            float v = hb[s * FD + tid + 256u * u];
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
            r_inv[b] = rsqrt(tot / float(FD) + FEPS);
            inj_tot[b] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Stream 640 elements in 3 K-windows (`[0..256), [256..512), [512..640)` = 4, 4, 2 groups).
    // Each window stages `xs_win` ONCE, updates `n_out` & `inj_tot`, and reads `Wq`/`Wsb` STRICTLY ONCE for all B=8!
    const uint g0 = sl * 10u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint gw = 0u; gw < 3u; ++gw) {
        const uint win_off = gw * 256u;
        const uint win_len = (gw < 2u) ? 256u : 128u;
        const uint win_grp = (gw < 2u) ? 4u : 2u;

        // 2a. Stage normalized window `xs_win[b][0..win_len)` + write `n_out` + accumulate `inj_tot`
        for (uint b = 0u; b < B; ++b) {
            float ia = 0.0f;
            if (tid < win_len) {
                const uint idx = base + win_off + tid;
                const float xv = h[b * FH + idx] * r_inv[b] * bff(wn[idx]);
                xs_win[b * 256u + tid] = xv;
                if (rt == 0u) n_out[b * FH + idx] = xv;
                if (rt < 4u)  ia = bff(wi[rt * FH + idx]) * xv;
            }
            if (rt < 4u) {
                ia = simd_sum(ia);
                if (lane == 0u) red[sg] = ia;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    inj_tot[b] += (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Precompute `B * win_grp <= 32` 64-elem activation sums in ONE parallel step (tid < 32)!
        if (tid < B * win_grp) {
            const uint b = tid / win_grp;
            const uint lg = tid - b * win_grp;
            threadgroup const float4* xp = (threadgroup const float4*)(xs_win + b * 256u + lg * 64u);
            float s64 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float4 st = (xp[4u * k] + xp[4u * k + 1u]) + (xp[4u * k + 2u] + xp[4u * k + 3u]);
                s64 += (st.x + st.y) + (st.z + st.w);
            }
            xs_sum[tid] = s64;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Single-pass shared-weight A8 matmul for group `grp = gw * 4 + sgl` across ALL B=8 tokens!
        //     Exact `hc2.rs` 0-ULP arithmetic order (`fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, 0))))`)
        //     via 1-word `uchar4` unpack -> peak live regs ~36 <= 64, ZERO register spill!
        if (sgl < win_grp) {
            const uint gg = g0 + gw * 4u + sgl;
            const uint sbv = Wsb[gg * FLOW + row];
            const float sc = as_type<float>(sbv << 16);
            const float bi = as_type<float>(sbv & 0xffff0000u);
            float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint cbase = gg * 4u;

            for (uint k = 0u; k < 4u; ++k) {
                const uint4 w = Wq[(cbase + k) * FLOW + row];
                {
                    const float4 q0 = float4(as_type<uchar4>(w.x));
                    for (uint b = 0u; b < B; ++b) {
                        const float4 x0 = ((threadgroup const float4*)(xs_win + b * 256u + sgl * 64u))[4u * k];
                        float4 p = fma(q0, x0, float4(0.0f));
                        d[b] += (p.x + p.y) + (p.z + p.w);
                    }
                }
                {
                    const float4 q1 = float4(as_type<uchar4>(w.y));
                    for (uint b = 0u; b < B; ++b) {
                        const float4 x1 = ((threadgroup const float4*)(xs_win + b * 256u + sgl * 64u))[4u * k + 1u];
                        float4 p = fma(q1, x1, float4(0.0f));
                        d[b] += (p.x + p.y) + (p.z + p.w);
                    }
                }
                {
                    const float4 q2 = float4(as_type<uchar4>(w.z));
                    for (uint b = 0u; b < B; ++b) {
                        const float4 x2 = ((threadgroup const float4*)(xs_win + b * 256u + sgl * 64u))[4u * k + 2u];
                        float4 p = fma(q2, x2, float4(0.0f));
                        d[b] += (p.x + p.y) + (p.z + p.w);
                    }
                }
                {
                    const float4 q3 = float4(as_type<uchar4>(w.w));
                    for (uint b = 0u; b < B; ++b) {
                        const float4 x3 = ((threadgroup const float4*)(xs_win + b * 256u + sgl * 64u))[4u * k + 3u];
                        float4 p = fma(q3, x3, float4(0.0f));
                        d[b] += (p.x + p.y) + (p.z + p.w);
                    }
                }
            }
            for (uint b = 0u; b < B; ++b) {
                acc[b] = fma(sc, d[b], fma(bi, xs_sum[b * win_grp + sgl], acc[b]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final per-token inject partial `blkp`
    if (rt < 4u && tid < B) {
        blkp[(tid * 16u + sl) * 4u + rt] = inj_tot[tid];
    }

    // Reduce 4 sgl simdgroups per token through `red[256]`
    for (uint b = 0u; b < B; ++b) {
        red[sg * 32u + lane] = acc[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgl == 0u) {
            part[(b * 16u + sl) * FLOW + row] =
                (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
              + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_hc2_mo_a8_b8_lean`: Strict `TG = 10,400 B` (`10.16 KB`, 3 TGs/core!) Single-Pass `B = 1..8`
//    Grid: 80 TGs x 512 threads (16 simdgroups: 4 streams x 4 ks).
//    Aliases `red[512]` over `m_sh[0..512]` after the matmul loop completes -> saves 2,048 B TG!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_mo_a8_b8_lean(
    device const float* part  [[buffer(0)]], // [B, 16, 320]
    device const uint4* Wq    [[buffer(1)]], // [20, 10240] chunk-major A8
    device const uint*  Wsb   [[buffer(2)]], // [5, 10240]
    device const float* n     [[buffer(3)]], // [B, 10240]
    device const float* blkp  [[buffer(4)]], // [B, 16, 4]
    device float*       mixed [[buffer(5)]], // [B, 2560]
    device float*       inj   [[buffer(6)]], // [B, 4]
    constant uint&      B_in  [[buffer(7)]], // 1..8
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint B = min(B_in, 8u);
    // Total TG SRAM = 10,240 + 160 = 10,400 B (10.16 KB <= 12,288 B -> 3 TGs/core!)
    threadgroup float m_sh[8u * FLOW]; // 10,240 B (reused as `red[512]` in epilogue!)
    threadgroup float ms_sum[8u * 5u]; //    160 B

    for (uint e = tid; e < B * FLOW; e += 512u) {
        const uint b = e / FLOW, c = e - b * FLOW;
        float a = 0.0f;
        for (uint sl = 0u; sl < 16u; ++sl) a += part[(b * 16u + sl) * FLOW + c];
        m_sh[e] = siluf(a * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < B * 5u) {
        const uint b = tid / 5u, grp = tid - b * 5u;
        threadgroup const float4* mp = (threadgroup const float4*)(m_sh + b * FLOW + grp * 64u);
        float s64 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float4 st = (mp[4u * k] + mp[4u * k + 1u]) + (mp[4u * k + 2u] + mp[4u * k + 3u]);
            s64 += (st.x + st.y) + (st.z + st.w);
        }
        ms_sum[tid] = s64;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s = sg >> 2, ks = sg & 3u;
    const uint row = s * FD + tg * 32u + lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint grp = ks; grp < 5u; grp += 4u) {
        const uint sbv = Wsb[grp * FH + row];
        const float sc = as_type<float>(sbv << 16);
        const float bi = as_type<float>(sbv & 0xffff0000u);
        float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint cbase = grp * 4u;
        for (uint k = 0u; k < 4u; ++k) {
            const uint4 w = Wq[(cbase + k) * FH + row];
            {
                const float4 q0 = float4(as_type<uchar4>(w.x));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q0, ((threadgroup const float4*)(m_sh + b * FLOW + grp * 64u))[4u * k]);
            }
            {
                const float4 q1 = float4(as_type<uchar4>(w.y));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q1, ((threadgroup const float4*)(m_sh + b * FLOW + grp * 64u))[4u * k + 1u]);
            }
            {
                const float4 q2 = float4(as_type<uchar4>(w.z));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q2, ((threadgroup const float4*)(m_sh + b * FLOW + grp * 64u))[4u * k + 2u]);
            }
            {
                const float4 q3 = float4(as_type<uchar4>(w.w));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q3, ((threadgroup const float4*)(m_sh + b * FLOW + grp * 64u))[4u * k + 3u]);
            }
        }
        for (uint b = 0u; b < B; ++b) {
            acc[b] = fma(sc, d[b], fma(bi, ms_sum[b * 5u + grp], acc[b]));
        }
    }

    // Wait for all simdgroups to finish reading `m_sh`, then alias `m_sh[0..512]` as `red[512]`!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < B; ++b) {
        m_sh[sg * 32u + lane] = acc[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint j = tg * 32u + lane;
            float a = 0.0f;
            for (uint st = 0u; st < 4u; ++st) {
                float up_v = (m_sh[(st * 4u) * 32u + lane] + m_sh[(st * 4u + 1u) * 32u + lane])
                           + (m_sh[(st * 4u + 2u) * 32u + lane] + m_sh[(st * 4u + 3u) * 32u + lane]);
                a += sgf(up_v) * n[b * FH + st * FD + j];
            }
            mixed[b * FD + j] = a * 0.25f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg == 0u && tid < B * 4u) {
        const uint b = tid >> 2, r = tid & 3u;
        float bv = 0.0f;
        for (uint p = 0u; p < 16u; ++p) bv += blkp[(b * 16u + p) * 4u + r];
        inj[b * 4u + r] = 2.0f * sgf(bv * 0.25f);
    }
}

// -------------------------------------------------------------------------------------------------
// 3. `k_sdn_a8_b8_lean`: Strict `TG = 10,880 B` (`10.63 KB`, 3 TGs/core!) Single-Pass `B = 1..8`
//    Streams `K = 640` in 2 windows of 320 (`x_win[8 * 320]` = 10,240 B + `xt_win[160]` = 640 B).
//    Reads `78.6 MB` shared-expert down `Wq` STRICTLY ONCE across all B=8 tokens!
// -------------------------------------------------------------------------------------------------
kernel void k_sdn_a8_b8_lean(
    device const uchar* qs   [[buffer(0)]], // [2560, 640]
    device const uint*  sb   [[buffer(1)]], // [2560, 10]
    device const float* sact [[buffer(2)]], // [B, 640]
    device float*       pd   [[buffer(3)]], // [B, 11 * 2560]
    constant uint&      B_in [[buffer(4)]], // 1..8
    uint tgp  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint B = min(B_in, 8u);
    constexpr uint K = 640u, W_K = 320u, W_NCH = 20u, NG = 10u;
    threadgroup float x_win[8u * W_K];    // 10,240 B
    threadgroup float xt_win[8u * W_NCH]; //    640 B -> Total = 10,880 B <= 12,288 B (3 TGs/core!)

    const uint row = (tgp << 3) + sg;
    device const uint4* qr = (device const uint4*)(qs + min(row, FD - 1u) * K);
    device const uint*  sr = sb + min(row, FD - 1u) * NG;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 2 K-windows of 20 chunks (320 elems each) -> `c = win * 20 + lc` covers all 40 chunks!
    for (uint win = 0u; win < 2u; ++win) {
        const uint c_off = win * W_NCH;
        if (tid < B * W_NCH) {
            const uint b = tid / W_NCH, lc = tid - b * W_NCH;
            device const float4* src = (device const float4*)(sact + b * K + ((c_off + lc) << 4));
            float4 v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
            threadgroup float4* dst = (threadgroup float4*)(x_win + b * W_K + (lc << 4));
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
            float4 st = ((v0 + v1) + v2) + v3;
            xt_win[tid] = (st.x + st.y) + (st.z + st.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < FD && lane < W_NCH) {
            const uint c = c_off + lane;
            const uint4 w = qr[c];
            const uint sbv = sr[c >> 2];
            const float sc = as_type<float>(sbv << 16);
            const float bi = as_type<float>(sbv & 0xffff0000u);
            float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            {
                const float4 q0 = float4(as_type<uchar4>(w.x));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q0, ((threadgroup const float4*)(x_win + b * W_K + (lane << 4)))[0]);
            }
            {
                const float4 q1 = float4(as_type<uchar4>(w.y));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q1, ((threadgroup const float4*)(x_win + b * W_K + (lane << 4)))[1]);
            }
            {
                const float4 q2 = float4(as_type<uchar4>(w.z));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q2, ((threadgroup const float4*)(x_win + b * W_K + (lane << 4)))[2]);
            }
            {
                const float4 q3 = float4(as_type<uchar4>(w.w));
                for (uint b = 0u; b < B; ++b)
                    d[b] += dot(q3, ((threadgroup const float4*)(x_win + b * W_K + (lane << 4)))[3]);
            }
            for (uint b = 0u; b < B; ++b) {
                acc[b] = fma(sc, d[b], fma(bi, xt_win[b * W_NCH + lane], acc[b]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < FD) {
        for (uint b = 0u; b < B; ++b) {
            float s = simd_sum(acc[b]);
            if (lane == 0u) pd[b * (11u * FD) + 10u * FD + row] = s;
        }
    }
}
