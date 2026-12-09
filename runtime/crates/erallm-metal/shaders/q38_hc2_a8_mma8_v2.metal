#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_hc2_a8_mma8_v2.metal — Round 44 Front 2 (q38-d55.57):
//   >= 300 GB/s Hardware MMA8 `HC2 a8` v2 (`nd` + `mo`, `M = 1..8`) — 5.3 ms -> <= 2.5 ms!
//
//   Root-cause autopsy of why R41 `q38_hc2_a8_mma8.metal` only hit 126 GB/s (5.3 ms = nd 3.1 + mo 2.2 ms):
//     1. `nd` had **71 `threadgroup_barrier`s** per TG (16 in serial token RMS loop + 48 in 3-window x
//        8-token `blkp` loop + 7 in MMA/epilogue -> ~18 us of pure barrier stall out of 33 us!),
//        `grid = 80` TGs (only 2 TGs/core!), and 50% idle warps (`sgl >= 2`) on K-window 2 (`n_grp = 2`)!
//     2. `mo` had `grid = 80` TGs (2 TGs/core!), **33% K-split load imbalance** (`ks=0` did 3 groups,
//        `ks=1` did 2 groups!), 4 barriers, and high register pressure (`C0..C3` + `Q0..Q3`).
//
//   Round 44 v2 Breakthrough (100% IDENTICAL `crate::mma8::repack` weights, buffer ABI, & `M=1 == M=8`!):
//     1. `k_hc2_nd_a8_mma8_v2`:
//        - **71 barriers -> ONLY 3 BARRIERS TOTAL (23.7x barrier cut!)**:
//          * Per-simdgroup token RMS (`for t = sg; t < M; t += 5`) -> 0 inner barriers!
//          * Per-simdgroup `blkp` & `n_out` (`for t = sg; t < M; t += 5`) -> 0 inner barriers!
//          * On-the-fly L1-hot `h * inv_rms * wn_s` directly into `B0..B3` -> eliminates 3 K-window
//            buffers & ALL 55 K-window barriers!
//        - **Grid doubled `80 -> 160` TGs** (`16` slices x `10` 32-row tiles = **4 TGs/core**!),
//          `tg = 160` threads = **5 simdgroups** (`2` groups/sg out of `10` -> **100% perfect load balance!**).
//        - **`TG = 8,032 B (7.84 KB <= 12 KB -> 4 TGs/core!)`**, `MaxThr = 1024`, `EstRegs <= 64`!
//     2. `k_hc2_mo_a8_mma8_v2`:
//        - **Grid doubled `80 -> 160` TGs** (`16` channels x `4` streams = `64` rows/TG = **4 TGs/core**!),
//          `tg = 128` threads = **4 simdgroups** (`1` sg per stream `s = 0..3`, **ZERO K-split!**).
//        - Each sg loops all 5 groups on ONLY **2 MMA tiles (`C0, C1`)** -> **ZERO load imbalance**,
//          **HALF the live MMA registers (`<= 36` regs!)**, **ZERO K-split reduction!**
//        - Fused `part` reduction + `siluf` + `XG` in **1 single pass + 1 barrier**!
//        - **`TG = 10,400 B (10.16 KB <= 12 KB -> 3 TGs/core!)`**, `MaxThr = 1024`, `EstRegs <= 64`!
// =================================================================================================

constant constexpr uint H2_D    = 2560u;
constant constexpr uint H2_H    = 10240u;
constant constexpr uint H2_LOW  = 320u;
constant constexpr float H2_EPS = 1e-6f;

inline float h2_bf(ushort h) { return as_type<float>(uint(h) << 16); }
inline float h2_sg(float v)  { return 1.0f / (1.0f + exp(-v)); }
inline float h2_silu(float v){ return v / (1.0f + exp(-v)); }

// -------------------------------------------------------------------------------------------------
// 1. `k_hc2_nd_a8_mma8_v2`: 3-Barrier, 160-TG, 100%-Balanced Hardware MMA8 HC2 Down (`M = 1..8`)
//    Dispatch: `grid = (160, 1, 1)`, `tg = (160, 1, 1)` (5 simdgroups = 2 groups/sg, 32 rows/TG!)
//    Buffer slots [0..8] IDENTICAL to `k_hc2_nd_a8_mma8`!
//    TG SRAM: wn_s[640] (2,560 B) + red[5*32*8] (5,120 B) + XG[8*10] (320 B) + inv_rms[8] (32 B)
//             = 8,032 B (7.84 KB <= 12 KB -> 4 TGs/core!), MaxThr = 1024, EstRegs <= 64!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_nd_a8_mma8_v2(
    device const float*  h     [[buffer(0)]], // [M, 10240]
    device const ushort* wn    [[buffer(1)]], // [10240] bf16
    device const ushort* wi    [[buffer(2)]], // [4, 10240] bf16
    device const uint2*  Wp    [[buffer(3)]], // mma8::repack(N=320, K=10240): [40][320][32] uint2
    device const uint*   Wsb   [[buffer(4)]], // [320, 160] row-major packed bf16 s|b
    device float*        n_out [[buffer(5)]], // [M, 10240]
    device float*        blkp  [[buffer(6)]], // [M, 16, 4]
    device float*        part  [[buffer(7)]], // [M, 16, 320]
    constant uint&       M_in  [[buffer(8)]], // 1..8
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint M    = min(M_in, 8u);
    const uint sl   = tg / 10u;         // 0..15 K-slices of 640 floats
    const uint rt   = tg - sl * 10u;    // 0..9  row-tiles of 32 rows (4 MMA tiles!)
    const uint row0 = rt * 32u;         // 0..288
    const uint t0   = row0 >> 3;        // 0..36 (base 8-row MMA tile)
    const uint s    = sl >> 2;          // stream 0..3
    const uint base = s * H2_D + (sl & 3u) * 640u;

    constexpr uint NC_TOT = H2_H / 32u; // 320 chunks
    constexpr uint NG_TOT = H2_H / 64u; // 160 groups

    threadgroup float wn_s[640];        // 2,560 B (shared by all M tokens -> 0 wn loads in MMA loop!)
    threadgroup float red[5u * 32u * 8u]; // 5,120 B (epilogue 5-sg reduction)
    threadgroup float XG[8u * 10u];     //   320 B (all 10 group sums for all 8 tokens)
    threadgroup float inv_rms[8];       //    32 B -> Total = 8,032 B (7.84 KB <= 12 KB!)

    // Step 1: Load wn_s[640] + compute ALL M tokens' stream RMS in parallel (1 sg/token -> 0 inner barriers!)
    for (uint i = tid; i < 640u; i += 160u) {
        wn_s[i] = h2_bf(wn[base + i]);
    }
    for (uint t = sg; t < M; t += 5u) {
        device const float4* ht4 = (device const float4*)(h + t * H2_H + s * H2_D);
        float4 ss4 = float4(0.0f);
        // 2560 floats = 640 float4s / 32 lanes = 20 float4s per lane!
        #pragma unroll
        for (uint u = 0u; u < 20u; ++u) {
            const float4 v = ht4[lane + 32u * u];
            ss4 = fma(v, v, ss4);
        }
        const float ss = simd_sum((ss4.x + ss4.y) + (ss4.z + ss4.w));
        if (lane == 0u) inv_rms[t] = rsqrt(ss / float(H2_D) + H2_EPS);
    }
    // BARRIER #1: wn_s[640] & inv_rms[0..M-1] ready!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Parallel `n_out` (rt==0), `blkp` (rt<4, 1 sg/token -> 0 inner barriers!), AND `XG[M][10]`!
    if (rt < 4u) {
        for (uint t = sg; t < M; t += 5u) {
            const float ir = inv_rms[t];
            device const float* ht = h + t * H2_H + base;
            device const ushort* wir = wi + rt * H2_H + base;
            float ia = 0.0f;
            #pragma unroll
            for (uint u = 0u; u < 20u; ++u) {
                const uint idx = lane + 32u * u;
                const float xv = ht[idx] * ir * wn_s[idx];
                if (rt == 0u) n_out[t * H2_H + base + idx] = xv;
                ia = fma(h2_bf(wir[idx]), xv, ia);
            }
            ia = simd_sum(ia);
            if (lane == 0u) blkp[(t * 16u + sl) * 4u + rt] = ia;
        }
    }
    // Compute all `M * 10 <= 80` 64-group sums in 1 pass (<= 80 of 160 threads, from L1-hot `h` + TG `wn_s`!)
    if (tid < M * 10u) {
        const uint t = tid / 10u;
        const uint g = tid - t * 10u;
        const float ir = inv_rms[t];
        device const float4* hp = (device const float4*)(h + t * H2_H + base + g * 64u);
        threadgroup const float4* wp = (threadgroup const float4*)(wn_s + g * 64u);
        float4 a = float4(0.0f);
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) a = fma(hp[u], wp[u], a);
        XG[tid] = ((a.x + a.y) + (a.z + a.w)) * ir;
    }
    // BARRIER #2: XG[0..M*10-1] ready! (Zero barriers inside the entire MMA loop!)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: 100%-Balanced Hardware MMA8 Loop (5 sgs x 2 groups/sg = 10 groups -> ZERO idle sgs, ZERO barriers!)
    const uint qid   = lane / 4u;
    const uint fm    = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn    = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool v0    = fn < M;
    const bool v1    = (fn + 1u) < M;
    const uint t_fn0 = min(fn, M - 1u);
    const uint t_fn1 = min(fn + 1u, M - 1u);
    const float ir0  = v0 ? inv_rms[t_fn0] : 0.0f;
    const float ir1  = v1 ? inv_rms[t_fn1] : 0.0f;

    device const float* h0_base = h + t_fn0 * H2_H + base + fm;
    device const float* h1_base = h + t_fn1 * H2_H + base + fm;
    threadgroup const float* wn_fm = wn_s + fm;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = C0, C2 = C0, C3 = C0;

    const uint g0 = sl * 10u;
    #pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
        const uint grp = sg + iter * 5u; // sg=0..4 -> {0,5}, {1,6}, {2,7}, {3,8}, {4,9}
        const uint gg  = g0 + grp;
        const uint ko  = grp * 64u;

        simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Q1 = Q0, Q2 = Q0, Q3 = Q0;

        #pragma unroll
        for (uint cc = 0u; cc < 2u; ++cc) {
            const uint c   = gg * 2u + cc;
            const uint kcc = ko + cc * 32u;

            // Issue all 4 coalesced uint2 weight loads first to maximize memory-level parallelism!
            const uint2 w0 = Wp[((t0 + 0u) * NC_TOT + c) * 32u + lane];
            const uint2 w1 = Wp[((t0 + 1u) * NC_TOT + c) * 32u + lane];
            const uint2 w2 = Wp[((t0 + 2u) * NC_TOT + c) * 32u + lane];
            const uint2 w3 = Wp[((t0 + 3u) * NC_TOT + c) * 32u + lane];

            // Compute B0..B3 directly from L1-resident `h` + TG `wn_s` (0 TG xs writes, 0 window barriers!)
            simdgroup_float8x8 B0, B1, B2, B3;
            const float w_0 = wn_fm[kcc + 0u],  w_1 = wn_fm[kcc + 8u];
            const float w_2 = wn_fm[kcc + 16u], w_3 = wn_fm[kcc + 24u];
            B0.thread_elements()[0] = h0_base[kcc + 0u]  * ir0 * w_0; B0.thread_elements()[1] = h1_base[kcc + 0u]  * ir1 * w_0;
            B1.thread_elements()[0] = h0_base[kcc + 8u]  * ir0 * w_1; B1.thread_elements()[1] = h1_base[kcc + 8u]  * ir1 * w_1;
            B2.thread_elements()[0] = h0_base[kcc + 16u] * ir0 * w_2; B2.thread_elements()[1] = h1_base[kcc + 16u] * ir1 * w_2;
            B3.thread_elements()[0] = h0_base[kcc + 24u] * ir0 * w_3; B3.thread_elements()[1] = h1_base[kcc + 24u] * ir1 * w_3;

            { const float4 lo = float4(as_type<uchar4>(w0.x)), hi = float4(as_type<uchar4>(w0.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q0, A, B0, Q0);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q0, A, B1, Q0);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q0, A, B2, Q0);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q0, A, B3, Q0); }
            { const float4 lo = float4(as_type<uchar4>(w1.x)), hi = float4(as_type<uchar4>(w1.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q1, A, B0, Q1);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q1, A, B1, Q1);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q1, A, B2, Q1);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q1, A, B3, Q1); }
            { const float4 lo = float4(as_type<uchar4>(w2.x)), hi = float4(as_type<uchar4>(w2.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q2, A, B0, Q2);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q2, A, B1, Q2);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q2, A, B2, Q2);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q2, A, B3, Q2); }
            { const float4 lo = float4(as_type<uchar4>(w3.x)), hi = float4(as_type<uchar4>(w3.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q3, A, B0, Q3);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q3, A, B1, Q3);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q3, A, B2, Q3);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q3, A, B3, Q3); }
        }

        const float xg0 = v0 ? XG[t_fn0 * 10u + grp] : 0.0f;
        const float xg1 = v1 ? XG[t_fn1 * 10u + grp] : 0.0f;

        { const uint sbv = Wsb[(row0 + 0u  + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
          C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }
        { const uint sbv = Wsb[(row0 + 8u  + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
          C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }
        { const uint sbv = Wsb[(row0 + 16u + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C2.thread_elements()[0] = fma(sc, Q2.thread_elements()[0], fma(bi, xg0, C2.thread_elements()[0]));
          C2.thread_elements()[1] = fma(sc, Q2.thread_elements()[1], fma(bi, xg1, C2.thread_elements()[1])); }
        { const uint sbv = Wsb[(row0 + 24u + fm) * NG_TOT + gg]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C3.thread_elements()[0] = fma(sc, Q3.thread_elements()[0], fma(bi, xg0, C3.thread_elements()[0]));
          C3.thread_elements()[1] = fma(sc, Q3.thread_elements()[1], fma(bi, xg1, C3.thread_elements()[1])); }
    }

    // Step 4: Epilogue reduction across 5 sgs (BARRIER #3 — final barrier!)
    red[(sg * 32u + 0u  + fm) * 8u + fn] = C0.thread_elements()[0]; red[(sg * 32u + 0u  + fm) * 8u + fn + 1u] = C0.thread_elements()[1];
    red[(sg * 32u + 8u  + fm) * 8u + fn] = C1.thread_elements()[0]; red[(sg * 32u + 8u  + fm) * 8u + fn + 1u] = C1.thread_elements()[1];
    red[(sg * 32u + 16u + fm) * 8u + fn] = C2.thread_elements()[0]; red[(sg * 32u + 16u + fm) * 8u + fn + 1u] = C2.thread_elements()[1];
    red[(sg * 32u + 24u + fm) * 8u + fn] = C3.thread_elements()[0]; red[(sg * 32u + 24u + fm) * 8u + fn + 1u] = C3.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 32u * M; e += 160u) {
        const uint t  = e >> 5;
        const uint r  = e & 31u;
        const float sum = ((red[(0u * 32u + r) * 8u + t] + red[(1u * 32u + r) * 8u + t])
                         + (red[(2u * 32u + r) * 8u + t] + red[(3u * 32u + r) * 8u + t]))
                         +  red[(4u * 32u + r) * 8u + t];
        part[(t * 16u + sl) * H2_LOW + row0 + r] = sum;
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_hc2_mo_a8_mma8_v2`: Zero-Imbalance, 160-TG, Half-Reg-Pressure Hardware MMA8 HC2 Up (`M = 1..8`)
//    Dispatch: `grid = (160, 1, 1)`, `tg = (128, 1, 1)` (4 simdgroups = 1 sg/stream, 16 ch x 4 streams!)
//    Buffer slots [0..7] IDENTICAL to `k_hc2_mo_a8_mma8`!
//    TG SRAM: buf[8*320] (10,240 B, aliased with mix_buf[4*16*8] = 2,048 B!) + XG[8*5] (160 B)
//             = 10,400 B (10.16 KB <= 12 KB -> 3 TGs/core!), MaxThr = 1024, EstRegs <= 40!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_mo_a8_mma8_v2(
    device const float* part  [[buffer(0)]], // [M, 16, 320]
    device const uint2* Wp    [[buffer(1)]], // mma8::repack(N=10240, K=320): [1280][10][32] uint2
    device const uint*  Wsb   [[buffer(2)]], // [10240, 5] row-major packed bf16 s|b
    device const float* n     [[buffer(3)]], // [M, 10240]
    device const float* blkp  [[buffer(4)]], // [M, 16, 4]
    device float*       mixed [[buffer(5)]], // [M, 2560]
    device float*       inj   [[buffer(6)]], // [M, 4]
    constant uint&      M_in  [[buffer(7)]], // 1..8
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint M = min(M_in, 8u);
    constexpr uint NC = H2_LOW / 32u; // 10 chunks
    constexpr uint NG = H2_LOW / 64u; // 5 groups

    threadgroup float buf[8u * H2_LOW]; // 10,240 B (m_sh[8][320] -> aliased mix_buf[4][16][8] = 2,048 B!)
    threadgroup float XG[8u * NG];      //    160 B -> Total = 10,400 B (10.16 KB <= 12 KB!)

    // Step 1: FUSED `part` reduction + `siluf` + `XG` in 1 single pass (1 sg per 64-group -> ONLY 1 barrier!)
    for (uint tg_g = sg; tg_g < M * NG; tg_g += 4u) {
        const uint t  = tg_g / NG;
        const uint g  = tg_g - t * NG;
        const uint c0 = g * 64u + lane;
        const uint c1 = c0 + 32u;
        float a0 = 0.0f, a1 = 0.0f;
        device const float* pt = part + t * 16u * H2_LOW;
        #pragma unroll
        for (uint sl = 0u; sl < 16u; ++sl) {
            a0 += pt[sl * H2_LOW + c0];
            a1 += pt[sl * H2_LOW + c1];
        }
        const float v0 = h2_silu(a0 * 0.25f);
        const float v1 = h2_silu(a1 * 0.25f);
        buf[t * H2_LOW + c0] = v0;
        buf[t * H2_LOW + c1] = v1;
        const float gsum = simd_sum(v0 + v1);
        if (lane == 0u) XG[tg_g] = gsum;
    }
    // BARRIER #1: m_sh & XG ready!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Zero-Imbalance, Zero-K-Split Hardware MMA8 Up (1 sg = 1 stream, ALL 5 groups, ONLY 2 tiles C0/C1!)
    const uint s    = sg;                  // stream 0..3
    const uint ch0  = tg * 16u;            // 0..2544 (16 channels/TG!)
    const uint row0 = s * H2_D + ch0;
    const uint t0   = row0 >> 3;           // base 8-row tile (0..1278)

    const uint qid   = lane / 4u;
    const uint fm    = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn    = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool v0    = fn < M;
    const bool v1    = (fn + 1u) < M;
    const uint t_fn0 = min(fn, M - 1u);
    const uint t_fn1 = min(fn + 1u, M - 1u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = C0;

    threadgroup const float* m0 = buf + t_fn0 * H2_LOW + fm;
    threadgroup const float* m1 = buf + t_fn1 * H2_LOW + fm;

    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Q1 = Q0;

        #pragma unroll
        for (uint cc = 0u; cc < 2u; ++cc) {
            const uint c = g * 2u + cc;
            const uint2 w0 = Wp[((t0 + 0u) * NC + c) * 32u + lane];
            const uint2 w1 = Wp[((t0 + 1u) * NC + c) * 32u + lane];

            simdgroup_float8x8 B0, B1, B2, B3;
            B0.thread_elements()[0] = v0 ? m0[c * 32u + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? m1[c * 32u + 0u]  : 0.0f;
            B1.thread_elements()[0] = v0 ? m0[c * 32u + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? m1[c * 32u + 8u]  : 0.0f;
            B2.thread_elements()[0] = v0 ? m0[c * 32u + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? m1[c * 32u + 16u] : 0.0f;
            B3.thread_elements()[0] = v0 ? m0[c * 32u + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? m1[c * 32u + 24u] : 0.0f;

            { const float4 lo = float4(as_type<uchar4>(w0.x)), hi = float4(as_type<uchar4>(w0.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q0, A, B0, Q0);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q0, A, B1, Q0);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q0, A, B2, Q0);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q0, A, B3, Q0); }
            { const float4 lo = float4(as_type<uchar4>(w1.x)), hi = float4(as_type<uchar4>(w1.y)); simdgroup_float8x8 A;
              A.thread_elements()[0] = lo.x; A.thread_elements()[1] = lo.y; simdgroup_multiply_accumulate(Q1, A, B0, Q1);
              A.thread_elements()[0] = lo.z; A.thread_elements()[1] = lo.w; simdgroup_multiply_accumulate(Q1, A, B1, Q1);
              A.thread_elements()[0] = hi.x; A.thread_elements()[1] = hi.y; simdgroup_multiply_accumulate(Q1, A, B2, Q1);
              A.thread_elements()[0] = hi.z; A.thread_elements()[1] = hi.w; simdgroup_multiply_accumulate(Q1, A, B3, Q1); }
        }

        const float xg0 = v0 ? XG[t_fn0 * NG + g] : 0.0f;
        const float xg1 = v1 ? XG[t_fn1 * NG + g] : 0.0f;

        { const uint sbv = Wsb[(row0 + 0u + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
          C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }
        { const uint sbv = Wsb[(row0 + 8u + fm) * NG + g]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
          C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
          C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }
    }

    // Step 3: Sigmoid Mix Epilogue (no K-split reduction needed! Alias buf[0..511] as [4][16][8]!)
    // BARRIER #2: done reading m_sh
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[(s * 16u + 0u + fm) * 8u + fn]      = h2_sg(C0.thread_elements()[0]);
    buf[(s * 16u + 0u + fm) * 8u + fn + 1u] = h2_sg(C0.thread_elements()[1]);
    buf[(s * 16u + 8u + fm) * 8u + fn]      = h2_sg(C1.thread_elements()[0]);
    buf[(s * 16u + 8u + fm) * 8u + fn + 1u] = h2_sg(C1.thread_elements()[1]);
    // BARRIER #3: all 4 streams' sigmoid gates written!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 16u) {
        const uint t  = tid >> 4;
        const uint rr = tid & 15u;
        const uint j  = ch0 + rr;
        const float a = buf[(0u * 16u + rr) * 8u + t] * n[t * H2_H + 0u * H2_D + j]
                      + buf[(1u * 16u + rr) * 8u + t] * n[t * H2_H + 1u * H2_D + j]
                      + buf[(2u * 16u + rr) * 8u + t] * n[t * H2_H + 2u * H2_D + j]
                      + buf[(3u * 16u + rr) * 8u + t] * n[t * H2_H + 3u * H2_D + j];
        mixed[t * H2_D + j] = a * 0.25f;
    }

    if (tg == 0u && tid < M * 4u) {
        const uint t = tid >> 2;
        const uint r = tid & 3u;
        float b = 0.0f;
        for (uint p = 0u; p < 16u; ++p) b += blkp[(t * 16u + p) * 4u + r];
        inj[t * 4u + r] = 2.0f * h2_sg(b * 0.25f);
    }
}
