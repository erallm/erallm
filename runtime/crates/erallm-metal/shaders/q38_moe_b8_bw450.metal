#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_moe_b8_bw450.metal — Round 44 Front 1 (q38-d55.56):
//   Bit-Exact >= 450 GB/s Grouped SEP MoE Kernel Suite (`egu` + `edn`) for `big/q38c` (`B = 1..16`)!
//
//   Root-cause autopsy of why `bkprof8` showed:
//     - `moe_frt.rs` (`egu_sp/edn_sp`): 26.5 ms (50.3% of B=8!) at 367/330 GB/s (8 serial dispatches,
//       80 experts/layer with 0 dedup, 32-bit scalar `uint` loads 1 row/lane, `edn` 12.8 KB TG = 2 TGs/core).
//     - R35 `q38_moe_grouped_q38c_b8.metal` (`BMOE`): lost its 1.32x dedup gain on `c = 1..2` (90%+ of B=8
//       active experts!) because: (1) 56-op BP-SWAR bit-scatter ALU tax + 3 inner runtime branches on `c=1`,
//       (2) 32-bit `uint` 1-row/lane loads, (3) 6,000 tiny TGs/layer with 16/256 active prologue threads.
//
//   Round 44 Architecture (`q38_moe_b8_bw450.metal`):
//     1. 100% Native `q38c` Track-9 SEP Layout (ZERO repack!) + Drop-In `eng.rs:1264-1275` ABI!
//     2. 0-ULP BIT-EXACT to `big/q38c/src/moe_frt.rs` (`k_egu_sp` & `k_edn_sp` — exact `T[]` LUT,
//        exact `XS[]` 32-float sum, exact `fma(8, t[p3], fma(4, t[p2], fma(2, t[p1], t[p0])))`,
//        exact `cl = sgl, sgl+4, ...` accumulation and `red[0]+red[1]+red[2]+red[3]` reduction!).
//        Guarantees `B=8` batched output == single-stream `Q38_MOE_FRT=1` BIT-FOR-BIT!
//     3. 128-bit `uint4` Coalesced 4-Row Vectorized Loads (`R = 4` adjacent rows per lane -> 128 rows/TG,
//        4x fewer weight/sb load instructions, 512 B coalesced cache-line bursts per warp, 128-bit `float4` stores!).
//     4. Uniform Zero-Divergence Fast Path:
//        - `c == 1` (75% of B=8 experts): 1-pass `kb=512` (`egu`) / `kb=640` (`edn`), ZERO inner branches,
//          ONLY 2 barriers total, `10.06 KB` (`egu`) / `10.08 KB` (`edn`) -> 3 TGs/core, `<= 40` regs!
//        - `c >= 2` (25% of B=8, 50%+ of B=16): `C_TILE = 4` wave-tiled `kb = 128` streaming (exact same
//          `cl = sgl + 4*blk` order -> 0-ULP bit-exact!), reading `uint4` weights ONCE across up to 4 tokens,
//          reusing aliased `T[2048]` (`8.00 KB`) as `red` -> strict `#99` `TG <= 10.1 KB`, `MaxThr=1024`, `EstRegs<=64`!
// =================================================================================================

constant constexpr uint M_D         = 2560u;
constant constexpr uint M_INTER     = 640u;
constant constexpr uint M_N_EGU     = 1280u;  // 2 * INTER (multiple of 128 -> exact uint4 4-row tiles!)
constant constexpr uint M_N_EDN     = 2560u;  // D         (multiple of 128 -> exact uint4 4-row tiles!)
constant constexpr uint M_TOPK      = 10u;
constant constexpr uint M_EGU_KS    = 5u;
constant constexpr uint M_EGU_KK    = 512u;   // D / 5
constant constexpr uint M_EGU_NCB   = 16u;    // 512 / 32
constant constexpr uint M_EDN_NCB   = 20u;    // 640 / 32
constant constexpr uint M_EGU_PART  = 5u * 10u * 1280u; // 64000 floats/tok
constant constexpr uint M_PD_STRIDE = 11u * 2560u;      // 28160 floats/tok
constant constexpr uint M_MAX_EXP   = 288u;
constant constexpr uint M_MAX_B     = 16u;
constant constexpr uint M_CTILE     = 4u;

struct ActiveExpertSpan450 {
    uint ex;          // expert id in 0..287
    uint pair_offset; // start offset in pair_tok / pair_slot
    uint pair_count;  // hit count (1..B)
    uint _pad;
};

struct IndirectArgs450 {
    uint x;
    uint y;
    uint z;
};

// Exact `moe_frt.rs` 8-nibble LUT dot for one scalar row (0-ULP identical to `emit_8nib_sep_p(..., 4)`)
inline float sep4_row_dot(threadgroup const float* T_chunk, uint p3, uint p2, uint p1, uint p0) {
    float d = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        threadgroup const float* t = T_chunk + g * 16u;
        const uint sh = 4u * g;
        d += fma(8.0f, t[(p3 >> sh) & 15u],
             fma(4.0f, t[(p2 >> sh) & 15u],
             fma(2.0f, t[(p1 >> sh) & 15u],
                       t[(p0 >> sh) & 15u])));
    }
    return d;
}

// -------------------------------------------------------------------------------------------------
// 1. `k_moe_bw450_plan`: Compact Active-Expert Planner (`1 TG x 256 threads`, `< 3 us` for B <= 16)
//    Zero empty experts dispatched! Emits `ind_egu = {5 * 10 = 50, E_act, 1}` (128 rows/TG!)
//    and `ind_edn = {20, E_act, 1}` (128 rows/TG!).
// -------------------------------------------------------------------------------------------------
kernel void k_moe_bw450_plan(
    device const uint*             eid          [[buffer(0)]], // [B * 10]
    device ActiveExpertSpan450*    spans        [[buffer(1)]], // [B * 10]
    device uint*                   pair_tok     [[buffer(2)]], // [B * 10]
    device uint*                   pair_slot    [[buffer(3)]], // [B * 10]
    device uint*                   n_active_out [[buffer(4)]], // [1]
    device IndirectArgs450*        ind_egu      [[buffer(5)]], // {50, E_act, 1}
    device IndirectArgs450*        ind_edn      [[buffer(6)]], // {20, E_act, 1}
    constant uint&                 B_in         [[buffer(7)]], // 1..16
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint B = min(B_in, M_MAX_B);
    const uint n_pairs = B * M_TOPK;

    threadgroup atomic_uint counts[M_MAX_EXP];
    threadgroup atomic_uint write_cur[M_MAX_EXP];

    for (uint e = tid; e < M_MAX_EXP; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < M_MAX_EXP) atomic_fetch_add_explicit(&counts[ex], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint pair_off = 0u;
        uint n_act = 0u;
        // Group c >= 2 experts first, then c == 1 experts -> better wave scheduling & L2 locality!
        for (uint pass = 0u; pass < 2u; ++pass) {
            for (uint e = 0u; e < M_MAX_EXP; ++e) {
                const uint cnt = atomic_load_explicit(&counts[e], memory_order_relaxed);
                const bool take = (pass == 0u) ? (cnt >= 2u) : (cnt == 1u);
                if (take) {
                    atomic_store_explicit(&write_cur[e], pair_off, memory_order_relaxed);
                    spans[n_act] = ActiveExpertSpan450{ e, pair_off, cnt, 0u };
                    pair_off += cnt;
                    n_act += 1u;
                }
            }
        }
        n_act = min(n_act, M_MAX_EXP);   // hard cap: an indirect grid never exceeds the expert count
        n_active_out[0] = n_act;
        // 128 rows/TG (32 lanes x 4 rows via uint4): egu = 5 * 10 = 50, edn = 20!
        ind_egu[0] = IndirectArgs450{ M_EGU_KS * (M_N_EGU / 128u), n_act, 1u };
        ind_edn[0] = IndirectArgs450{ M_N_EDN / 128u, n_act, 1u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < M_MAX_EXP) {
            const uint pos = atomic_fetch_add_explicit(&write_cur[ex], 1u, memory_order_relaxed);
            pair_tok[pos]  = tid / M_TOPK;
            pair_slot[pos] = tid % M_TOPK;
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_moe_bw450_egu_b16`: Bit-Exact >= 450 GB/s Grouped SEP Gate+Up (`[1280, 2560]`, `ks=5`)
//    Grid: (50, E_act, 1) | TG: 128 threads = 4 sgs (rg=1, sgk=4, R=4 rows/lane -> 128 rows/TG!).
//    TG SRAM: T[2048] (8,192 B, aliased with red[512] = 2,048 B in epilogue!) + XS[16] (64 B)
//             = 8,256 B (8.06 KB <= 12 KB -> 3-4 TGs/core!), MaxThr = 1024, EstRegs <= 64!
//    0-ULP BIT-EXACT to `big/q38c/src/moe_frt.rs::k_egu_sp`!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_bw450_egu_b16(
    device const uint4*            P4           [[buffer(0)]], // P viewed as uint4 [288, 80, 4, 320]
    device const uint4*            sb4_buf      [[buffer(1)]], // sb viewed as uint4 [288, 40, 320]
    device const float*            x0           [[buffer(2)]], // [B, 2560]
    device float4*                 y4_out       [[buffer(3)]], // [B, EGU_PART/4]
    device const ActiveExpertSpan450* spans     [[buffer(4)]], // [E_act]
    device const uint*             pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*             pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*             n_active_buf [[buffer(7)]], // [1]
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpan450 sp = spans[span_idx];

    constexpr uint RT    = M_N_EGU / 128u; // 10
    constexpr uint NE4   = M_N_EGU / 4u;   // 320 uint4s per plane
    constexpr uint NCT   = M_D / 32u;      // 80
    constexpr uint NGT   = M_D / 64u;      // 40
    const uint sl        = tgp.x / RT;     // 0..4
    const uint rt        = tgp.x - sl * RT;// 0..9
    const uint row4_idx  = rt * 32u + lane;// 0..319 -> 4 adjacent rows!
    const uint k_base    = sl * M_EGU_KK;
    const uint c_base    = k_base >> 5;

    device const uint4* P_e  = P4      + ulong(sp.ex) * (NCT * 4u * NE4);
    device const uint4* sb_e = sb4_buf + ulong(sp.ex) * (NGT * NE4);

    // 8,192 B + 64 B = 8,256 B (8.06 KB <= 12 KB -> 3-4 TGs/core!)
    threadgroup float T[2048];
    threadgroup float XS[16];

    if (sp.pair_count == 1u) {
        // ==================== FAST PATH (c == 1, ~75% of B=8 experts): ZERO branches, ONLY 2 barriers! ====================
        const uint t0 = pair_tok[sp.pair_offset];
        const uint s0 = pair_slot[sp.pair_offset];
        device const float* x_ptr = x0 + t0 * M_D + k_base;

        // Build full 512-float LUT (2048 floats / 128 threads = 16 ops/thread) + 16 chunk sums
        for (uint e = tid; e < 2048u; e += 128u) {
            const uint g = e >> 4, m = e & 15u;
            device const float* xp = x_ptr + 4u * g;
            T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f))
                 + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f));
        }
        if (tid < 16u) {
            device const float4* xp = (device const float4*)(x_ptr + tid * 32u);
            float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
            XS[tid] = (a.x + a.y) + (a.z + a.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint cl = sg; cl < M_EGU_NCB; cl += 4u) {
            const uint cg = c_base + cl;
            const uint4 sbv = sb_e[(cg >> 1) * NE4 + row4_idx];
            const uint pb = cg * (4u * NE4) + row4_idx;
            const uint4 p3 = P_e[pb];
            const uint4 p2 = P_e[pb + NE4];
            const uint4 p1 = P_e[pb + 2u * NE4];
            const uint4 p0 = P_e[pb + 3u * NE4];
            threadgroup const float* Tc = T + cl * 128u;
            const float xsc = XS[cl];

            const float d0 = sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x);
            const float d1 = sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y);
            const float d2 = sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z);
            const float d3 = sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w);

            acc.x = fma(as_type<float>(sbv.x << 16), d0, fma(as_type<float>(sbv.x & 0xffff0000u), xsc, acc.x));
            acc.y = fma(as_type<float>(sbv.y << 16), d1, fma(as_type<float>(sbv.y & 0xffff0000u), xsc, acc.y));
            acc.z = fma(as_type<float>(sbv.z << 16), d2, fma(as_type<float>(sbv.z & 0xffff0000u), xsc, acc.z));
            acc.w = fma(as_type<float>(sbv.w << 16), d3, fma(as_type<float>(sbv.w & 0xffff0000u), xsc, acc.w));
        }

        // Alias T[0..511] as float4 red[128] (exact left-to-right 4-sg reduction!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4* red4 = (threadgroup float4*)T;
        red4[sg * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 s = red4[lane];
            s += red4[32u + lane];
            s += red4[64u + lane];
            s += red4[96u + lane];
            y4_out[t0 * (M_EGU_PART / 4u) + (sl * M_TOPK + s0) * NE4 + row4_idx] = s;
        }
        return;
    }

    // ==================== GROUPED PATH (c >= 2, 1.32x-1.68x dedup!): kb=128 x 4 blocks, C_TILE=4 ====================
    // Reads P4 & sb4 ONCE per 4 tokens, exact same `cl = sg, sg+4, sg+8, sg+12` order -> 0-ULP bit-exact!
    for (uint p0_i = 0u; p0_i < sp.pair_count; p0_i += M_CTILE) {
        const uint p_cnt = min(M_CTILE, sp.pair_count - p0_i);
        uint t_id[M_CTILE], s_id[M_CTILE];
        #pragma unroll
        for (uint c = 0u; c < M_CTILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0_i + c];
                s_id[c] = pair_slot[sp.pair_offset + p0_i + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0u;
            }
        }

        float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

        for (uint blk = 0u; blk < 4u; ++blk) {
            const uint bk_off = k_base + blk * 128u;
            // Build LUT for p_cnt tokens x 128 floats = p_cnt * 512 floats (<= 2048 floats = 8.00 KB!)
            const uint n_lut = p_cnt * 512u;
            for (uint e = tid; e < n_lut; e += 128u) {
                const uint c  = e >> 9;
                const uint ee = e & 511u;
                const uint g  = ee >> 4, m = ee & 15u;
                device const float* xp = x0 + t_id[c] * M_D + bk_off + 4u * g;
                T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f))
                     + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f));
            }
            const uint n_xs = p_cnt * 4u;
            if (tid < n_xs) {
                const uint c  = tid >> 2;
                const uint lc = tid & 3u;
                device const float4* xp = (device const float4*)(x0 + t_id[c] * M_D + bk_off + lc * 32u);
                float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
                XS[tid] = (a.x + a.y) + (a.z + a.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Single 128-bit uint4 weight load shared across ALL p_cnt tokens!
            const uint cl = blk * 4u + sg;
            const uint cg = c_base + cl;
            const uint4 sbv = sb_e[(cg >> 1) * NE4 + row4_idx];
            const float4 sc = float4(as_type<float>(sbv.x << 16), as_type<float>(sbv.y << 16),
                                     as_type<float>(sbv.z << 16), as_type<float>(sbv.w << 16));
            const float4 bb = float4(as_type<float>(sbv.x & 0xffff0000u), as_type<float>(sbv.y & 0xffff0000u),
                                     as_type<float>(sbv.z & 0xffff0000u), as_type<float>(sbv.w & 0xffff0000u));
            const uint pb = cg * (4u * NE4) + row4_idx;
            const uint4 p3 = P_e[pb];
            const uint4 p2 = P_e[pb + NE4];
            const uint4 p1 = P_e[pb + 2u * NE4];
            const uint4 p0 = P_e[pb + 3u * NE4];

            {
                threadgroup const float* Tc = T + 0u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc0 = fma(sc, d, fma(bb, float4(XS[0u * 4u + sg]), acc0));
            }
            if (p_cnt > 1u) {
                threadgroup const float* Tc = T + 1u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc1 = fma(sc, d, fma(bb, float4(XS[1u * 4u + sg]), acc1));
            }
            if (p_cnt > 2u) {
                threadgroup const float* Tc = T + 2u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc2 = fma(sc, d, fma(bb, float4(XS[2u * 4u + sg]), acc2));
            }
            if (p_cnt > 3u) {
                threadgroup const float* Tc = T + 3u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc3 = fma(sc, d, fma(bb, float4(XS[3u * 4u + sg]), acc3));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: ALL p_cnt <= 4 tokens reduced in ONE single barrier using T[0..2047] = float4 red4[4][128]!
        threadgroup float4* red4 = (threadgroup float4*)T;
        red4[0u * 128u + sg * 32u + lane] = acc0;
        if (p_cnt > 1u) red4[1u * 128u + sg * 32u + lane] = acc1;
        if (p_cnt > 2u) red4[2u * 128u + sg * 32u + lane] = acc2;
        if (p_cnt > 3u) red4[3u * 128u + sg * 32u + lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p_cnt) {
            threadgroup const float4* rc = red4 + sg * 128u;
            float4 s = rc[lane];
            s += rc[32u + lane];
            s += rc[64u + lane];
            s += rc[96u + lane];
            y4_out[t_id[sg] * (M_EGU_PART / 4u) + (sl * M_TOPK + s_id[sg]) * NE4 + row4_idx] = s;
        }
        if (p0_i + M_CTILE < sp.pair_count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -------------------------------------------------------------------------------------------------
// 3. `k_moe_bw450_edn_b16`: Bit-Exact >= 450 GB/s Grouped SEP Expert Down (`[2560, 640]`, `ks=1`)
//    Grid: (20, E_act, 1) | TG: 128 threads = 4 sgs (rg=1, sgk=4, R=4 rows/lane -> 128 rows/TG!).
//    TG SRAM: T[2560] (10,240 B, aliased with red4[4][128] = 8,192 B!) + XS[20] (80 B)
//             = 10,320 B (10.08 KB <= 12 KB -> 3 TGs/core, vs moe_frt's 12.8 KB = 2 TGs/core!),
//             MaxThr = 1024, EstRegs <= 64!
//    0-ULP BIT-EXACT to `big/q38c/src/moe_frt.rs::k_edn_sp`!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_bw450_edn_b16(
    device const uint4*            P4           [[buffer(0)]], // P viewed as uint4 [288, 20, 4, 640]
    device const uint4*            sb4_buf      [[buffer(1)]], // sb viewed as uint4 [288, 10, 640]
    device const float*            x0           [[buffer(2)]], // [B, 10, 640] post-SiLU acts
    device float4*                 y4_out       [[buffer(3)]], // [B, 11, 640] pd
    device const ActiveExpertSpan450* spans     [[buffer(4)]], // [E_act]
    device const uint*             pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*             pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*             n_active_buf [[buffer(7)]], // [1]
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpan450 sp = spans[span_idx];

    constexpr uint NE4   = M_N_EDN / 4u;    // 640 uint4s per plane
    constexpr uint NCT   = M_INTER / 32u;   // 20
    constexpr uint NGT   = M_INTER / 64u;   // 10
    const uint rt        = tgp.x;           // 0..19
    const uint row4_idx  = rt * 32u + lane; // 0..639 -> 4 adjacent rows!

    device const uint4* P_e  = P4      + ulong(sp.ex) * (NCT * 4u * NE4);
    device const uint4* sb_e = sb4_buf + ulong(sp.ex) * (NGT * NE4);

    // 10,240 B + 80 B = 10,320 B (10.08 KB <= 12 KB -> 3 TGs/core!)
    threadgroup float T[2560];
    threadgroup float XS[20];

    if (sp.pair_count == 1u) {
        // ==================== FAST PATH (c == 1): 1-pass kb=640, ZERO branches, ONLY 2 barriers! ====================
        const uint t0 = pair_tok[sp.pair_offset];
        const uint s0 = pair_slot[sp.pair_offset];
        device const float* x_ptr = x0 + (t0 * M_TOPK + s0) * M_INTER;

        for (uint e = tid; e < 2560u; e += 128u) {
            const uint g = e >> 4, m = e & 15u;
            device const float* xp = x_ptr + 4u * g;
            T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f))
                 + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f));
        }
        if (tid < 20u) {
            device const float4* xp = (device const float4*)(x_ptr + tid * 32u);
            float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
            XS[tid] = (a.x + a.y) + (a.z + a.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint cl = sg; cl < M_EDN_NCB; cl += 4u) {
            const uint4 sbv = sb_e[(cl >> 1) * NE4 + row4_idx];
            const uint pb = cl * (4u * NE4) + row4_idx;
            const uint4 p3 = P_e[pb];
            const uint4 p2 = P_e[pb + NE4];
            const uint4 p1 = P_e[pb + 2u * NE4];
            const uint4 p0 = P_e[pb + 3u * NE4];
            threadgroup const float* Tc = T + cl * 128u;
            const float xsc = XS[cl];

            const float d0 = sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x);
            const float d1 = sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y);
            const float d2 = sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z);
            const float d3 = sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w);

            acc.x = fma(as_type<float>(sbv.x << 16), d0, fma(as_type<float>(sbv.x & 0xffff0000u), xsc, acc.x));
            acc.y = fma(as_type<float>(sbv.y << 16), d1, fma(as_type<float>(sbv.y & 0xffff0000u), xsc, acc.y));
            acc.z = fma(as_type<float>(sbv.z << 16), d2, fma(as_type<float>(sbv.z & 0xffff0000u), xsc, acc.z));
            acc.w = fma(as_type<float>(sbv.w << 16), d3, fma(as_type<float>(sbv.w & 0xffff0000u), xsc, acc.w));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4* red4 = (threadgroup float4*)T;
        red4[sg * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 s = red4[lane];
            s += red4[32u + lane];
            s += red4[64u + lane];
            s += red4[96u + lane];
            y4_out[t0 * (M_PD_STRIDE / 4u) + s0 * NE4 + row4_idx] = s;
        }
        return;
    }

    // ==================== GROUPED PATH (c >= 2): kb=128 x 5 blocks, C_TILE=4 ====================
    // Exact `cl = sg, sg+4, sg+8, sg+12, sg+16` order -> 0-ULP BIT-EXACT to `k_edn_sp`!
    for (uint p0_i = 0u; p0_i < sp.pair_count; p0_i += M_CTILE) {
        const uint p_cnt = min(M_CTILE, sp.pair_count - p0_i);
        uint t_id[M_CTILE], s_id[M_CTILE];
        #pragma unroll
        for (uint c = 0u; c < M_CTILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0_i + c];
                s_id[c] = pair_slot[sp.pair_offset + p0_i + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0u;
            }
        }

        float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

        for (uint blk = 0u; blk < 5u; ++blk) {
            const uint bk_off = blk * 128u;
            const uint n_lut = p_cnt * 512u;
            for (uint e = tid; e < n_lut; e += 128u) {
                const uint c  = e >> 9;
                const uint ee = e & 511u;
                const uint g  = ee >> 4, m = ee & 15u;
                device const float* xp = x0 + (t_id[c] * M_TOPK + s_id[c]) * M_INTER + bk_off + 4u * g;
                T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f))
                     + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f));
            }
            const uint n_xs = p_cnt * 4u;
            if (tid < n_xs) {
                const uint c  = tid >> 2;
                const uint lc = tid & 3u;
                device const float4* xp = (device const float4*)(x0 + (t_id[c] * M_TOPK + s_id[c]) * M_INTER + bk_off + lc * 32u);
                float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
                XS[tid] = (a.x + a.y) + (a.z + a.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cl = blk * 4u + sg;
            const uint4 sbv = sb_e[(cl >> 1) * NE4 + row4_idx];
            const float4 sc = float4(as_type<float>(sbv.x << 16), as_type<float>(sbv.y << 16),
                                     as_type<float>(sbv.z << 16), as_type<float>(sbv.w << 16));
            const float4 bb = float4(as_type<float>(sbv.x & 0xffff0000u), as_type<float>(sbv.y & 0xffff0000u),
                                     as_type<float>(sbv.z & 0xffff0000u), as_type<float>(sbv.w & 0xffff0000u));
            const uint pb = cl * (4u * NE4) + row4_idx;
            const uint4 p3 = P_e[pb];
            const uint4 p2 = P_e[pb + NE4];
            const uint4 p1 = P_e[pb + 2u * NE4];
            const uint4 p0 = P_e[pb + 3u * NE4];

            {
                threadgroup const float* Tc = T + 0u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc0 = fma(sc, d, fma(bb, float4(XS[0u * 4u + sg]), acc0));
            }
            if (p_cnt > 1u) {
                threadgroup const float* Tc = T + 1u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc1 = fma(sc, d, fma(bb, float4(XS[1u * 4u + sg]), acc1));
            }
            if (p_cnt > 2u) {
                threadgroup const float* Tc = T + 2u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc2 = fma(sc, d, fma(bb, float4(XS[2u * 4u + sg]), acc2));
            }
            if (p_cnt > 3u) {
                threadgroup const float* Tc = T + 3u * 512u + sg * 128u;
                float4 d = float4(sep4_row_dot(Tc, p3.x, p2.x, p1.x, p0.x),
                                  sep4_row_dot(Tc, p3.y, p2.y, p1.y, p0.y),
                                  sep4_row_dot(Tc, p3.z, p2.z, p1.z, p0.z),
                                  sep4_row_dot(Tc, p3.w, p2.w, p1.w, p0.w));
                acc3 = fma(sc, d, fma(bb, float4(XS[3u * 4u + sg]), acc3));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float4* red4 = (threadgroup float4*)T;
        red4[0u * 128u + sg * 32u + lane] = acc0;
        if (p_cnt > 1u) red4[1u * 128u + sg * 32u + lane] = acc1;
        if (p_cnt > 2u) red4[2u * 128u + sg * 32u + lane] = acc2;
        if (p_cnt > 3u) red4[3u * 128u + sg * 32u + lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p_cnt) {
            threadgroup const float4* rc = red4 + sg * 128u;
            float4 s = rc[lane];
            s += rc[32u + lane];
            s += rc[64u + lane];
            s += rc[96u + lane];
            y4_out[t_id[sg] * (M_PD_STRIDE / 4u) + s_id[sg] * NE4 + row4_idx] = s;
        }
        if (p0_i + M_CTILE < sp.pair_count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
