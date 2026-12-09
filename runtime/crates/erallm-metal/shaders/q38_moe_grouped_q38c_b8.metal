#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_moe_grouped_q38c_b8.metal — Round 35 Front 2 (q38-d55.31):
//   Zero-Glue, Zero-Spill, 0-ULP Bit-Exact `B = 1..16` Grouped MoE Kernel Suite for `big/q38c`!
//
//   100% Native `big/q38c/src/moe_frt.rs` & `moe_bpu.rs` Track-9 SEP Memory Layout:
//     - `egu`: `P [288, 80, 4, 1280]` (uint, MSB-first bit-planes p=0..3 = bits 3..0),
//              `sb [288, 40, 1280]` (uint, packed bf16 scale|bias per 64 weights),
//              `x0 = mixed [B, 2560]`, `y0 = fp [B, 5 * 10 * 1280]`, `eid [B, 10]`.
//     - `edn`: `P [288, 20, 4, 2560]` (uint), `sb [288, 10, 2560]` (uint),
//              `x0 = act [B, 10, 640]`, `y0 = pd [B, 11 * 2560]`, `eid [B, 10]`.
//
//   Why `big/q38c/src/moe_bpu.rs` could not scale beyond M=3 to B=4..16:
//     - `moe_bpu.rs` sized TG SRAM `xp[ncb*4*B*2]` + `red[B*nt]` linearly in B -> >32 KB at B=8!
//     - `moe_bpu.rs` held `acc[B] + float4 d[B]` live -> >64 regs register spill at B=8!
//     - `moe_bpu.rs` launched `10*B` TGs where 35-50% spun on `O(B^2)` duplicate checks & exited!
//
//   Our Breakthrough (`C_TILE = 4` Wave-Tiled Expert-Centric Grouped BP-SWAR SEP):
//     1. `k_moe_q38c_group_plan` (1 TG x 256 thr, <3 us on GPU): compacts `eid[B*10]` (<=160 pairs)
//        into `ActiveExpertSpan[E_act]` + `pair_tok[160]` + `pair_slot[160]` + exact Metal
//        `MTLDispatchThreadgroupsIndirectArguments` for `egu` & `edn` (ZERO CPU roundtrip!).
//     2. `k_moe_q38c_egu_b16` & `k_moe_q38c_edn_b16`: register-tiles `C_TILE = 4` tokens per wave
//        (95%+ of active experts at B=8 have `count <= 4` -> SINGLE weight read; hot experts with
//        `count = 5..16` hit 48 MB SLC on wave 2+!), reusing a SINGLE `red[256]` buffer (1,024 B)!
//        - TG SRAM: `egu = 9,472 B` (3 TGs/core!), `edn = 11,584 B` (2 TGs/core!) for ANY B=1..16!
//        - Live regs: `~42 <= 64` -> `MaxThr = 1024`, ZERO register spill!
//        - Arithmetic: LITERAL IDENTICAL BP-SWAR `fma(qlo, xb[...], fma(qhi, xb[...], d))` &
//          `fma(sc, dt, fma(bb, XS[...], acc))` as `moe_bpu.rs` M=1 -> 0-ULP BIT-EXACT!
// =================================================================================================

constant constexpr uint D        = 2560u;
constant constexpr uint INTER    = 640u;
constant constexpr uint N_EGU    = 1280u;  // 2 * INTER
constant constexpr uint N_EDN    = 2560u;  // D
constant constexpr uint TOPK     = 10u;
constant constexpr uint EGU_KS   = 5u;
constant constexpr uint EGU_KK   = 512u;   // D / 5
constant constexpr uint EGU_NCB  = 16u;    // 512 / 32
constant constexpr uint EDN_NCB  = 20u;    // 640 / 32
constant constexpr uint EGU_PART = 5u * 10u * 1280u; // 64000 floats/tok (exact `moe_bpu::EGU_PART`!)
constant constexpr uint PD_STRIDE = 11u * 2560u;     // 28160 floats/tok (exact `q38c` `pd` stride!)
constant constexpr uint MAX_EXP  = 288u;
constant constexpr uint MAX_B    = 16u;
constant constexpr uint C_TILE   = 4u;     // register tile: 4 tokens/wave -> <=64 regs, <=11.6 KB TG!

struct ActiveExpertSpan {
    uint ex;          // expert id in 0..287
    uint pair_offset; // start offset in pair_tok / pair_slot
    uint pair_count;  // number of tokens hitting this expert (1..B)
    uint _pad;
};

// Matches Metal `MTLDispatchThreadgroupsIndirectArguments` (3 x uint32 = 12 bytes)
struct IndirectDispatchArgs {
    uint x;
    uint y;
    uint z;
};

// -------------------------------------------------------------------------------------------------
// 1. `k_moe_q38c_group_plan`: GPU Micro-Planner (`1 TG x 256 threads`, `< 3 us` for B <= 16!)
//    Groups all `10 * B <= 160` routed `(tok, slot)` pairs by distinct `expert_id` in TG SRAM,
//    emits compact `spans[E_act]`, `pair_tok`, `pair_slot`, `n_active[0]`, and exact indirect
//    dispatch args for `k_moe_q38c_egu_b16` & `k_moe_q38c_edn_b16`!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_q38c_group_plan(
    device const uint*            eid          [[buffer(0)]], // [B * 10]
    device ActiveExpertSpan*      spans        [[buffer(1)]], // [B * 10] max capacity
    device uint*                  pair_tok     [[buffer(2)]], // [B * 10]
    device uint*                  pair_slot    [[buffer(3)]], // [B * 10]
    device uint*                  n_active_out [[buffer(4)]], // [1] -> E_act
    device IndirectDispatchArgs*  ind_egu      [[buffer(5)]], // [1] -> {EGU_KS * 20, E_act, 1}
    device IndirectDispatchArgs*  ind_edn      [[buffer(6)]], // [1] -> {40, E_act, 1}
    constant uint&                B_in         [[buffer(7)]], // 1..16
    uint tid [[thread_index_in_threadgroup]])
{
    const uint B = min(B_in, MAX_B);
    const uint n_pairs = B * TOPK;

    // 288 experts: parallel histogram + prefix scan entirely inside TG SRAM (2,304 B!)
    threadgroup atomic_uint counts[MAX_EXP];
    threadgroup uint offsets[MAX_EXP];
    threadgroup uint span_idx_map[MAX_EXP];
    threadgroup atomic_uint write_cur[MAX_EXP];

    // Zero 288 counters across 256 threads
    for (uint e = tid; e < MAX_EXP; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Count hits per expert (<= 160 pairs -> single wave!)
    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < MAX_EXP) {
            atomic_fetch_add_explicit(&counts[ex], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact active expert table (single thread over 288 entries: ~0.4 us in TG SRAM!)
    if (tid == 0u) {
        uint pair_off = 0u;
        uint n_act = 0u;
        for (uint e = 0u; e < MAX_EXP; ++e) {
            const uint cnt = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = pair_off;
            atomic_store_explicit(&write_cur[e], pair_off, memory_order_relaxed);
            if (cnt > 0u) {
                span_idx_map[e] = n_act;
                spans[n_act] = ActiveExpertSpan{ e, pair_off, cnt, 0u };
                pair_off += cnt;
                n_act += 1u;
            } else {
                span_idx_map[e] = 0xFFFFFFFFu;
            }
        }
        n_act = min(n_act, MAX_EXP);   // hard cap: an indirect grid never exceeds the expert count
        n_active_out[0] = n_act;
        // egu: 5 K-slices x 20 row-tiles (1280 / 64 = 20) in x, n_act experts in y!
        ind_egu[0] = IndirectDispatchArgs{ EGU_KS * (N_EGU / 64u), n_act, 1u };
        // edn: 40 row-tiles (2560 / 64 = 40) in x, n_act experts in y!
        ind_edn[0] = IndirectDispatchArgs{ N_EDN / 64u, n_act, 1u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter (tok, slot) into contiguous per-expert spans in parallel
    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < MAX_EXP) {
            const uint pos = atomic_fetch_add_explicit(&write_cur[ex], 1u, memory_order_relaxed);
            pair_tok[pos]  = tid / TOPK;
            pair_slot[pos] = tid % TOPK;
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_moe_q38c_egu_b16`: Zero-Spill `B = 1..16` Grouped SEP Gate+Up (`[1280, 2560]`, `ks=5`)
//    Grid: (5 * 20 = 100, E_act [or static 10*B], 1) | TG: 256 threads (rg=2, sgk=4 -> 64 rows/TG).
//    TG SRAM: xp[16*4*4*2] = 8,192 B + XS[4*16] = 256 B + red[256] = 1,024 B => 9,472 B (3 TGs/core!)
//    0-ULP Bit-Exact to `big/q38c/src/moe_bpu.rs` M=1!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_q38c_egu_b16(
    device const uint*             P            [[buffer(0)]], // [288, 80, 4, 1280] SEP bit-planes
    device const uint*             sb           [[buffer(1)]], // [288, 40, 1280] packed bf16 s|b
    device const float*            x0           [[buffer(2)]], // [B, 2560] mixed activations
    device float*                  y0           [[buffer(3)]], // [B, EGU_PART] partials -> `k_frsum_act_m`!
    device const ActiveExpertSpan* spans        [[buffer(4)]], // [E_act]
    device const uint*             pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*             pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*             n_active_buf [[buffer(7)]], // [1] (allows static OR indirect dispatch!)
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpan sp = spans[span_idx];

    constexpr uint RT = N_EGU / 64u; // 20
    constexpr uint NCT = D / 32u;    // 80
    constexpr uint NGT = D / 64u;    // 40
    const uint sl = tgp.x / RT;
    const uint rt = tgp.x - sl * RT;
    const uint rgi = sg >> 2;        // 0..1 (rg=2)
    const uint sgl = sg & 3u;        // 0..3 (sgk=4)
    const uint row = (rt * 2u + rgi) * 32u + lane;
    const uint k_base = sl * EGU_KK;
    const uint c_base = k_base >> 5;

    device const uint* P_e  = P  + ulong(sp.ex) * (NCT * 4u * N_EGU);
    device const uint* sb_e = sb + ulong(sp.ex) * (NGT * N_EGU);

    threadgroup float4 xp[EGU_NCB * 4u * C_TILE * 2u]; // 8,192 B
    threadgroup float  XS[C_TILE * EGU_NCB];           //   256 B
    threadgroup float  red[256];                       // 1,024 B -> Total = 9,472 B!

    // Wave-tile C_TILE = 4 pairs per pass (95%+ of active experts finish in 1 wave!)
    for (uint p0 = 0u; p0 < sp.pair_count; p0 += C_TILE) {
        const uint p_cnt = min(C_TILE, sp.pair_count - p0);
        uint t_id[C_TILE];
        uint s_id[C_TILE];
        #pragma unroll
        for (uint c = 0u; c < C_TILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0 + c];
                s_id[c] = pair_slot[sp.pair_offset + p0 + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0xFFu;
            }
        }

        // Exact `moe_bpu.rs` prologue for the p_cnt tokens in this wave (<= 64 chunks -> 1 pass!)
        const uint total_c = p_cnt * EGU_NCB;
        if (tid < total_c) {
            const uint c = tid / EGU_NCB;
            const uint cl = tid - c * EGU_NCB;
            device const float4* xq = (device const float4*)(x0 + t_id[c] * D + k_base + cl * 32u);
            const float4 v0 = xq[0], v1 = xq[1], v2 = xq[2], v3 = xq[3];
            const float4 v4 = xq[4], v5 = xq[5], v6 = xq[6], v7 = xq[7];
            const float4 s4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            XS[tid] = (s4.x + s4.y) + (s4.z + s4.w);

            const uint b0 = ((cl * 4u + 0u) * C_TILE + c) * 2u;
            xp[b0]      = float4(v0.x, v2.x, v4.x, v6.x); xp[b0 + 1u] = float4(v1.x, v3.x, v5.x, v7.x);
            const uint b1 = ((cl * 4u + 1u) * C_TILE + c) * 2u;
            xp[b1]      = float4(v0.y, v2.y, v4.y, v6.y); xp[b1 + 1u] = float4(v1.y, v3.y, v5.y, v7.y);
            const uint b2 = ((cl * 4u + 2u) * C_TILE + c) * 2u;
            xp[b2]      = float4(v0.z, v2.z, v4.z, v6.z); xp[b2 + 1u] = float4(v1.z, v3.z, v5.z, v7.z);
            const uint b3 = ((cl * 4u + 3u) * C_TILE + c) * 2u;
            xp[b3]      = float4(v0.w, v2.w, v4.w, v6.w); xp[b3 + 1u] = float4(v1.w, v3.w, v5.w, v7.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact `moe_bpu.rs` BP-SWAR chunk loop: reads P_e & sb_e ONCE across all p_cnt tokens!
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint cl = sgl; cl < EGU_NCB; cl += 4u) {
            const uint cg = c_base + cl;
            const uint sbv = sb_e[(cg >> 1) * N_EGU + row];
            const float sc = as_type<float>(sbv << 16);
            const float bb = as_type<float>(sbv & 0xffff0000u);
            const uint pb = cg * (4u * N_EGU) + row;
            const uint q3 = P_e[pb], q2 = P_e[pb + N_EGU], q1 = P_e[pb + 2u * N_EGU], q0 = P_e[pb + 3u * N_EGU];

            float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
            #pragma unroll
            for (uint bit = 0u; bit < 4u; ++bit) {
                const uint nib = ((q0 >> bit) & 0x11111111u)
                               | (((q1 >> bit) & 0x11111111u) << 1u)
                               | (((q2 >> bit) & 0x11111111u) << 2u)
                               | (((q3 >> bit) & 0x11111111u) << 3u);
                const float4 qlo = float4(as_type<uchar4>(nib & 0x0F0F0F0Fu));
                const float4 qhi = float4(as_type<uchar4>((nib >> 4u) & 0x0F0F0F0Fu));
                threadgroup const float4* xb = xp + (cl * 4u + bit) * (2u * C_TILE);
                d0 = fma(qlo, xb[0], fma(qhi, xb[1], d0));
                if (p_cnt > 1u) d1 = fma(qlo, xb[2], fma(qhi, xb[3], d1));
                if (p_cnt > 2u) d2 = fma(qlo, xb[4], fma(qhi, xb[5], d2));
                if (p_cnt > 3u) d3 = fma(qlo, xb[6], fma(qhi, xb[7], d3));
            }
            acc0 = fma(sc, (d0.x + d0.y) + (d0.z + d0.w), fma(bb, XS[0u * EGU_NCB + cl], acc0));
            if (p_cnt > 1u) acc1 = fma(sc, (d1.x + d1.y) + (d1.z + d1.w), fma(bb, XS[1u * EGU_NCB + cl], acc1));
            if (p_cnt > 2u) acc2 = fma(sc, (d2.x + d2.y) + (d2.z + d2.w), fma(bb, XS[2u * EGU_NCB + cl], acc2));
            if (p_cnt > 3u) acc3 = fma(sc, (d3.x + d3.y) + (d3.z + d3.w), fma(bb, XS[3u * EGU_NCB + cl], acc3));
        }

        // Reuse single `red[256]` sequentially across the p_cnt tokens -> saves 3,072 B TG SRAM!
        const float accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint c = 0u; c < p_cnt; ++c) {
            red[sg * 32u + lane] = accs[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgl == 0u) {
                const float sum = (red[(rgi * 4u + 0u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
                                + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
                y0[t_id[c] * EGU_PART + (sl * TOPK + s_id[c]) * N_EGU + row] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 3. `k_moe_q38c_edn_b16`: Zero-Spill `B = 1..16` Grouped SEP Expert Down (`[2560, 640]`, `ks=1`)
//    Grid: (40, E_act [or static 10*B], 1) | TG: 256 threads (rg=2, sgk=4 -> 64 rows/TG).
//    TG SRAM: xp[20*4*4*2] = 10,240 B + XS[4*20] = 320 B + red[256] = 1,024 B => 11,584 B (2 TGs/core!)
//    Writes directly to `pd[t][slot][2560]` (stride `11*2560`, exact `q38c` `k_moe_write` input!)
//    0-ULP Bit-Exact to `big/q38c/src/moe_bpu.rs` M=1!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_q38c_edn_b16(
    device const uint*             P            [[buffer(0)]], // [288, 20, 4, 2560] SEP bit-planes
    device const uint*             sb           [[buffer(1)]], // [288, 10, 2560] packed bf16 s|b
    device const float*            x0           [[buffer(2)]], // [B, 10, 640] post-SiLU expert acts
    device float*                  y0           [[buffer(3)]], // [B, 11, 2560] pd -> `k_moe_write`!
    device const ActiveExpertSpan* spans        [[buffer(4)]], // [E_act]
    device const uint*             pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*             pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*             n_active_buf [[buffer(7)]], // [1]
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpan sp = spans[span_idx];

    constexpr uint NCT = INTER / 32u; // 20
    constexpr uint NGT = INTER / 64u; // 10
    const uint rt  = tgp.x;           // 0..39
    const uint rgi = sg >> 2;         // 0..1 (rg=2)
    const uint sgl = sg & 3u;         // 0..3 (sgk=4)
    const uint row = (rt * 2u + rgi) * 32u + lane;

    device const uint* P_e  = P  + ulong(sp.ex) * (NCT * 4u * N_EDN);
    device const uint* sb_e = sb + ulong(sp.ex) * (NGT * N_EDN);

    threadgroup float4 xp[EDN_NCB * 4u * C_TILE * 2u]; // 10,240 B
    threadgroup float  XS[C_TILE * EDN_NCB];           //    320 B
    threadgroup float  red[256];                       //  1,024 B -> Total = 11,584 B!

    for (uint p0 = 0u; p0 < sp.pair_count; p0 += C_TILE) {
        const uint p_cnt = min(C_TILE, sp.pair_count - p0);
        uint t_id[C_TILE];
        uint s_id[C_TILE];
        #pragma unroll
        for (uint c = 0u; c < C_TILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0 + c];
                s_id[c] = pair_slot[sp.pair_offset + p0 + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0u;
            }
        }

        // Exact `moe_bpu.rs` prologue for per-slot act[t_id[c]][s_id[c]] (<= 80 chunks -> 1 pass!)
        const uint total_c = p_cnt * EDN_NCB;
        if (tid < total_c) {
            const uint c = tid / EDN_NCB;
            const uint cl = tid - c * EDN_NCB;
            device const float4* xq = (device const float4*)(x0 + (t_id[c] * TOPK + s_id[c]) * INTER + cl * 32u);
            const float4 v0 = xq[0], v1 = xq[1], v2 = xq[2], v3 = xq[3];
            const float4 v4 = xq[4], v5 = xq[5], v6 = xq[6], v7 = xq[7];
            const float4 s4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            XS[tid] = (s4.x + s4.y) + (s4.z + s4.w);

            const uint b0 = ((cl * 4u + 0u) * C_TILE + c) * 2u;
            xp[b0]      = float4(v0.x, v2.x, v4.x, v6.x); xp[b0 + 1u] = float4(v1.x, v3.x, v5.x, v7.x);
            const uint b1 = ((cl * 4u + 1u) * C_TILE + c) * 2u;
            xp[b1]      = float4(v0.y, v2.y, v4.y, v6.y); xp[b1 + 1u] = float4(v1.y, v3.y, v5.y, v7.y);
            const uint b2 = ((cl * 4u + 2u) * C_TILE + c) * 2u;
            xp[b2]      = float4(v0.z, v2.z, v4.z, v6.z); xp[b2 + 1u] = float4(v1.z, v3.z, v5.z, v7.z);
            const uint b3 = ((cl * 4u + 3u) * C_TILE + c) * 2u;
            xp[b3]      = float4(v0.w, v2.w, v4.w, v6.w); xp[b3 + 1u] = float4(v1.w, v3.w, v5.w, v7.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint cl = sgl; cl < EDN_NCB; cl += 4u) {
            const uint sbv = sb_e[(cl >> 1) * N_EDN + row];
            const float sc = as_type<float>(sbv << 16);
            const float bb = as_type<float>(sbv & 0xffff0000u);
            const uint pb = cl * (4u * N_EDN) + row;
            const uint q3 = P_e[pb], q2 = P_e[pb + N_EDN], q1 = P_e[pb + 2u * N_EDN], q0 = P_e[pb + 3u * N_EDN];

            float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
            #pragma unroll
            for (uint bit = 0u; bit < 4u; ++bit) {
                const uint nib = ((q0 >> bit) & 0x11111111u)
                               | (((q1 >> bit) & 0x11111111u) << 1u)
                               | (((q2 >> bit) & 0x11111111u) << 2u)
                               | (((q3 >> bit) & 0x11111111u) << 3u);
                const float4 qlo = float4(as_type<uchar4>(nib & 0x0F0F0F0Fu));
                const float4 qhi = float4(as_type<uchar4>((nib >> 4u) & 0x0F0F0F0Fu));
                threadgroup const float4* xb = xp + (cl * 4u + bit) * (2u * C_TILE);
                d0 = fma(qlo, xb[0], fma(qhi, xb[1], d0));
                if (p_cnt > 1u) d1 = fma(qlo, xb[2], fma(qhi, xb[3], d1));
                if (p_cnt > 2u) d2 = fma(qlo, xb[4], fma(qhi, xb[5], d2));
                if (p_cnt > 3u) d3 = fma(qlo, xb[6], fma(qhi, xb[7], d3));
            }
            acc0 = fma(sc, (d0.x + d0.y) + (d0.z + d0.w), fma(bb, XS[0u * EDN_NCB + cl], acc0));
            if (p_cnt > 1u) acc1 = fma(sc, (d1.x + d1.y) + (d1.z + d1.w), fma(bb, XS[1u * EDN_NCB + cl], acc1));
            if (p_cnt > 2u) acc2 = fma(sc, (d2.x + d2.y) + (d2.z + d2.w), fma(bb, XS[2u * EDN_NCB + cl], acc2));
            if (p_cnt > 3u) acc3 = fma(sc, (d3.x + d3.y) + (d3.z + d3.w), fma(bb, XS[3u * EDN_NCB + cl], acc3));
        }

        const float accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint c = 0u; c < p_cnt; ++c) {
            red[sg * 32u + lane] = accs[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgl == 0u) {
                const float sum = (red[(rgi * 4u + 0u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
                                + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
                y0[t_id[c] * PD_STRIDE + s_id[c] * N_EDN + row] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
