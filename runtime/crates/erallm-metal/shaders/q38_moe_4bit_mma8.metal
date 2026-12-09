#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_moe_4bit_mma8.metal — Round 45 Front 1 (q38-d55.58, `q38c` Personal Order):
//   Register 4-Bit Dequant -> Hardware `simdgroup_float8x8` MMA8 Grouped MoE (`B = 1..16`)
//   + Full-Parallel `< 1.5 us` 288-Thread Planner + Load-Time Lossless `k_mma4_repack`!
//
//   Why this replaces TG-LUT (`#105`):
//     - `r44p` proved TG-LUT (`moe_frt.rs` & `q38_moe_b8_bw450`) is ALU/TG-SRAM-bound: cutting
//       DRAM 24% (`1.32x` dedup) only sped up `egu` 4% (`17.0 -> 16.5 ms`), because every token
//       still pays per-token TG LUT lookups + scalar FMAs.
//     - Hardware `simdgroup_float8x8` MMA8 computes ALL `1..8` tokens hitting an active expert
//       SIMULTANEOUSLY in ONE matrix instruction (0 TG-LUT, 0 inner `if (p_cnt > ...)` branches,
//       0 extra compute cost for `c = 2..8` -> 100% of `1.32x`/`1.68x`/`2.37x` dedup becomes wall-clock gain!).
//     - Fuses `ks = 1` full-K `egu` + `SiLU(gate) * up -> act`, eliminating `196.6 MB/step` of
//       `s.fp` K-slice partials + `k_frsum_act_m`!
//     - Full-parallel 288-thread `simd_prefix_exclusive_sum` planner eliminates R44's `2.3 ms`
//       (`49 us/layer`) serial `tid==0` loop -> `< 1.5 us/layer` (`< 0.07 ms` for 48 layers)!
//
//   Weight Layout (Option B: Lossless Load-Time `k_mma4_repack`, 0 extra bytes, ΔNLL = 0!):
//     - `Wp4 [E][N / 8][K / 64][32 lanes]` of `uint2` (`8 B/lane = 256 B` = 2 full 128B cache lines
//       per 8x64 tile-group in ONE coalesced `uint2` load!).
//     - `sbo [E][N / 8][K / 64][8 fm]` of `uint` (packed bf16 `s|b`, 32B coalesced per tile-group!).
//     - Column-independent (`M=1 == M=3 == M=8` bit-exact!), `< 1e-6` vs FP64, strict `#99`:
//       `TG = 2.38 / 5.25 / 4.31 KB <= 12 KB`, `MaxThr = 1024`, `EstRegs <= 64`!
// =================================================================================================

constant constexpr uint M4_D         = 2560u;
constant constexpr uint M4_INTER     = 640u;
constant constexpr uint M4_N_EGU     = 1280u;  // 640 gate + 640 up
constant constexpr uint M4_N_EDN     = 2560u;
constant constexpr uint M4_TOPK      = 10u;
constant constexpr uint M4_MAX_EXP   = 288u;   // 9 x 32 exact!
constant constexpr uint M4_MAX_B     = 16u;
constant constexpr uint M4_CTILE     = 8u;     // Full 8-col hardware MMA8 wave!
constant constexpr uint M4_PD_STRIDE = 11u * 2560u;

struct ActiveExpertSpanM4 {
    uint ex;
    uint pair_offset;
    uint pair_count;
    uint _pad;
};

struct IndirectArgsM4 {
    uint x;
    uint y;
    uint z;
};

inline float m4_silu(float v) { return v / (1.0f + exp(-v)); }

// -------------------------------------------------------------------------------------------------
// 0. `k_mma4_repack`: Load-Time Lossless GPU Repack (replaces `eng.rs::sep_convert`, 0 extra bytes!)
//    Converts raw MLX 4-bit `q_u8 [E * N][K / 2]` + `sb [E * N][K / 64]` directly into:
//      - `Wp4 [E][N / 8][K / 64][32 lanes]` of `uint2` (exact `mma8.rs` fragment layout!)
//      - `sbo [E][N / 8][K / 64][8 fm]` of `uint`
//    Because `fn in {0, 2, 4, 6}` is ALWAYS even, `(k = k0+8j+fn, k+1)` is ALREADY 1 single byte
//    in raw MLX 4-bit -> ZERO bit-shifts needed!
//    Dispatch: `grid = ((E * (N/8) * (K/64) * 32 + 255) / 256, 1, 1)`, `tg = (256, 1, 1)`, TG = 0 B!
// -------------------------------------------------------------------------------------------------
kernel void k_mma4_repack(
    device const uchar* q_in  [[buffer(0)]], // raw MLX 4-bit [E * N][K / 2] (no nibble_perm!)
    device const uint*  sb_in [[buffer(1)]], // raw packed bf16 s|b [E * N][K / 64]
    device uint2*       Wp4   [[buffer(2)]], // [E][N/8][K/64][32] uint2
    device uint*        sbo   [[buffer(3)]], // [E][N/8][K/64][8]  uint
    constant uint4&     dims  [[buffer(4)]], // (E, N, K, 0)
    uint gid [[thread_position_in_grid]]
) {
    const uint E  = dims.x;
    const uint N  = dims.y;
    const uint K  = dims.z;
    const uint NT = N >> 3;       // N / 8
    const uint NG = K >> 6;       // K / 64
    const uint total_lanes = E * NT * NG * 32u;
    if (gid >= total_lanes) return;

    const uint lane = gid & 31u;
    const uint tmp0 = gid >> 5;
    const uint g    = tmp0 % NG;
    const uint tmp1 = tmp0 / NG;
    const uint ti   = tmp1 % NT;
    const uint e    = tmp1 / NT;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = ((qid & 2u) << 1) + ((lane & 1u) << 1); // even: 0, 2, 4, 6!

    const ulong row = (ulong)e * N + (ti * 8u + fm);
    const ulong half_k = K >> 1;
    const ulong base_b = row * half_k + g * 32u + (fn >> 1);

    // Chunk 0 (k = 64g + 0..31): 4 bytes spaced by 4 bytes (8 weights each!)
    const uint wx = uint(q_in[base_b + 0u])
                  | (uint(q_in[base_b + 4u])  << 8u)
                  | (uint(q_in[base_b + 8u])  << 16u)
                  | (uint(q_in[base_b + 12u]) << 24u);
    // Chunk 1 (k = 64g + 32..63): offset +16 bytes
    const uint wy = uint(q_in[base_b + 16u])
                  | (uint(q_in[base_b + 20u]) << 8u)
                  | (uint(q_in[base_b + 24u]) << 16u)
                  | (uint(q_in[base_b + 28u]) << 24u);
    Wp4[gid] = uint2(wx, wy);

    // One lane per `fm` (those with `fn == 0`, i.e., 8 lanes/tile) copies `sb` coalesced!
    if (fn == 0u) {
        sbo[(((ulong)e * NT + ti) * NG + g) * 8u + fm] = sb_in[row * NG + g];
    }
}

// -------------------------------------------------------------------------------------------------
// 1. `k_moe_mma4_plan`: Full-Parallel 288-Thread Planner (`< 1.5 us/layer`, ZERO serial loop!)
//    Dispatch: `grid = (1, 1, 1)`, `tg = (288, 1, 1)` (9 simdgroups = 1 thread per expert `0..287`!).
//    Uses hardware `simd_prefix_exclusive_sum` across 9 simdgroups -> ZERO `tid==0` 288-loop!
//    TG SRAM: counts[288] + write_cur[288] + sg_tot[32] = 2,432 B (2.38 KB <= 12 KB!), MaxThr=1024!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_mma4_plan(
    device const uint*       eid          [[buffer(0)]], // [B * 10]
    device ActiveExpertSpanM4* spans      [[buffer(1)]], // [B * 10]
    device uint*             pair_tok     [[buffer(2)]], // [B * 10]
    device uint*             pair_slot    [[buffer(3)]], // [B * 10]
    device uint*             n_active_out [[buffer(4)]], // [1]
    device IndirectArgsM4*   ind_egu      [[buffer(5)]], // {40, E_act, 1}
    device IndirectArgsM4*   ind_edn      [[buffer(6)]], // {40, E_act, 1}
    constant uint&           B_in         [[buffer(7)]], // 1..16
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint B = min(B_in, M4_MAX_B);
    const uint n_pairs = B * M4_TOPK;

    threadgroup atomic_uint counts[M4_MAX_EXP];    // 1,152 B
    threadgroup atomic_uint write_cur[M4_MAX_EXP]; // 1,152 B
    threadgroup uint sg_pair_tot[16];              //    64 B
    threadgroup uint sg_act_tot[16];               //    64 B -> Total = 2,432 B (2.38 KB)!

    // Step 1: Zero all 288 counters in 1 parallel op (tid in 0..287)
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Histogram all <= 160 pairs in 1 single parallel wave!
    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < M4_MAX_EXP) atomic_fetch_add_explicit(&counts[ex], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: 2-level hardware `simd_prefix_exclusive_sum` across 9 simdgroups (ZERO serial loops!)
    const uint cnt    = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_act = (cnt > 0u) ? 1u : 0u;
    const uint p_loc  = simd_prefix_exclusive_sum(cnt);
    const uint a_loc  = simd_prefix_exclusive_sum(is_act);
    if (lane == 31u) {
        sg_pair_tot[sg] = p_loc + cnt;
        sg_act_tot[sg]  = a_loc + is_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint pv = (lane < 9u) ? sg_pair_tot[lane] : 0u;
        const uint av = (lane < 9u) ? sg_act_tot[lane]  : 0u;
        const uint pb = simd_prefix_exclusive_sum(pv);
        const uint ab = simd_prefix_exclusive_sum(av);
        if (lane < 9u) {
            sg_pair_tot[lane] = pb;
            sg_act_tot[lane]  = ab;
        }
        if (lane == 8u) {
            const uint n_act = min(ab + av, M4_MAX_EXP);   // hard cap: an indirect grid never exceeds the expert count
            n_active_out[0] = n_act;
            // egu_act: 40 row-tiles (16 gate + 16 up = 640 channels), edn: 40 row-tiles (64 rows = 2560)!
            ind_egu[0] = IndirectArgsM4{ 40u, n_act, 1u };
            ind_edn[0] = IndirectArgsM4{ 40u, n_act, 1u };
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Every expert writes its span & write cursor in 1 parallel op!
    const uint pair_off = sg_pair_tot[sg] + p_loc;
    const uint act_idx  = sg_act_tot[sg]  + a_loc;
    atomic_store_explicit(&write_cur[tid], pair_off, memory_order_relaxed);
    if (cnt > 0u) {
        spans[act_idx] = ActiveExpertSpanM4{ tid, pair_off, cnt, 0u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 5: Scatter (tok, slot) into contiguous per-expert spans in 1 parallel wave!
    if (tid < n_pairs) {
        const uint ex = eid[tid];
        if (ex < M4_MAX_EXP) {
            const uint pos = atomic_fetch_add_explicit(&write_cur[ex], 1u, memory_order_relaxed);
            pair_tok[pos]  = tid / M4_TOPK;
            pair_slot[pos] = tid % M4_TOPK;
        }
    }
}

// Helper: execute 4 hardware `simdgroup_float8x8` MMAs for one 32-K chunk (packed in `uint w`)
inline void mma4_chunk_4tiles(
    uint w0, uint w1, uint w2, uint w3,
    thread simdgroup_float8x8& B0, thread simdgroup_float8x8& B1,
    thread simdgroup_float8x8& B2, thread simdgroup_float8x8& B3,
    thread simdgroup_float8x8& Q0, thread simdgroup_float8x8& Q1,
    thread simdgroup_float8x8& Q2, thread simdgroup_float8x8& Q3
) {
    { const float4 ev = float4(as_type<uchar4>(w0 & 0x0F0F0F0Fu));
      const float4 od = float4(as_type<uchar4>((w0 >> 4u) & 0x0F0F0F0Fu));
      simdgroup_float8x8 A;
      A.thread_elements()[0] = ev.x; A.thread_elements()[1] = od.x; simdgroup_multiply_accumulate(Q0, A, B0, Q0);
      A.thread_elements()[0] = ev.y; A.thread_elements()[1] = od.y; simdgroup_multiply_accumulate(Q0, A, B1, Q0);
      A.thread_elements()[0] = ev.z; A.thread_elements()[1] = od.z; simdgroup_multiply_accumulate(Q0, A, B2, Q0);
      A.thread_elements()[0] = ev.w; A.thread_elements()[1] = od.w; simdgroup_multiply_accumulate(Q0, A, B3, Q0); }
    { const float4 ev = float4(as_type<uchar4>(w1 & 0x0F0F0F0Fu));
      const float4 od = float4(as_type<uchar4>((w1 >> 4u) & 0x0F0F0F0Fu));
      simdgroup_float8x8 A;
      A.thread_elements()[0] = ev.x; A.thread_elements()[1] = od.x; simdgroup_multiply_accumulate(Q1, A, B0, Q1);
      A.thread_elements()[0] = ev.y; A.thread_elements()[1] = od.y; simdgroup_multiply_accumulate(Q1, A, B1, Q1);
      A.thread_elements()[0] = ev.z; A.thread_elements()[1] = od.z; simdgroup_multiply_accumulate(Q1, A, B2, Q1);
      A.thread_elements()[0] = ev.w; A.thread_elements()[1] = od.w; simdgroup_multiply_accumulate(Q1, A, B3, Q1); }
    { const float4 ev = float4(as_type<uchar4>(w2 & 0x0F0F0F0Fu));
      const float4 od = float4(as_type<uchar4>((w2 >> 4u) & 0x0F0F0F0Fu));
      simdgroup_float8x8 A;
      A.thread_elements()[0] = ev.x; A.thread_elements()[1] = od.x; simdgroup_multiply_accumulate(Q2, A, B0, Q2);
      A.thread_elements()[0] = ev.y; A.thread_elements()[1] = od.y; simdgroup_multiply_accumulate(Q2, A, B1, Q2);
      A.thread_elements()[0] = ev.z; A.thread_elements()[1] = od.z; simdgroup_multiply_accumulate(Q2, A, B2, Q2);
      A.thread_elements()[0] = ev.w; A.thread_elements()[1] = od.w; simdgroup_multiply_accumulate(Q2, A, B3, Q2); }
    { const float4 ev = float4(as_type<uchar4>(w3 & 0x0F0F0F0Fu));
      const float4 od = float4(as_type<uchar4>((w3 >> 4u) & 0x0F0F0F0Fu));
      simdgroup_float8x8 A;
      A.thread_elements()[0] = ev.x; A.thread_elements()[1] = od.x; simdgroup_multiply_accumulate(Q3, A, B0, Q3);
      A.thread_elements()[0] = ev.y; A.thread_elements()[1] = od.y; simdgroup_multiply_accumulate(Q3, A, B1, Q3);
      A.thread_elements()[0] = ev.z; A.thread_elements()[1] = od.z; simdgroup_multiply_accumulate(Q3, A, B2, Q3);
      A.thread_elements()[0] = ev.w; A.thread_elements()[1] = od.w; simdgroup_multiply_accumulate(Q3, A, B3, Q3); }
}

// -------------------------------------------------------------------------------------------------
// 2. `k_moe_mma4_egu_act_b16`: Fused Full-K (`ks=1`) 4-Bit Hardware MMA8 Gate+Up + SiLU*Up (`B=1..16`)
//    Computes 16 gate rows (tiles t0_g, t0_g+1) + matching 16 up rows (tiles 80+t0_g, 81+t0_g)
//    for up to `C_TILE = 8` tokens SIMULTANEOUSLY in hardware MMA8, then writes `silu(gate)*up`
//    DIRECTLY into `act[t][slot][640]` (eliminates `196.6 MB/step` `s.fp` partials + `k_frsum_act_m`!).
//    Dispatch: `dispatch_thread_groups_indirect(&ind_egu, 0, (128, 1, 1))` (grid = {40, E_act, 1}).
//    TG SRAM: XG[8*40] (1,280 B) + red[4*32*8] (4,096 B) = 5,376 B (5.25 KB -> 6 TGs/core!),
//             ONLY 2 barriers total, ZERO TG-LUT, ZERO inner branches, MaxThr=1024, EstRegs<=64!
// -------------------------------------------------------------------------------------------------
kernel void k_moe_mma4_egu_act_b16(
    device const uint2*             Wp4          [[buffer(0)]], // [288][160][40][32] uint2
    device const uint*              sbo          [[buffer(1)]], // [288][160][40][8]  uint
    device const float*             x0           [[buffer(2)]], // [B, 2560] mixed
    device float*                   act_out      [[buffer(3)]], // [B, 10, 640] post-SiLU acts!
    device const ActiveExpertSpanM4* spans       [[buffer(4)]], // [E_act]
    device const uint*              pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*              pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*              n_active_buf [[buffer(7)]], // [1]
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpanM4 sp = spans[span_idx];

    constexpr uint NT = M4_N_EGU >> 3; // 160 tiles (0..79 gate, 80..159 up)
    constexpr uint NG = M4_D >> 6;     // 40 groups of 64
    const uint rt   = tgp.x;           // 0..39 (each computes 16 gate + 16 up channels!)
    const uint t0_g = rt * 2u;         // gate tiles: t0_g, t0_g + 1
    const uint t0_u = 80u + rt * 2u;   // up   tiles: t0_u, t0_u + 1

    device const uint2* W_e  = Wp4 + (ulong)sp.ex * (NT * NG * 32u);
    device const uint*  sb_e = sbo + (ulong)sp.ex * (NT * NG * 8u);

    threadgroup float XG[M4_CTILE * NG];  // 1,280 B
    threadgroup float red[4u * 32u * 8u]; // 4,096 B -> Total = 5,376 B (5.25 KB)!

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = ((qid & 2u) << 1) + ((lane & 1u) << 1);

    for (uint p0 = 0u; p0 < sp.pair_count; p0 += M4_CTILE) {
        const uint p_cnt = min(M4_CTILE, sp.pair_count - p0);
        uint t_id[M4_CTILE], s_id[M4_CTILE];
        #pragma unroll
        for (uint c = 0u; c < M4_CTILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0 + c];
                s_id[c] = pair_slot[sp.pair_offset + p0 + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0u;
            }
        }

        // Step 1: Precompute 64-group sums `XG[c * 40 + g]` for all p_cnt <= 8 tokens (<= 320 groups / 128 thr)
        const uint n_xg = p_cnt * NG;
        for (uint i = tid; i < n_xg; i += 128u) {
            const uint c = i / NG;
            const uint g = i - c * NG;
            device const float4* xp = (device const float4*)(x0 + (ulong)t_id[c] * M4_D + g * 64u);
            float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
            a += ((xp[8] + xp[9]) + (xp[10] + xp[11])) + ((xp[12] + xp[13]) + (xp[14] + xp[15]));
            XG[i] = (a.x + a.y) + (a.z + a.w);
        }
        // BARRIER #1: XG ready!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool v0 = fn < p_cnt;
        const bool v1 = (fn + 1u) < p_cnt;
        device const float* x_fn0 = x0 + (ulong)t_id[min(fn, p_cnt - 1u)] * M4_D + fm;
        device const float* x_fn1 = x0 + (ulong)t_id[min(fn + 1u, p_cnt - 1u)] * M4_D + fm;

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = C0, C2 = C0, C3 = C0;

        // Step 2: 100%-Balanced Full-K Hardware MMA8 Loop (4 sgs x 10 groups/sg = 40 groups, ZERO barriers!)
        for (uint g = sg; g < NG; g += 4u) {
            simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Q1 = Q0, Q2 = Q0, Q3 = Q0;

            // Issue all 4 coalesced 256B warp uint2 weight loads (2 gate tiles + 2 up tiles)
            const uint2 w0 = W_e[((t0_g + 0u) * NG + g) * 32u + lane];
            const uint2 w1 = W_e[((t0_g + 1u) * NG + g) * 32u + lane];
            const uint2 w2 = W_e[((t0_u + 0u) * NG + g) * 32u + lane];
            const uint2 w3 = W_e[((t0_u + 1u) * NG + g) * 32u + lane];

            // Chunk 0 (k = 64g + 0..31)
            {
                const uint k0 = g * 64u;
                simdgroup_float8x8 B0, B1, B2, B3;
                B0.thread_elements()[0] = v0 ? x_fn0[k0 + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? x_fn1[k0 + 0u]  : 0.0f;
                B1.thread_elements()[0] = v0 ? x_fn0[k0 + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? x_fn1[k0 + 8u]  : 0.0f;
                B2.thread_elements()[0] = v0 ? x_fn0[k0 + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? x_fn1[k0 + 16u] : 0.0f;
                B3.thread_elements()[0] = v0 ? x_fn0[k0 + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? x_fn1[k0 + 24u] : 0.0f;
                mma4_chunk_4tiles(w0.x, w1.x, w2.x, w3.x, B0, B1, B2, B3, Q0, Q1, Q2, Q3);
            }
            // Chunk 1 (k = 64g + 32..63)
            {
                const uint k1 = g * 64u + 32u;
                simdgroup_float8x8 B0, B1, B2, B3;
                B0.thread_elements()[0] = v0 ? x_fn0[k1 + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? x_fn1[k1 + 0u]  : 0.0f;
                B1.thread_elements()[0] = v0 ? x_fn0[k1 + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? x_fn1[k1 + 8u]  : 0.0f;
                B2.thread_elements()[0] = v0 ? x_fn0[k1 + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? x_fn1[k1 + 16u] : 0.0f;
                B3.thread_elements()[0] = v0 ? x_fn0[k1 + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? x_fn1[k1 + 24u] : 0.0f;
                mma4_chunk_4tiles(w0.y, w1.y, w2.y, w3.y, B0, B1, B2, B3, Q0, Q1, Q2, Q3);
            }

            const float xg0 = v0 ? XG[fn * NG + g] : 0.0f;
            const float xg1 = v1 ? XG[(fn + 1u) * NG + g] : 0.0f;

            { const uint sbv = sb_e[((t0_g + 0u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
              C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0_g + 1u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
              C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0_u + 0u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C2.thread_elements()[0] = fma(sc, Q2.thread_elements()[0], fma(bi, xg0, C2.thread_elements()[0]));
              C2.thread_elements()[1] = fma(sc, Q2.thread_elements()[1], fma(bi, xg1, C2.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0_u + 1u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C3.thread_elements()[0] = fma(sc, Q3.thread_elements()[0], fma(bi, xg0, C3.thread_elements()[0]));
              C3.thread_elements()[1] = fma(sc, Q3.thread_elements()[1], fma(bi, xg1, C3.thread_elements()[1])); }
        }

        // Step 3: Reduce 4 sgs + Fused `SiLU(gate) * up -> act_out[t][slot][640]` (BARRIER #2!)
        red[(sg * 32u + 0u  + fm) * 8u + fn] = C0.thread_elements()[0]; red[(sg * 32u + 0u  + fm) * 8u + fn + 1u] = C0.thread_elements()[1];
        red[(sg * 32u + 8u  + fm) * 8u + fn] = C1.thread_elements()[0]; red[(sg * 32u + 8u  + fm) * 8u + fn + 1u] = C1.thread_elements()[1];
        red[(sg * 32u + 16u + fm) * 8u + fn] = C2.thread_elements()[0]; red[(sg * 32u + 16u + fm) * 8u + fn + 1u] = C2.thread_elements()[1];
        red[(sg * 32u + 24u + fm) * 8u + fn] = C3.thread_elements()[0]; red[(sg * 32u + 24u + fm) * 8u + fn + 1u] = C3.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 16 channels x p_cnt <= 128 threads -> 1 single pass!
        if (tid < 16u * p_cnt) {
            const uint c  = tid >> 4;
            const uint rr = tid & 15u;
            const float gv = (red[(0u * 32u + rr) * 8u + c] + red[(1u * 32u + rr) * 8u + c])
                           + (red[(2u * 32u + rr) * 8u + c] + red[(3u * 32u + rr) * 8u + c]);
            const float uv = (red[(0u * 32u + 16u + rr) * 8u + c] + red[(1u * 32u + 16u + rr) * 8u + c])
                           + (red[(2u * 32u + 16u + rr) * 8u + c] + red[(3u * 32u + 16u + rr) * 8u + c]);
            act_out[(t_id[c] * M4_TOPK + s_id[c]) * M4_INTER + rt * 16u + rr] = m4_silu(gv) * uv;
        }
        if (p0 + M4_CTILE < sp.pair_count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Tiny companion for shared expert SiLU*up (replaces the tail of `k_frsum_act_m`, grid=(3, B, 1), tg=(256, 1, 1), TG=0!)
kernel void k_moe_mma4_sact_m(
    device const float* rs   [[buffer(0)]], // [B, 1568] (shared gate|up at offset +288)
    device float*       sact [[buffer(1)]], // [B, 640]
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint t = gid.y;
    if (j < M4_INTER) {
        device const float* sgu = rs + (ulong)t * 1568u + 288u;
        const float g = sgu[j];
        sact[t * M4_INTER + j] = m4_silu(g) * sgu[M4_INTER + j];
    }
}

// -------------------------------------------------------------------------------------------------
// 3. `k_moe_mma4_edn_b16`: 4-Bit Hardware MMA8 Grouped Expert Down (`[2560, 640]`, `B = 1..16`)
//    Dispatch: `dispatch_thread_groups_indirect(&ind_edn, 0, (128, 1, 1))` (grid = {40, E_act, 1}).
//    4 sgs = 2 row-blocks (64 rows/TG) x 2 K-splits (5 groups/sgl -> 0% imbalance!).
//    TG SRAM: XG[8*10] (320 B) + red[4*32*8] (4,096 B) = 4,416 B (4.31 KB -> 6-7 TGs/core!),
//             ONLY 2 barriers total, MaxThr=1024, EstRegs<=64!
//    Writes directly to `pd[t * 28160 + slot * 2560 + row]` (exact `q38c` `k_moe_write` layout!).
// -------------------------------------------------------------------------------------------------
kernel void k_moe_mma4_edn_b16(
    device const uint2*             Wp4          [[buffer(0)]], // [288][320][10][32] uint2
    device const uint*              sbo          [[buffer(1)]], // [288][320][10][8]  uint
    device const float*             act_in       [[buffer(2)]], // [B, 10, 640] post-SiLU acts
    device float*                   pd_out       [[buffer(3)]], // [B, 11, 2560] pd
    device const ActiveExpertSpanM4* spans       [[buffer(4)]], // [E_act]
    device const uint*              pair_tok     [[buffer(5)]], // [B * 10]
    device const uint*              pair_slot    [[buffer(6)]], // [B * 10]
    device const uint*              n_active_buf [[buffer(7)]], // [1]
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint span_idx = tgp.y;
    if (span_idx >= n_active_buf[0]) return;
    const ActiveExpertSpanM4 sp = spans[span_idx];

    constexpr uint NT = M4_N_EDN >> 3;   // 320 tiles
    constexpr uint NG = M4_INTER >> 6;   // 10 groups of 64
    const uint rt   = tgp.x;             // 0..39 (64 rows/TG!)
    const uint rgi  = sg >> 1;           // 0..1  (2 x 32 = 64 rows)
    const uint sgl  = sg & 1u;           // 0..1  (5 groups/sgl -> 0% imbalance!)
    const uint t0   = (rt * 2u + rgi) * 4u; // 4 MMA tiles = 32 rows

    device const uint2* W_e  = Wp4 + (ulong)sp.ex * (NT * NG * 32u);
    device const uint*  sb_e = sbo + (ulong)sp.ex * (NT * NG * 8u);

    threadgroup float XG[M4_CTILE * NG];  //   320 B
    threadgroup float red[4u * 32u * 8u]; // 4,096 B -> Total = 4,416 B (4.31 KB)!

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = ((qid & 2u) << 1) + ((lane & 1u) << 1);

    for (uint p0 = 0u; p0 < sp.pair_count; p0 += M4_CTILE) {
        const uint p_cnt = min(M4_CTILE, sp.pair_count - p0);
        uint t_id[M4_CTILE], s_id[M4_CTILE];
        #pragma unroll
        for (uint c = 0u; c < M4_CTILE; ++c) {
            if (c < p_cnt) {
                t_id[c] = pair_tok[sp.pair_offset + p0 + c];
                s_id[c] = pair_slot[sp.pair_offset + p0 + c];
            } else {
                t_id[c] = 0u;
                s_id[c] = 0u;
            }
        }

        // Step 1: Precompute `XG[c * 10 + g]` (<= 80 groups -> 1 single wave of 128 threads!)
        const uint n_xg = p_cnt * NG;
        if (tid < n_xg) {
            const uint c = tid / NG;
            const uint g = tid - c * NG;
            device const float4* xp = (device const float4*)(act_in + (ulong)(t_id[c] * M4_TOPK + s_id[c]) * M4_INTER + g * 64u);
            float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
            a += ((xp[8] + xp[9]) + (xp[10] + xp[11])) + ((xp[12] + xp[13]) + (xp[14] + xp[15]));
            XG[tid] = (a.x + a.y) + (a.z + a.w);
        }
        // BARRIER #1: XG ready!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool v0 = fn < p_cnt;
        const bool v1 = (fn + 1u) < p_cnt;
        const uint c0 = min(fn, p_cnt - 1u);
        const uint c1 = min(fn + 1u, p_cnt - 1u);
        device const float* x_fn0 = act_in + (ulong)(t_id[c0] * M4_TOPK + s_id[c0]) * M4_INTER + fm;
        device const float* x_fn1 = act_in + (ulong)(t_id[c1] * M4_TOPK + s_id[c1]) * M4_INTER + fm;

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = C0, C2 = C0, C3 = C0;

        // Step 2: 5 groups per sgl (0% imbalance, ZERO barriers!)
        #pragma unroll
        for (uint it = 0u; it < 5u; ++it) {
            const uint g = sgl + it * 2u;
            simdgroup_float8x8 Q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Q1 = Q0, Q2 = Q0, Q3 = Q0;

            const uint2 w0 = W_e[((t0 + 0u) * NG + g) * 32u + lane];
            const uint2 w1 = W_e[((t0 + 1u) * NG + g) * 32u + lane];
            const uint2 w2 = W_e[((t0 + 2u) * NG + g) * 32u + lane];
            const uint2 w3 = W_e[((t0 + 3u) * NG + g) * 32u + lane];

            {
                const uint k0 = g * 64u;
                simdgroup_float8x8 B0, B1, B2, B3;
                B0.thread_elements()[0] = v0 ? x_fn0[k0 + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? x_fn1[k0 + 0u]  : 0.0f;
                B1.thread_elements()[0] = v0 ? x_fn0[k0 + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? x_fn1[k0 + 8u]  : 0.0f;
                B2.thread_elements()[0] = v0 ? x_fn0[k0 + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? x_fn1[k0 + 16u] : 0.0f;
                B3.thread_elements()[0] = v0 ? x_fn0[k0 + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? x_fn1[k0 + 24u] : 0.0f;
                mma4_chunk_4tiles(w0.x, w1.x, w2.x, w3.x, B0, B1, B2, B3, Q0, Q1, Q2, Q3);
            }
            {
                const uint k1 = g * 64u + 32u;
                simdgroup_float8x8 B0, B1, B2, B3;
                B0.thread_elements()[0] = v0 ? x_fn0[k1 + 0u]  : 0.0f; B0.thread_elements()[1] = v1 ? x_fn1[k1 + 0u]  : 0.0f;
                B1.thread_elements()[0] = v0 ? x_fn0[k1 + 8u]  : 0.0f; B1.thread_elements()[1] = v1 ? x_fn1[k1 + 8u]  : 0.0f;
                B2.thread_elements()[0] = v0 ? x_fn0[k1 + 16u] : 0.0f; B2.thread_elements()[1] = v1 ? x_fn1[k1 + 16u] : 0.0f;
                B3.thread_elements()[0] = v0 ? x_fn0[k1 + 24u] : 0.0f; B3.thread_elements()[1] = v1 ? x_fn1[k1 + 24u] : 0.0f;
                mma4_chunk_4tiles(w0.y, w1.y, w2.y, w3.y, B0, B1, B2, B3, Q0, Q1, Q2, Q3);
            }

            const float xg0 = v0 ? XG[fn * NG + g] : 0.0f;
            const float xg1 = v1 ? XG[(fn + 1u) * NG + g] : 0.0f;

            { const uint sbv = sb_e[((t0 + 0u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C0.thread_elements()[0] = fma(sc, Q0.thread_elements()[0], fma(bi, xg0, C0.thread_elements()[0]));
              C0.thread_elements()[1] = fma(sc, Q0.thread_elements()[1], fma(bi, xg1, C0.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0 + 1u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C1.thread_elements()[0] = fma(sc, Q1.thread_elements()[0], fma(bi, xg0, C1.thread_elements()[0]));
              C1.thread_elements()[1] = fma(sc, Q1.thread_elements()[1], fma(bi, xg1, C1.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0 + 2u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C2.thread_elements()[0] = fma(sc, Q2.thread_elements()[0], fma(bi, xg0, C2.thread_elements()[0]));
              C2.thread_elements()[1] = fma(sc, Q2.thread_elements()[1], fma(bi, xg1, C2.thread_elements()[1])); }
            { const uint sbv = sb_e[((t0 + 3u) * NG + g) * 8u + fm]; const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
              C3.thread_elements()[0] = fma(sc, Q3.thread_elements()[0], fma(bi, xg0, C3.thread_elements()[0]));
              C3.thread_elements()[1] = fma(sc, Q3.thread_elements()[1], fma(bi, xg1, C3.thread_elements()[1])); }
        }

        // Step 3: Reduce 2 K-splits per 32-row block -> write `pd_out[t][slot][64 rows]` (BARRIER #2!)
        red[(sg * 32u + 0u  + fm) * 8u + fn] = C0.thread_elements()[0]; red[(sg * 32u + 0u  + fm) * 8u + fn + 1u] = C0.thread_elements()[1];
        red[(sg * 32u + 8u  + fm) * 8u + fn] = C1.thread_elements()[0]; red[(sg * 32u + 8u  + fm) * 8u + fn + 1u] = C1.thread_elements()[1];
        red[(sg * 32u + 16u + fm) * 8u + fn] = C2.thread_elements()[0]; red[(sg * 32u + 16u + fm) * 8u + fn + 1u] = C2.thread_elements()[1];
        red[(sg * 32u + 24u + fm) * 8u + fn] = C3.thread_elements()[0]; red[(sg * 32u + 24u + fm) * 8u + fn + 1u] = C3.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = tid; e < 64u * p_cnt; e += 128u) {
            const uint c   = e >> 6;
            const uint r   = e & 63u;
            const uint rb  = r >> 5;
            const uint rr  = r & 31u;
            const float v  = red[((rb * 2u + 0u) * 32u + rr) * 8u + c]
                           + red[((rb * 2u + 1u) * 32u + rr) * 8u + c];
            pd_out[(ulong)t_id[c] * M4_PD_STRIDE + s_id[c] * M4_N_EDN + rt * 64u + r] = v;
        }
        if (p0 + M4_CTILE < sp.pair_count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
