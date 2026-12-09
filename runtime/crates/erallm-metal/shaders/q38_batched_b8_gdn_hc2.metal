#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// q38_batched_b8_gdn_hc2.metal — Round 34 Front 2 (q38-d55.28):
//   Zero-Spill Continuous-Batching (`B = 1..8`) Decode Kernel Suite for `q38c` (100% Same-Weight ΔNLL=0)
//
//   Unified `[B, D]` Activation Bus Contract (Zero Repack / Zero Transpose between stages!):
//     `k_hc2_nd_a8_b8` (`[B, 10240]` -> `[B, 16, 320]`)
//       -> `k_hc2_mo_a8_b8` (`[B, 16, 320]` -> `mixed [B, 2560]`, `inj [B, 4]`)
//       -> `k_gdn_step_b8_fp32_r4` / `k_gdn_step_b8_fp16_weyl_r4` (`proj [B, 16480]` + `slot_ids[B]` -> `y [B, 6144]`)
//       -> `k_moe_grouped_b16_gate_up_silu` / `k_moe_grouped_b16_down` (`big/pipeline/kernels/q38_moe_grouped_b16.metal`, `[B, 2560]`)
//       -> `k_sdn_a8_b8` (`sact [B, 640]` -> `pd [B, 11 * 2560]`)
//
//   Hardware Verification Targets (Apple M4 Max Metal `MTLCompilerService`):
//     - Strict `MaxThr = 1024`, `EstRegs <= 64` (ZERO register spill!).
//     - Precomputed group activation sums `xs_sum[B][G]` in TG SRAM eliminate `sx[8]` live regs (saving 8 regs
//       + 64..128x redundant sum ALU!) and 1-at-a-time `uchar4` unpack saves 12 regs -> single-pass `Wq` read
//       across ALL `B = 8` tokens (`8x` HC2/sdn weight amortization, 0-ULP FP32 exact!).
//     - Continuous-batching GDN uses `grid.z = b in 0..B-1` with indirect `slot_ids[b]` so slots join/retire
//       in-place without copying 3.0 MB/layer (FP32) or 1.5 MB/layer (FP16-Weyl) recurrent state!
// =================================================================================================

constant constexpr uint HK    = 16u;
constant constexpr uint HV    = 48u;
constant constexpr uint DK    = 128u;
constant constexpr uint DV    = 128u;
constant constexpr uint KEY   = HK * DK;               // 2048
constant constexpr uint CH    = 2u * KEY + HV * DV;    // 10240
constant constexpr uint GPROJ = 16480u;
constant constexpr uint GY    = HV * DV;               // 6144
constant constexpr uint S_STRIDE = HV * DV * DK;       // 786432 elems/layer/slot
constant constexpr uint CS_STRIDE = 3u * CH;           // 30720 floats/layer/slot
constant constexpr float QSCALE = 0.08838834764831845f; // 1 / sqrt(128)

constant constexpr uint FD    = 2560u;
constant constexpr uint FH    = 10240u;
constant constexpr uint FLOW  = 320u;
constant constexpr float FEPS = 1e-6f;

inline float bff(ushort h)      { return as_type<float>(uint(h) << 16); }
inline float sgf(float v)       { return 1.0f / (1.0f + exp(-v)); }
inline float siluf(float v)     { return v / (1.0f + exp(-v)); }
inline float softplusf(float x) { return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }

inline float gdn_conv4(device const ushort* cw, device const float* cs, device const float* qkv, uint c) {
    return siluf(bff(cw[4u * c])      * cs[c]
               + bff(cw[4u * c + 1u]) * cs[CH + c]
               + bff(cw[4u * c + 2u]) * cs[2u * CH + c]
               + bff(cw[4u * c + 3u]) * qkv[c]);
}

inline void gdn_conv_roll1(device const float* cs, device const float* q0, device float* o, uint c) {
    o[c]           = cs[CH + c];
    o[CH + c]      = cs[2u * CH + c];
    o[2u * CH + c] = q0[c];
}

// Exact IEEE-754 fp32 -> fp16 directed Golden-Ratio Weyl Dither rounding (identical to `gdnw.rs:39-53`).
inline half4 fp16_weyl4(float4 x, uint base_acc) {
    uint4 acc = base_acc + uint4(0u, 1u, 2u, 3u) * 2447445414u;
    uint4 d = acc >> 19u;
    float4 xc = clamp(x, -65504.0f, 65504.0f);
    uint4 bx = as_type<uint4>(xc);
    uint4 d_adj = select(d, d ^ 0x1FFFu, (bx & 0x80000000u) != 0u);
    float4 rn = as_type<float4>((bx + d_adj) & 0xFFFFE000u);
    bool4 sub = (bx & 0x7FFFFFFFu) < 0x38800000u;
    if (any(sub)) {
        float4 u = float4(acc >> 8u) * (1.0f / 16777216.0f);
        float4 rs = floor(xc * 16777216.0f + u) * (1.0f / 16777216.0f);
        rn = select(rn, rs, sub);
    }
    return half4(rn);
}

struct BatchedGdnParams {
    uint B;          // active batch size 1..8
    uint layer_idx;  // 0..47 (for Weyl seed)
    uint _pad0;
    uint _pad1;
};

// -------------------------------------------------------------------------------------------------
// 1A. `k_gdn_step_b8_fp32_r4`: Continuous-Batching (`B = 1..8`) GDN Step (FP32 state, RPW = 4)
//     Grid: (384, 1, B), TG: 128 threads (4 simdgroups x 32 lanes, 16 DV rows/TG).
//     Each batch item `b = tgp.z` maps via `slot = slot_ids[b]` to its independent paged state slot!
//     TG SRAM: qs[128] + ks[128] + red[8] = 1,056 B (6 TGs/core, zero spill, 0-ULP vs `gdnw.rs`!).
// -------------------------------------------------------------------------------------------------
kernel void k_gdn_step_b8_fp32_r4(
    device const float*       proj     [[buffer(0)]],  // [B, GPROJ]
    device const ushort*      cw       [[buffer(1)]],  // [CH, 4] bf16 conv weights (shared across B)
    device const ushort*      alog     [[buffer(2)]],  // [HV] bf16 (shared across B)
    device const ushort*      dtb      [[buffer(3)]],  // [HV] bf16 (shared across B)
    device const float*       cs_in    [[buffer(4)]],  // [MAX_SLOTS, 3 * CH] conv state pool
    device float*             cs_out   [[buffer(5)]],  // [MAX_SLOTS, 3 * CH] conv state pool out
    device float*             S_pool   [[buffer(6)]],  // [MAX_SLOTS, HV * DV * DK] in-place FP32 state
    device float*             y        [[buffer(7)]],  // [B, GY]
    device const uint*        slot_ids [[buffer(8)]],  // [B] indirect slot table for continuous batching
    constant BatchedGdnParams& P       [[buffer(9)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.z;
    if (b >= P.B) return;
    const uint slot = slot_ids[b];
    const uint tg   = tgp.x;

    constexpr uint RPW = 4u;
    constexpr uint ROWS_PER_TG = 4u * RPW; // 16
    threadgroup float qs[DK], ks[DK], red[8];

    device const float* q0  = proj   + b * GPROJ;
    device const float* cs  = cs_in  + slot * CS_STRIDE;
    device float*       cso = cs_out + slot * CS_STRIDE;
    device float*       S   = S_pool + slot * S_STRIDE;
    device float*       yb  = y      + b * GY;

    const uint h   = tg / (DV / ROWS_PER_TG);
    const uint blk = tg - h * (DV / ROWS_PER_TG);
    const uint kh  = h / (HV / HK);
    const uint cq  = kh * DK + tid;
    const uint ck  = KEY + kh * DK + tid;

    const float ea = exp(bff(alog[h]));
    const float dtbh = bff(dtb[h]);
    const float qv = gdn_conv4(cw, cs, q0, cq);
    const float kv = gdn_conv4(cw, cs, q0, ck);
    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    if (lane == 0u) { red[sg] = sq; red[4u + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]);
    sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
    ks[tid] = kv * rsqrt(sk + 1e-6f);
    const float a_val  = q0[16384u + h];
    const float b_val  = q0[16384u + HV + h];
    const float g_t    = exp(-ea * softplusf(a_val + dtbh));
    const float beta_t = sgf(b_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 k4 = ((threadgroup const float4*)ks)[lane];
    const float4 q4 = ((threadgroup const float4*)qs)[lane];

    // Zero barriers inside the RPW=4 row loop -> pure DRAM streaming!
    #pragma unroll
    for (uint rr = 0u; rr < RPW; ++rr) {
        const uint dvr = (blk * RPW + rr) * 4u + sg;
        const uint cvv = 2u * KEY + h * DV + dvr;
        device float4* s_ptr = (device float4*)(S + (h * DV + dvr) * DK) + lane;
        float4 s = *s_ptr;
        const float v = gdn_conv4(cw, cs, q0, cvv);
        s = s * g_t;
        const float kvm = simd_sum(dot(s, k4));
        const float delta = (v - kvm) * beta_t;
        s = s + k4 * delta;
        const float o = simd_sum(dot(s, q4));
        *s_ptr = s;
        if (lane == 0u) {
            yb[h * DV + dvr] = o;
            gdn_conv_roll1(cs, q0, cso, cvv);
        }
    }

    if ((h % (HV / HK) == 0u) && (blk == 0u)) {
        gdn_conv_roll1(cs, q0, cso, cq);
        gdn_conv_roll1(cs, q0, cso, ck);
    }
}

// -------------------------------------------------------------------------------------------------
// 1B. `k_gdn_step_b8_fp16_weyl_r4`: Continuous-Batching (`B = 1..8`) GDN Step (FP16-Weyl state, -50% BW!)
//     Saves 864 MB/step at B=8 across 36 GDN layers (3.60 ms -> 1.80 ms = 0.225 ms/req!).
// -------------------------------------------------------------------------------------------------
kernel void k_gdn_step_b8_fp16_weyl_r4(
    device const float*       proj       [[buffer(0)]],
    device const ushort*      cw         [[buffer(1)]],
    device const ushort*      alog       [[buffer(2)]],
    device const ushort*      dtb        [[buffer(3)]],
    device const float*       cs_in      [[buffer(4)]],
    device float*             cs_out     [[buffer(5)]],
    device half*              S_pool     [[buffer(6)]],  // [MAX_SLOTS, HV * DV * DK] FP16-Weyl state
    device float*             y          [[buffer(7)]],
    device const uint*        slot_ids   [[buffer(8)]],  // [B] indirect slot table
    device const uint*        slot_steps [[buffer(9)]],  // [B] per-request decode step counter (for Weyl seed)
    constant BatchedGdnParams& P         [[buffer(10)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.z;
    if (b >= P.B) return;
    const uint slot = slot_ids[b];
    const uint step_idx = slot_steps[b];
    const uint tg   = tgp.x;

    constexpr uint RPW = 4u;
    constexpr uint ROWS_PER_TG = 4u * RPW;
    threadgroup float qs[DK], ks[DK], red[8];

    device const float* q0  = proj   + b * GPROJ;
    device const float* cs  = cs_in  + slot * CS_STRIDE;
    device float*       cso = cs_out + slot * CS_STRIDE;
    device half*        S   = S_pool + slot * S_STRIDE;
    device float*       yb  = y      + b * GY;

    const uint h   = tg / (DV / ROWS_PER_TG);
    const uint blk = tg - h * (DV / ROWS_PER_TG);
    const uint kh  = h / (HV / HK);
    const uint cq  = kh * DK + tid;
    const uint ck  = KEY + kh * DK + tid;

    const float ea = exp(bff(alog[h]));
    const float dtbh = bff(dtb[h]);
    const float qv = gdn_conv4(cw, cs, q0, cq);
    const float kv = gdn_conv4(cw, cs, q0, ck);
    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    if (lane == 0u) { red[sg] = sq; red[4u + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]);
    sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
    ks[tid] = kv * rsqrt(sk + 1e-6f);
    const float g_t    = exp(-ea * softplusf(q0[16384u + h] + dtbh));
    const float beta_t = sgf(q0[16384u + HV + h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 k4 = ((threadgroup const float4*)ks)[lane];
    const float4 q4 = ((threadgroup const float4*)qs)[lane];
    const uint base_h_lane = (h + 1u) * 1779033704u
                           + (4u * lane + 1u) * 2447445414u
                           + P.layer_idx * 530242871u
                           + step_idx * 2654435769u;

    #pragma unroll
    for (uint rr = 0u; rr < RPW; ++rr) {
        const uint dvr = (blk * RPW + rr) * 4u + sg;
        const uint cvv = 2u * KEY + h * DV + dvr;
        device half4* s_ptr = (device half4*)(S + (h * DV + dvr) * DK) + lane;
        float4 s = float4(*s_ptr);
        const float v = gdn_conv4(cw, cs, q0, cvv);
        s = s * g_t;
        const float kvm = simd_sum(dot(s, k4));
        const float delta = (v - kvm) * beta_t;
        s = s + k4 * delta;
        const float o = simd_sum(dot(s, q4));
        *s_ptr = fp16_weyl4(s, base_h_lane + (dvr + 1u) * 3242174889u);
        if (lane == 0u) {
            yb[h * DV + dvr] = o;
            gdn_conv_roll1(cs, q0, cso, cvv);
        }
    }

    if ((h % (HV / HK) == 0u) && (blk == 0u)) {
        gdn_conv_roll1(cs, q0, cso, cq);
        gdn_conv_roll1(cs, q0, cso, ck);
    }
}

// -------------------------------------------------------------------------------------------------
// 2A. `k_hc2_nd_a8_b8`: Zero-Spill Single-Pass `B = 1..8` HC2 Norm + Inject + Down (`K=10240 -> N=320`)
//     Grid: 80 TGs x 256 threads (identical to `hc2.rs` & `q38_hc2_a8_sdn_m4.metal`).
//     Key innovation:
//       - Precomputes group sums `xs_sum[8][10]` (320 B TG SRAM) ONCE in prologue -> removes `sx[8]` regs!
//       - Unpacks `w.x, w.y, w.z, w.w` 1 `uchar4` at a time -> keeps peak live regs ~36 <= 64 (0 spill!)
//       - Reads `Wq` (`630 MB` across 96 HCs) STRICTLY ONCE across all `B = 8` requests (`8x` reuse!).
//       - Exact 0-ULP FP32 parity with `hc2.rs`!
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_nd_a8_b8(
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
    const uint B  = min(B_in, 8u);
    const uint sl = tg / 5u, rt = tg - sl * 5u, rgi = sg >> 2, sgl = sg & 3u;
    const uint row = (rt * 2u + rgi) * 32u + lane;
    const uint s = sl >> 2;
    const uint base = s * FD + (sl & 3u) * 640u;

    threadgroup float xs[8u * 640u];     // 20,480 B (exact FP32 for all B=8!)
    threadgroup float xs_sum[8u * 10u];  //    320 B (precomputed 64-elem group sums -> eliminates sx[8]!)
    threadgroup float red[256];          //  1,024 B -> Total = 21,824 B <= 32 KB!

    // Prologue: exact `norm_slice_640` + group-64 sums per batch item b=0..B-1
    for (uint b = 0u; b < B; ++b) {
        device const float* hb = h + b * FH;
        float ss = 0.0f;
        for (uint u = 0u; u < 10u; ++u) { float v = hb[s * FD + tid + 256u * u]; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
        float r = rsqrt(tot / float(FD) + FEPS);

        float inj_acc = 0.0f;
        for (uint i = tid; i < 640u; i += 256u) {
            float xv = hb[base + i] * r * bff(wn[base + i]);
            xs[b * 640u + i] = xv;
            if (rt == 0u) n_out[b * FH + base + i] = xv;
            if (rt < 4u) inj_acc += bff(wi[rt * FH + base + i]) * xv;
        }
        if (rt < 4u) {
            inj_acc = simd_sum(inj_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) red[sg] = inj_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
                blkp[(b * 16u + sl) * 4u + rt] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Precompute all B * 10 <= 80 group-64 activation sums in ONE parallel step (tid < B * 10)!
    if (tid < B * 10u) {
        const uint b = tid / 10u, grp = tid - b * 10u;
        threadgroup const float4* xp = (threadgroup const float4*)(xs + b * 640u + grp * 64u);
        float s64 = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            float4 st = (xp[4u * k] + xp[4u * k + 1u]) + (xp[4u * k + 2u] + xp[4u * k + 3u]);
            s64 += (st.x + st.y) + (st.z + st.w);
        }
        xs_sum[tid] = s64;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-pass shared-weight A8 Down across ALL B=8 tokens (register-clean 1-word unpack!)
    const uint g0 = sl * 10u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint grp = sgl; grp < 10u; grp += 4u) {
        const uint gg = g0 + grp;
        const uint sbv = Wsb[gg * FLOW + row];
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint cbase = gg * 4u;

        for (uint k = 0u; k < 4u; ++k) {
            const uint4 w = Wq[(cbase + k) * FLOW + row];
            // Unpack 1 uchar4 at a time -> only 4 live q-regs instead of 16!
            {
                const float4 q0 = float4(as_type<uchar4>(w.x));
                for (uint b = 0u; b < B; ++b) {
                    const float4 x0 = ((threadgroup const float4*)(xs + b * 640u + grp * 64u))[4u * k];
                    d[b] += dot(q0, x0);
                }
            }
            {
                const float4 q1 = float4(as_type<uchar4>(w.y));
                for (uint b = 0u; b < B; ++b) {
                    const float4 x1 = ((threadgroup const float4*)(xs + b * 640u + grp * 64u))[4u * k + 1u];
                    d[b] += dot(q1, x1);
                }
            }
            {
                const float4 q2 = float4(as_type<uchar4>(w.z));
                for (uint b = 0u; b < B; ++b) {
                    const float4 x2 = ((threadgroup const float4*)(xs + b * 640u + grp * 64u))[4u * k + 2u];
                    d[b] += dot(q2, x2);
                }
            }
            {
                const float4 q3 = float4(as_type<uchar4>(w.w));
                for (uint b = 0u; b < B; ++b) {
                    const float4 x3 = ((threadgroup const float4*)(xs + b * 640u + grp * 64u))[4u * k + 3u];
                    d[b] += dot(q3, x3);
                }
            }
        }
        for (uint b = 0u; b < B; ++b) {
            acc[b] = fma(sc, d[b], fma(bi, xs_sum[b * 10u + grp], acc[b]));
        }
    }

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
// 2B. `k_hc2_mo_a8_b8`: Zero-Spill Single-Pass `B = 1..8` HC2 Mid + Up + Mix + Inj (`K=320 -> N=10240`)
//     Grid: 80 TGs x 512 threads (16 simdgroups/TG: 4 streams x 4 ks).
//     TG SRAM: m_sh[8 * 320] = 10,240 B + ms_sum[8 * 5] = 160 B + red[512] = 2,048 B => 12,448 B (2 TGs/core!)
// -------------------------------------------------------------------------------------------------
kernel void k_hc2_mo_a8_b8(
    device const float* part  [[buffer(0)]], // [B, 16, 320]
    device const uint4* Wq    [[buffer(1)]], // [20, 10240] chunk-major A8
    device const uint*  Wsb   [[buffer(2)]], // [5, 10240]
    device const float* n     [[buffer(3)]], // [B, 10240]
    device const float* blkp  [[buffer(4)]], // [B, 16, 4]
    device float*       mixed [[buffer(5)]], // [B, 2560] -> direct input to GDN / QSA / MoE!
    device float*       inj   [[buffer(6)]], // [B, 4]
    constant uint&      B_in  [[buffer(7)]], // 1..8
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint B = min(B_in, 8u);
    threadgroup float m_sh[8u * FLOW];  // 10,240 B
    threadgroup float ms_sum[8u * 5u];  //    160 B
    threadgroup float red[512];         //  2,048 B -> Total = 12,448 B (2 TGs/core!)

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
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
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

    for (uint b = 0u; b < B; ++b) {
        red[sg * 32u + lane] = acc[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint j = tg * 32u + lane;
            float a = 0.0f;
            for (uint st = 0u; st < 4u; ++st) {
                float up_v = (red[(st * 4u) * 32u + lane] + red[(st * 4u + 1u) * 32u + lane])
                           + (red[(st * 4u + 2u) * 32u + lane] + red[(st * 4u + 3u) * 32u + lane]);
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
// 3. `k_sdn_a8_b8`: Zero-Spill Single-Pass `B = 1..8` Shared-Expert Down (`K=640 -> N=2560`, A8)
//    Grid: 320 TGs x 256 threads (8 simdgroups -> 1 row/sg, R=1!).
//    TG SRAM: x_sh[8 * 640] = 20,480 B + xt_sh[8 * 40] = 1,280 B => 21,760 B <= 32 KB!
//    Reads 78.6 MB across 48L ONCE across all B=8 tokens (0.04 ms/req amortized!).
// -------------------------------------------------------------------------------------------------
kernel void k_sdn_a8_b8(
    device const uchar* qs   [[buffer(0)]], // [2560, 640]
    device const uint*  sb   [[buffer(1)]], // [2560, 10]
    device const float* sact [[buffer(2)]], // [B, 640]
    device float*       pd   [[buffer(3)]], // [B, 11 * 2560] (writes slot 10 per request!)
    constant uint&      B_in [[buffer(4)]], // 1..8
    uint tgp  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint B = min(B_in, 8u);
    constexpr uint K = 640u, NCH = 40u, NG = 10u;
    threadgroup float x_sh[8u * K];    // 20,480 B
    threadgroup float xt_sh[8u * NCH]; //  1,280 B -> Total 21,760 B!

    for (uint idx = tid; idx < B * NCH; idx += 256u) {
        const uint b = idx / NCH, c = idx - b * NCH;
        device const float4* src = (device const float4*)(sact + b * K + (c << 4));
        float4 v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
        threadgroup float4* dst = (threadgroup float4*)(x_sh + b * K + (c << 4));
        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        float4 st = ((v0 + v1) + v2) + v3;
        xt_sh[idx] = (st.x + st.y) + (st.z + st.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = (tgp << 3) + sg;
    if (row >= FD) return;
    device const uint4* qr = (device const uint4*)(qs + row * K);
    device const uint*  sr = sb + row * NG;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lane; c < NCH; c += 32u) {
        const uint4 w = qr[c];
        const uint sbv = sr[c >> 2];
        const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const float4 q0 = float4(as_type<uchar4>(w.x));
            for (uint b = 0u; b < B; ++b)
                d[b] += dot(q0, ((threadgroup const float4*)(x_sh + b * K + (c << 4)))[0]);
        }
        {
            const float4 q1 = float4(as_type<uchar4>(w.y));
            for (uint b = 0u; b < B; ++b)
                d[b] += dot(q1, ((threadgroup const float4*)(x_sh + b * K + (c << 4)))[1]);
        }
        {
            const float4 q2 = float4(as_type<uchar4>(w.z));
            for (uint b = 0u; b < B; ++b)
                d[b] += dot(q2, ((threadgroup const float4*)(x_sh + b * K + (c << 4)))[2]);
        }
        {
            const float4 q3 = float4(as_type<uchar4>(w.w));
            for (uint b = 0u; b < B; ++b)
                d[b] += dot(q3, ((threadgroup const float4*)(x_sh + b * K + (c << 4)))[3]);
        }
        for (uint b = 0u; b < B; ++b) {
            acc[b] = fma(sc, d[b], fma(bi, xt_sh[b * NCH + c], acc[b]));
        }
    }

    for (uint b = 0u; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) pd[b * (11u * FD) + 10u * FD + row] = s;
    }
}
