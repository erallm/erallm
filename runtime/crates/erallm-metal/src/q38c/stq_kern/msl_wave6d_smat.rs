//! ADR-0003 Metal Wave 6D opt-in prefill kernels (separate `wave6d_smat.metal` library; `stq.metal` and
//! `wave6a.metal` stay byte-identical).
//!
//! - `stq_lane_read_k6_bl`: branchless K6 (`N = 96`) lane window, bit-identical to `stq_lane_read<96>` (the odd/even
//!   `g` split becomes two `select`s; all three words are always loaded, in bounds `0..48`).
//! - `k_stq_k6_smat_w6d` (Wave 6E-2 `MTILE = 64`): dense K6 prefill GEMM, same ABI as `k_stq_k6_mma_pf`. 256 threads =
//!   8 SGs x 16 output cols (1 trellis tile / SG) x 64 tokens, so each K6 tile is decoded once per 64 tokens. The K
//!   loop reads `x_prep` straight from device memory (L1): 0 B TG smem and 0 barriers. `switch ((m_tile - 1) >> 3)`
//!   selects `SMAT_RUN(MB_R)`, `MB_R in 1..8` (`2 * MB_R` accumulators). The fused H128 + `svh` epilogue uses
//!   `float sm[8 * 128]` (4096 B) per 8-row block, one row per SG.
//! - `k_stq_{egu,edn}_smat_w6d` (Wave 6G-2 / 6K-1 `MTILE = 64`): grouped-expert MMA with the same bindings / indirect
//!   grid, 256 threads = 8 SGs x 16 output cols (1 trellis tile / SG) x 64 tokens: `SMAT_RUN(1..8)` by `(cnt - 1) >> 3`
//!   (`acc[2][MB_R]`, max 32 FP32 regs/lane), cooperative `uint4` TGSM staging for `MB_R >= 4` / zero-barrier L1 loads
//!   for `MB_R <= 3`, `float sm[16 * 128]` (`8192 B`, `W6D_MOE_TG_BYTES`) aliasing `xs[64 * 40]` and 2x8-row epilogue.
//!   Rates `N in {48, 56, 64, 80, 96}` decode via `stq_w6e_tile<N>`.
//! - Finite-range FP16 MMA contract (`mem_2f32b23a`): finite inputs and dequantized weights with `|x|, |w| <= 32768`;
//!   zero synthetic scalar fallback.
//!
//! `stq_w6d_mma_step` streams `b` per 8-row block (2 live `half` fragments). Per output element the FP32 accumulation
//! order (`a[nb][0] * b0` then `a[nb][1] * b1` per 16-wide K step) and the epilogue arithmetic match the kernels they
//! replace; rows beyond the tile only feed unstored accumulator columns.

use super::msl_prefill_wave6::{w6_max_slots, w6_max_tiles, W6_MTILE, W6_MTILE_MAX};
use super::msl_wave6e::W6E_READERS_SRC;
use super::*;

/// Kernel entry points of the `wave6d_smat.metal` library (beyond the `stq.metal` prefix).
pub const WAVE6D_KERNELS: [&str; 3] = [
    "k_stq_k6_smat_w6d",
    "k_stq_egu_smat_w6d",
    "k_stq_edn_smat_w6d",
];

/// Threads per TG of `k_stq_k6_smat_w6d` (8 SGs x 16 output columns).
pub const W6D_K6_THREADS: u64 = 256;
/// Token rows per `k_stq_k6_smat_w6d` TG (`m_tile`).
pub const W6D_K6_MTILE: usize = 64;
/// Threads per TG of `k_stq_{egu,edn}_smat_w6d` (8 SGs x 16 output columns).
pub const W6D_MOE_THREADS: u64 = 256;
/// Token rows per Wave 6D MoE tile (`cnt`, planner `cfg.w = 64`).
pub const W6D_MOE_MTILE: usize = 64;
/// TG memory of dense `k_stq_k6_smat_w6d`: the `float sm[8 * 128]` epilogue (`4096 B`; K loop uses none).
pub const W6D_TG_BYTES: usize = 8 * 128 * 4;
/// TG memory of grouped MoE `k_stq_{egu,edn}_smat_w6d`: `float sm[16 * 128]` (`8192 B`, aliasing `xs[64 * 40]`).
pub const W6D_MOE_TG_BYTES: usize = 16 * 128 * 4;

/// Accumulator 8-row blocks `MB_R` of `SMAT_RUN` for `rows` live rows (`1..=64`): `((rows - 1) >> 3) + 1`.
pub fn w6d_mb_r(rows: usize) -> usize {
    assert!((1..=W6D_K6_MTILE).contains(&rows), "w6d_mb_r: rows={rows}");
    ((rows - 1) >> 3) + 1
}

/// Threads per TG of Wave 6D kernel `name` (panics on an unknown name).
pub fn w6d_threads(name: &str) -> u64 {
    match name {
        "k_stq_k6_smat_w6d" => W6D_K6_THREADS,
        "k_stq_egu_smat_w6d" | "k_stq_edn_smat_w6d" => W6D_MOE_THREADS,
        _ => panic!("w6d_threads: unknown Wave 6D kernel {name}"),
    }
}

/// Planner / pre-rotation tile rows for the Wave 6A MoE path (`64` with `MOE_SMAT=1`, else Wave 6A `32`).
pub fn w6d_moe_tile_rows(moe_smat: bool) -> usize {
    if moe_smat {
        W6D_MOE_MTILE
    } else {
        W6_MTILE
    }
}

/// Indirect dispatch threads per TG for the selected MoE MMA kernel (`256` with `MOE_SMAT=1`, else Wave 6A `128`).
pub fn w6d_moe_dispatch_threads(moe_smat: bool) -> u64 {
    if moe_smat {
        W6D_MOE_THREADS
    } else {
        128
    }
}

/// `k_stq_k6_smat_w6d` grid for `n` output cols and `mt` rows: `(n / 128, ceil(mt / 64), 1)`.
pub fn w6d_k6_grid(n: usize, mt: usize) -> (usize, usize) {
    (n / 128, mt.div_ceil(W6D_K6_MTILE))
}

/// Standalone `wave6d_smat.metal`: the baseline `stq.metal` source (helpers) followed by the Wave 6D kernels.
pub fn wave6d_smat_library_src(cfg: &ModelCfg) -> String {
    super::msl_prefill_wave6::w6_validate_shape(cfg)
        .unwrap_or_else(|e| panic!("wave6d_smat_library_src: {e}"));
    assert_eq!(
        W6_MTILE_MAX, W6D_MOE_MTILE,
        "Wave 6D MoE tiles match the Wave 6A wide tile cap"
    );
    let mut s = stq_msl_for(cfg);
    let slots = w6_max_slots(cfg.topk);
    writeln!(
        s,
        "// ---- ADR-0003 Wave 6D (opt-in, EVORUN_METAL_WAVE6_K6_SMAT / EVORUN_METAL_WAVE6_MOE_SMAT) ----\n\
         // Finite-range FP16 MMA contract (mem_2f32b23a): finite x_prep/xh and dequantized weights with |x|, |w| <= 32768; no scalar fallback.\n\
         constant constexpr uint STQ_W6D_MTILE = {W6D_MOE_MTILE}u;\n\
         constant constexpr uint STQ_W6D_K6_MTILE = {W6D_K6_MTILE}u;\n\
         constant constexpr uint STQ_W6D_MAX_SLOTS = {slots}u;\n\
         constant constexpr uint STQ_W6D_MAX_TILES = {}u;",
        w6_max_tiles(cfg.ne, slots)
    )
    .unwrap();
    s.push_str(W6D_K6_BL_SRC);
    s.push_str(W6E_READERS_SRC);
    s.push_str(W6D_HELPERS_SRC);
    s.push_str(W6D_K6_SRC);
    s.push_str(W6D_MOE_RUN_SRC);
    emit_w6d_moe(&mut s, true);
    emit_w6d_moe(&mut s, false);
    s
}

pub(super) const W6D_K6_BL_SRC: &str = r#"
// Branchless K6 (N = 96, W = 48) lane window, bit-identical to `stq_lane_read<96>` for every g in [0, 32):
// odd g -> (a, b); even g -> (a:b >> 16, b:c >> 16). Two selects, no lane-divergent branch; last/prev/third < 48.
__attribute__((always_inline)) static inline uint2 stq_lane_read_k6_bl(const device uint* words, uint g) {
  const uint end = 48u * (g + 1u);
  const uint last = (end - 1u) >> 5u;
  const uint prev = (last == 0u) ? 47u : (last - 1u);
  const uint third = (prev == 0u) ? 47u : (prev - 1u);
  const uint a = words[last], b = words[prev], c = words[third];
  const uint s = ((g & 1u) ^ 1u) << 4u;
  const uint lo = (s != 0u) ? ((a >> 16u) | (b << 16u)) : a;
  const uint hi = (s != 0u) ? ((b >> 16u) | (c << 16u)) : b;
  return uint2(lo, hi);
}
"#;

const W6D_HELPERS_SRC: &str = r#"
// Unpack the SG's NT 16x16 weight tiles (`words + t * N / 2`) into a[nb][kb]: nb = 8-col block (0..2 NT), kb = 8-wide
// K half. Rates 48 / 56 / 64 / 80 / 96 take `stq_w6e_tile<N>`, other rates `stq_smat_tile_n<N>`.
template<uint N, uint NT>
__attribute__((always_inline)) static inline void stq_w6d_a_frags(
    const device uint* words, uint g, thread simdgroup_matrix<half, 8, 8> (&a)[2u * NT][2]) {
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < NT; t++) {
    half2 p0, p1, p2, p3;
    if (N == 48u || N == 56u || N == 64u || N == 80u || N == 96u) {
      stq_w6e_tile<N>(words + t * (N >> 1u), g, p0, p1, p2, p3);
    } else {
      stq_smat_tile_n<N>(words + t * (N >> 1u), g, p0, p1, p2, p3);
    }
    a[2u * t][0].thread_elements()[0] = p0.x; a[2u * t][0].thread_elements()[1] = p0.y;
    a[2u * t][1].thread_elements()[0] = p1.x; a[2u * t][1].thread_elements()[1] = p1.y;
    a[2u * t + 1u][0].thread_elements()[0] = p2.x; a[2u * t + 1u][0].thread_elements()[1] = p2.y;
    a[2u * t + 1u][1].thread_elements()[0] = p3.x; a[2u * t + 1u][1].thread_elements()[1] = p3.y;
  }
}

// One 16-wide K step of SMAT_RUN(MB_R) over NB 8-col blocks, streaming b per 8-row block mb (only b0 / b1 live):
// b_kb(k, tok) = xk[row(tok) * K + kb * 8 + k] (xk already offset by fm). Rows of blocks mb < MB_R - 1 are always live
// (unclamped); the last block reads its clamped rows r0_last / r1_last, so duplicated rows only feed accumulator
// columns that are never stored. acc[nb][mb] += a[nb][0] b0 then a[nb][1] b1 (the K order of `k_stq_k6_mma_pf` /
// `stq_w6_moe_mma`).
template<uint NB, uint MB_R>
__attribute__((always_inline)) static inline void stq_w6d_mma_step(
    const device half* xk, uint fn_off, uint K, uint r0_last, uint r1_last,
    thread simdgroup_matrix<half, 8, 8> (&a)[NB][2], thread simdgroup_matrix<float, 8, 8> (&acc)[NB][MB_R]) {
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < MB_R; mb++) {
    const uint r0 = (mb + 1u < MB_R) ? (fn_off + mb * 8u * K) : r0_last;
    const uint r1 = (mb + 1u < MB_R) ? (r0 + K) : r1_last;
    simdgroup_matrix<half, 8, 8> b0, b1;
    b0.thread_elements()[0] = xk[r0];      b0.thread_elements()[1] = xk[r1];
    b1.thread_elements()[0] = xk[r0 + 8u]; b1.thread_elements()[1] = xk[r1 + 8u];
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < NB; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][0], b0, acc[nb][mb]);
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < NB; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][1], b1, acc[nb][mb]);
  }
}

// Spill accumulator block mb (scaled by `scale`) into token-major sm[8][128]: (fn, fn + 1) x (sg * NB * 8 + nb * 8 + fm).
template<uint NB, uint MB_R>
__attribute__((always_inline)) static inline void stq_w6d_spill(
    threadgroup float* sm, thread simdgroup_matrix<float, 8, 8> (&acc)[NB][MB_R], uint mb, uint sg, ushort fm,
    ushort fn, float scale) {
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < NB; nb++) {
    const uint c = sg * (NB * 8u) + nb * 8u + uint(fm);
    sm[uint(fn) * 128u + c] = acc[nb][mb].thread_elements()[0] * scale;
    sm[(uint(fn) + 1u) * 128u + c] = acc[nb][mb].thread_elements()[1] * scale;
  }
}
"#;

const W6D_K6_SRC: &str = r#"
// SMAT_RUN(MB_R) of `k_stq_k6_smat_w6d` (Wave 6E-2: 1 K6 tile x 64 tokens per SG): 0 B TG smem and 0 barriers in the
// K loop; `flags & 1` epilogue per 8-row block: spill (x4096) -> 1 barrier -> 8 SGs x 1 row H128 + svh -> barrier
// only before the next block's spill.
template<uint MB_R>
__attribute__((always_inline)) static inline void stq_w6d_k6_run(
    const device uint* wp, ulong row_stride_w, const device half* xr, uint K, uint IT, uint m_tile,
    ushort fm, ushort fn, uint g, uint sg, ushort lane, threadgroup float* sm,
    device const half* svh, device float* y, uint y_stride, uint y_col_off, uint col0, uint m0, uint flags) {
  const uint fn_off = uint(fn) * K;
  const uint r0_last = min((MB_R - 1u) * 8u + uint(fn), m_tile - 1u) * K;
  const uint r1_last = min((MB_R - 1u) * 8u + uint(fn) + 1u, m_tile - 1u) * K;
  simdgroup_matrix<float, 8, 8> acc[2][MB_R];
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < 2u; nb++) {
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_R; mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  for (uint tk = 0u; tk < IT; tk++) {
    simdgroup_matrix<half, 8, 8> a[2][2];
    stq_w6d_a_frags<96u, 1u>(wp, g, a);
    stq_w6d_mma_step<2u, MB_R>(xr + tk * 16u, fn_off, K, r0_last, r1_last, a, acc);
    wp += row_stride_w;
  } // end K loop
  const uint sg_col = sg * 16u;
  if ((flags & 1u) != 0u) {
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_R; mb++) {
      const uint mc = min(8u, m_tile - mb * 8u);
      stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 4096.0f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint r = sg;
      if (r < mc) {
        const uint sb = r * 128u;
        const float4 v = float4(sm[sb + lane], sm[sb + lane + 32u], sm[sb + lane + 64u], sm[sb + lane + 96u]);
        const float4 h = stq_h128_simd(v, lane);
        const ulong ob = ulong(m0 + mb * 8u + r) * ulong(y_stride) + ulong(y_col_off + col0);
        y[ob + lane] = h.x * float(svh[col0 + lane]);
        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);
        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);
        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);
      }
      if (mb + 1u < MB_R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 2u; nb++) {
      const ulong oc = ulong(y_col_off + col0 + sg_col + nb * 8u + uint(fm));
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < MB_R; mb++) {
        const uint m = mb * 8u + uint(fn);
        if (m < m_tile) y[ulong(m0 + m) * ulong(y_stride) + oc] = stq_out(acc[nb][mb].thread_elements()[0]);
        if (m + 1u < m_tile) y[ulong(m0 + m + 1u) * ulong(y_stride) + oc] = stq_out(acc[nb][mb].thread_elements()[1]);
      }
    }
  }
}

// Wave 6D dense K6 (N = 96) prefill GEMM: drop-in for `k_stq_k6_mma_pf` (same bindings, dims, opts, grid x).
// Finite-range FP16 MMA contract (mem_2f32b23a): finite x_prep and dequantized weights with |x|, |w| <= 32768; no scalar fallback.
// dims = (IT, OT, M_tot, y_stride); opts = (y_col_off, flags: bit0 = fused H128 + svh, 0, 0).
// Grid: (OT / 8, ceil(M_tot / 64), 1) x 256 threads (8 SGs x 16 out cols = 128 cols x 64 tokens / TG).
// TG memory: sm[8][128] FP32 = 4096 B (epilogue only).
kernel void k_stq_k6_smat_w6d(
    device const uint* trellis [[buffer(0)]],
    device const half* x_prep [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, M_tot = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x, flags = opts.y;
  const uint blk_n = tgp.x;
  const uint m0 = tgp.y * STQ_W6D_K6_MTILE;
  const uint col0 = blk_n * 128u;
  if (m0 >= M_tot || col0 >= OT * 16u) return;
  const uint m_tile = min(STQ_W6D_K6_MTILE, M_tot - m0);
  const uint K = IT * 16u;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const ulong row_stride_w = ulong(OT) * 48ul;
  const device uint* wp = trellis + (blk_n * 8u + sg) * 48u;
  const device half* xr = x_prep + ulong(m0) * ulong(K) + ulong(fm);
  threadgroup float sm[8 * 128];
  switch ((m_tile - 1u) >> 3u) {
    case 0u: stq_w6d_k6_run<1u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 1u: stq_w6d_k6_run<2u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 2u: stq_w6d_k6_run<3u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 3u: stq_w6d_k6_run<4u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 4u: stq_w6d_k6_run<5u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 5u: stq_w6d_k6_run<6u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    case 6u: stq_w6d_k6_run<7u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
    default: stq_w6d_k6_run<8u>(wp, row_stride_w, xr, K, IT, m_tile, fm, fn, g, sg, lane, sm, svh, y, y_stride, y_col_off, col0, m0, flags); break;
  }
}
"#;

const W6D_MOE_RUN_SRC: &str = r#"
// Validated Wave 6A tile header (identical to `stq_w6_tile_cnt`; returns 0 when the TG has no work).
__attribute__((always_inline)) static inline uint stq_w6d_tile_cnt(
    device const StqMoeTile* tiles, device const uint* n_tiles_buf, uint ti, uint slot_cap, thread StqMoeTile& tile) {
  const uint n_tiles = min(n_tiles_buf[0], STQ_W6D_MAX_TILES);
  if (ti >= n_tiles) return 0u;
  tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > STQ_W6D_MTILE || tile.start >= slot_cap) return 0u;
  return min(tile.count, slot_cap - tile.start);
}

// Cooperative uint4 TGSM staging K-loop for MoE SMAT (MB_R >= 4, cnt > 24): K_STEP = 32, XSTR = 40 (16B-aligned,
// 64 * 40 * 2 = 5120 B aliased onto sm[16 * 128] = 8192 B, zero extra TGSM). Exact same FP32 MMA order as L1 path.
template<uint N, uint OT, uint K, uint MB_R>
__attribute__((always_inline)) static inline void stq_w6d_moe_tgsm_kloop(
    const device uint* wp, const device half* x_base, uint cnt, ushort fm, ushort fn, uint g, uint sg, ushort lane,
    threadgroup float* sm, thread simdgroup_matrix<float, 8, 8> (&acc)[2][MB_R]) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr ulong ROW_STRIDE_W = ulong(OT) * ulong(PACKED_W);
  constexpr uint XSTR = 40u;
  threadgroup half* xs = (threadgroup half*)sm;
  const uint tid = sg * 32u + uint(lane);
  const uint load_row = tid >> 2u;
  const uint load_col = (tid & 3u) * 8u;
  const uint r_load = min(load_row, cnt - 1u);
  const device half* gx = x_base + ulong(r_load) * ulong(K) + ulong(load_col);
  threadgroup uint4* dst_x = (threadgroup uint4*)(xs + load_row * XSTR + load_col);
  const uint fn_off = uint(fn) * XSTR;
  *dst_x = *((const device uint4*)gx);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint tk = 0u; tk < K / 16u; tk += 2u) {
    const bool has_next = (tk + 2u) < (K / 16u);
    const uint4 nxt = has_next ? *((const device uint4*)(gx + ulong(tk + 2u) * 16ul)) : uint4(0u);
    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 2u; ++sub) {
      simdgroup_matrix<half, 8, 8> a[2][2];
      stq_w6d_a_frags<N, 1u>(wp, g, a);
      threadgroup const half* xk = xs + sub * 16u + uint(fm);
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < MB_R; ++mb) {
        const uint r0 = fn_off + mb * 8u * XSTR;
        const uint r1 = r0 + XSTR;
        simdgroup_matrix<half, 8, 8> b0, b1;
        b0.thread_elements()[0] = xk[r0];      b0.thread_elements()[1] = xk[r1];
        b1.thread_elements()[0] = xk[r0 + 8u]; b1.thread_elements()[1] = xk[r1 + 8u];
        simdgroup_multiply_accumulate(acc[0][mb], a[0][0], b0, acc[0][mb]);
        simdgroup_multiply_accumulate(acc[1][mb], a[1][0], b0, acc[1][mb]);
        simdgroup_multiply_accumulate(acc[0][mb], a[0][1], b1, acc[0][mb]);
        simdgroup_multiply_accumulate(acc[1][mb], a[1][1], b1, acc[1][mb]);
      }
      wp += ROW_STRIDE_W;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has_next) {
      *dst_x = nxt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// 2x8-row epilogue for MoE SMAT (MB_R >= 2) using sm[16 * 128] (8192 B): halves epilogue barriers, caches sv4 once,
// and supports contiguous tile-sorted GU output when `GU && sorted_gu` (`w6.w != 0u`).
template<uint MB_R, bool GU>
__attribute__((always_inline)) static inline void stq_w6d_moe_epilogue2(
    threadgroup float* sm, thread simdgroup_matrix<float, 8, 8> (&acc)[2][MB_R], uint cnt, ushort fm, ushort fn,
    uint sg, ushort lane, device const float* xsc_p, device const uint* slot_p, uint slot_cap,
    device const half* svh_p, device float* out, uint pass, uint col0, uint tile_start, bool sorted_gu) {
  const float4 sv4 = float4(
      float(svh_p[lane]), float(svh_p[lane + 32u]),
      float(svh_p[lane + 64u]), float(svh_p[lane + 96u]));
  #pragma clang loop unroll(full)
  for (uint mb2 = 0u; mb2 < MB_R; mb2 += 2u) {
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
      const uint mb = mb2 + p;
      if (mb < MB_R) stq_w6d_spill<2u, MB_R>(sm + p * 8u * 128u, acc, mb, sg, fm, fn, 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
      const uint mb = mb2 + p;
      if (mb < MB_R) {
        const uint t = mb * 8u + sg;
        if (t < cnt) {
          const uint sb = (p * 8u + sg) * 128u;
          const float rsc = xsc_p[t];
          const float4 v = float4(sm[sb + lane], sm[sb + lane + 32u], sm[sb + lane + 64u], sm[sb + lane + 96u]) * 4096.0f;
          const float4 h = stq_h128_simd(v, lane) * rsc;
          ulong ob;
          if (GU && sorted_gu) {
            ob = (ulong(pass) * ulong(slot_cap) + ulong(tile_start + t)) * STQ_I + col0;
          } else {
            const uint slot = min(slot_p[t], slot_cap - 1u);
            ob = GU ? ((ulong(slot) * 2ul + pass) * STQ_I + col0)
                    : ((ulong(slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0);
          }
          out[ob + lane] = h.x * sv4.x;
          out[ob + lane + 32u] = h.y * sv4.y;
          out[ob + lane + 64u] = h.z * sv4.z;
          out[ob + lane + 96u] = h.w * sv4.w;
        }
      }
    }
    if (mb2 + 2u < MB_R) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// SMAT_RUN(MB_R) of `k_stq_{egu,edn}_smat_w6d` (Wave 6G-2 / 6K-1: 1 tile x 64 tokens per SG, GU: gate/up, else down).
// MB_R >= 4 stages x_prep in aliased sm[16 * 128] (K_STEP=32, XSTR=40, pipelined uint4 prefetch);
// MB_R <= 3 keeps zero-barrier L1 loads; MB_R >= 2 uses 2x8-row epilogue; `GU && sorted_gu` writes sorted `gu`.
template<uint N, uint OT, uint K, uint MB_R, bool GU>
__attribute__((always_inline)) static inline void stq_w6d_moe_run(
    const device uint* wp, const device half* xr, uint cnt, ushort fm, ushort fn, uint g, uint sg, ushort lane,
    threadgroup float* sm, device const float* xsc_p, device const uint* slot_p, uint slot_cap,
    device const half* svh_p, device float* out, uint pass, uint col0, uint tile_start, bool sorted_gu) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr ulong ROW_STRIDE_W = ulong(OT) * ulong(PACKED_W);
  const uint fn_off = uint(fn) * K;
  const uint r0_last = min((MB_R - 1u) * 8u + uint(fn), cnt - 1u) * K;
  const uint r1_last = min((MB_R - 1u) * 8u + uint(fn) + 1u, cnt - 1u) * K;
  simdgroup_matrix<float, 8, 8> acc[2][MB_R];
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < 2u; nb++) {
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_R; mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  if (MB_R >= 4u) {
    stq_w6d_moe_tgsm_kloop<N, OT, K, MB_R>(wp, xr - uint(fm), cnt, fm, fn, g, sg, lane, sm, acc);
  } else {
    for (uint tk = 0u; tk < K / 16u; tk++) {
      simdgroup_matrix<half, 8, 8> a[2][2];
      stq_w6d_a_frags<N, 1u>(wp, g, a);
      stq_w6d_mma_step<2u, MB_R>(xr + tk * 16u, fn_off, K, r0_last, r1_last, a, acc);
      wp += ROW_STRIDE_W;
    } // end K loop
  }
  if (MB_R >= 2u) {
    stq_w6d_moe_epilogue2<MB_R, GU>(
        sm, acc, cnt, fm, fn, sg, lane, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu);
  } else {
    const float4 sv4 = float4(
        float(svh_p[lane]), float(svh_p[lane + 32u]),
        float(svh_p[lane + 64u]), float(svh_p[lane + 96u]));
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_R; mb++) {
      const uint mc = min(8u, cnt - mb * 8u);
      stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 1.0f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint r = sg;
      if (r < mc) {
        const uint t = mb * 8u + r;
        const float rsc = xsc_p[t];
        const float4 v = float4(sm[r * 128u + lane], sm[r * 128u + lane + 32u], sm[r * 128u + lane + 64u], sm[r * 128u + lane + 96u]) * 4096.0f;
        const float4 h = stq_h128_simd(v, lane) * rsc;
        ulong ob;
        if (GU && sorted_gu) {
          ob = (ulong(pass) * ulong(slot_cap) + ulong(tile_start + t)) * STQ_I + col0;
        } else {
          const uint slot = min(slot_p[t], slot_cap - 1u);
          ob = GU ? ((ulong(slot) * 2ul + pass) * STQ_I + col0)
                  : ((ulong(slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0);
        }
        out[ob + lane] = h.x * sv4.x;
        out[ob + lane + 32u] = h.y * sv4.y;
        out[ob + lane + 64u] = h.z * sv4.z;
        out[ob + lane + 96u] = h.w * sv4.w;
      }
      if (mb + 1u < MB_R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Rate-specialized entry: SG `sg` owns output tile (blk * 8 + sg); dispatch MB_R in 1..=8 by cnt.
template<uint N, uint OT, uint K, bool GU>
__attribute__((always_inline)) static inline void stq_w6d_moe_rate(
    const device ushort* trellis_u16, ulong tr_base, const device half* xr, uint blk, uint cnt, ushort fm, ushort fn,
    uint g, uint sg, ushort lane, threadgroup float* sm, device const float* xsc_p, device const uint* slot_p,
    uint slot_cap, device const half* svh_p, device float* out, uint pass, uint col0, uint tile_start, bool sorted_gu) {
  const device uint* wp = (const device uint*)(trellis_u16 + tr_base) + ulong(blk * 8u + sg) * ulong(N >> 1u);
  switch ((cnt - 1u) >> 3u) {
    case 0u: stq_w6d_moe_run<N, OT, K, 1u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 1u: stq_w6d_moe_run<N, OT, K, 2u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 2u: stq_w6d_moe_run<N, OT, K, 3u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 3u: stq_w6d_moe_run<N, OT, K, 4u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 4u: stq_w6d_moe_run<N, OT, K, 5u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 5u: stq_w6d_moe_run<N, OT, K, 6u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    case 6u: stq_w6d_moe_run<N, OT, K, 7u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
    default: stq_w6d_moe_run<N, OT, K, 8u, GU>(wp, xr, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, out, pass, col0, tile_start, sorted_gu); break;
  }
}
"#;

fn emit_w6d_moe(s: &mut String, gate_up: bool) {
    let (name, tr, sv, em, xin, out, grid, extra_tg, n_blk) = if gate_up {
        (
            "k_stq_egu_smat_w6d",
            "trellis_gu",
            "svh_gu",
            "em_g",
            "xh_gu",
            "gu",
            "indirect ia[0..3] = (I_H128, n_tiles, 2)",
            "  const uint pass = tgp.z;\n  if (pass >= 2u) return;\n",
            "STQ_I_H128",
        )
    } else {
        (
            "k_stq_edn_smat_w6d",
            "trellis_dn",
            "svh_dn",
            "em_d",
            "xh_dn",
            "pd",
            "indirect ia[4..7] = (D_H128, n_tiles, 1)",
            "  const uint pass = 0u;\n",
            "STQ_D_H128",
        )
    };
    let (xb, svh_p) = if gate_up {
        (
            "xh_gu + (ulong(pass) * xh_rows + tile.start) * STQ_D + uint(fm)",
            "svh_gu + ulong(em.svh_off) + ulong(pass) * STQ_I + col0",
        )
    } else {
        (
            "xh_dn + ulong(tile.start) * STQ_I + uint(fm)",
            "svh_dn + ulong(em.svh_off) + col0",
        )
    };
    writeln!(
        s,
        r#"
// Wave 6D grouped-expert MMA ({name}): drop-in for the Wave 6A `_mma_h_m32_w6` kernel (same bindings, MTILE = 64).
// Finite-range FP16 MMA contract (mem_2f32b23a): finite xh and dequantized weights with |x|, |w| <= 32768; no scalar fallback.
// Grid: {grid} x 256 threads (8 SGs x 16 cols). w6 = (xh_rows, slot_cap, tile_rows, sorted_gu). TG memory: sm[16][128] FP32 = 8192 B.
kernel void {name}(
    device const ushort* {tr} [[buffer(0)]],
    device const half* {sv} [[buffer(1)]],
    device const StqExpertMeta* {em} [[buffer(2)]],
    device const half* {xin} [[buffer(3)]],
    device const float* xsc [[buffer(4)]],
    device float* {out} [[buffer(5)]],
    device const StqMoeTile* tiles [[buffer(6)]],
    device const uint* slot_list [[buffer(7)]],
    device const uint* n_tiles_buf [[buffer(8)]],
    constant uint4& w6 [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint blk = tgp.x;
{extra_tg}  if (blk >= {n_blk}) return;
  const uint xh_rows = w6.x, slot_cap = min(w6.y, STQ_W6D_MAX_SLOTS);
  StqMoeTile tile;
  const uint cnt = stq_w6d_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = {em}[tile.eid];
  const uint rate_n = uint(em.rate_n);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint col0 = blk * 128u;
  const device half* xr = {xb};
  device const float* xsc_p = xsc + ulong(pass) * xh_rows + tile.start;
  device const uint* slot_p = slot_list + tile.start;
  device const half* svh_p = {svh_p};
  alignas(16) threadgroup float sm[16 * 128];
  switch (rate_n) {{"#
    )
    .unwrap();
    let args = "xr, blk, cnt, fm, fn, g, sg, lane, sm, xsc_p, slot_p, slot_cap, svh_p, ";
    for n in STQ_RATES {
        if gate_up {
            writeln!(s, "    case {n}u: stq_w6d_moe_rate<{n}u, STQ_OT_I, STQ_D, true>(trellis_gu, em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_IT_D) * ulong(STQ_OT_I) * {n}ul) : 0ul), {args}gu, pass, col0, tile.start, w6.w != 0u); break;").unwrap();
        } else {
            writeln!(s, "    case {n}u: stq_w6d_moe_rate<{n}u, STQ_IT_D, STQ_I, false>(trellis_dn, em.trellis_u16_off, {args}pd, pass, col0, tile.start, false); break;").unwrap();
        }
    }
    s.push_str("    default: break;\n  }\n}\n");
}
