//! ADR-0003 Metal Wave 6A opt-in prefill kernels (separate `wave6a.metal` library; `stq.metal` stays byte-identical).
//!
//! - `k_stq_moe_count_w6` + `k_stq_moe_plan_w6`: zero-CPU-sync 2-pass device-memory counting sort for whole-chunk
//!   MoE prefill (`M <= 4096`, `M * TOPK <= 4096 * TOPK` slots, `NE <= 512`). Pass 1 (one TG per 256-slot block)
//!   writes each slot's stable in-block rank and the block's expert histogram. Pass 2 (one TG) turns the block
//!   histograms into exclusive per-block bases, prefix-sums expert counts and `tile_rows` (`32` default, `64` for
//!   Wave 6D MoE SMAT via `cfg.w`) tile counts, emits `StqMoeTile`s, scatters
//!   `sorted[offsets[e] + base[blk][e] + rank[s]] = s` (stable slot order per expert), and writes the indirect args.
//! - `k_stq_moe_h128_pre_{gu,dn}_w6` + `k_stq_{egu,edn}_mma_h_m32_w6`: the Wave 2 FP16 pre-rotation and zero-barrier
//!   grouped-expert MMA widened to 32-row tiles (16 FP32 accumulators per SG; same per-element K order as Wave 2).
//!   The pre-rotation kernels accept `w6.z = tile_rows` (`0` -> `32`, clamped to `32..=64`) to feed Wave 6D `MTILE = 64`.
//! - `k_stq_k6_gemm_f16_smem_w6`: `k_stq_k6_gemm_f16` with `BK = 32` TG-smem staging of A (`64 x 32`) and B
//!   (`128 x 32`), padded row stride 40 halves, aliased with the 16 KiB epilogue buffer.

use super::msl_wave6e::{MOE_WRITE_W6_SRC, WAVE6K1_W6A_SRC};
use super::*;

/// Token rows per Wave 6A grouped-expert MMA tile (`k_stq_{egu,edn}_mma_h_m32_w6`).
pub const W6_MTILE: usize = 32;
/// Widest planner / pre-rotation tile rows (`64`, used by Wave 6D MoE SMAT `k_stq_{egu,edn}_smat_w6d`).
pub const W6_MTILE_MAX: usize = 64;
/// Slots per `k_stq_moe_count_w6` threadgroup (one block).
pub const W6_BLK: usize = 256;
/// Threads of the single `k_stq_moe_plan_w6` threadgroup (`>= NE`, 16 SGs).
pub const W6_PLAN_THREADS: usize = 512;
/// Largest chunk rows of the whole-chunk MoE path (`PREFILL_M_MAX = 4096`).
pub const W6_MAX_M: usize = crate::prefill::PREFILL_M_MAX;
/// Largest supported `TOPK` / `NE` of the Wave 6A planner.
pub const W6_MAX_TOPK: usize = 10;
pub const W6_MAX_NE: usize = 512;
/// Padding rows behind the sorted FP16 MoE inputs (covers up to a 64-row tile past the last slot).
pub const W6_XH_PAD_ROWS: usize = W6_MTILE_MAX;
/// K-step and padded row stride (halves) of the TG-staged K6 GEMM.
pub const W6_K6_BK: usize = 32;
pub const W6_K6_LDS: usize = W6_K6_BK + 8;
/// Output tile of `k_stq_k6_gemm_f16_smem_w6` (same as `k_stq_k6_gemm_f16`).
pub const W6_K6_MTILE: usize = 64;
pub const W6_K6_NTILE: usize = 128;

/// Kernel entry points of the `wave6a.metal` library (beyond the `stq.metal` prefix).
pub const WAVE6A_KERNELS: [&str; 11] = [
    "k_stq_moe_count_w6",
    "k_stq_moe_plan_w6",
    "k_stq_moe_h128_pre_gu_w6",
    "k_stq_moe_h128_pre_dn_w6",
    "k_stq_moe_act_pre_dn_w6",
    "k_stq_egu_mma_h_m32_w6",
    "k_stq_edn_mma_h_m32_w6",
    "k_stq_k6_gemm_f16_smem_w6",
    "k_moe_write_w6",
    "k_rtr_bf16_h16_w6",
    "k_stq_sact_w6",
];

/// Routed slots of an `M`-row chunk at `topk` (`M * topk`).
pub fn w6_max_slots(topk: usize) -> usize {
    W6_MAX_M * topk
}

/// Exact worst-case `sum_e ceil(c_e / 32)` over `nslots` slots and `ne` experts: with `k = min(ne, nslots)`
/// non-empty experts the sum is `<= k + floor((nslots - k) / 32)`, and that bound is attained (also conservatively
/// covers wider tiles such as `tile_rows = 64`).
pub fn w6_max_tiles(ne: usize, nslots: usize) -> usize {
    let k = ne.min(nslots);
    k + (nslots - k) / W6_MTILE
}

/// Effective planner / pre-rotation tile rows (mirrors MSL `stq_w6_tile_rows`): `0` -> `32`, else clamped `32..=64`.
pub fn w6_norm_tile_rows(raw: usize) -> usize {
    if raw == 0 {
        W6_MTILE
    } else {
        raw.clamp(W6_MTILE, W6_MTILE_MAX)
    }
}

/// Exact worst-case `sum_e ceil(c_e / tile_rows)` for `tile_rows` normalized via [`w6_norm_tile_rows`].
pub fn w6_max_tiles_for(ne: usize, nslots: usize, tile_rows: usize) -> usize {
    let tr = w6_norm_tile_rows(tile_rows);
    let k = ne.min(nslots);
    k + (nslots - k) / tr
}

/// Pass-1 blocks for `nslots` slots.
pub fn w6_blocks(nslots: usize) -> usize {
    nslots.div_ceil(W6_BLK)
}

/// `meta` layout (u32): `counts[NE] | offsets[NE + 1] | tile_off[NE + 1] | n_tiles`.
pub fn w6_meta_len(ne: usize) -> usize {
    3 * ne + 3
}

/// u32 index of `n_tiles` inside `meta`.
pub fn w6_meta_ntiles(ne: usize) -> usize {
    3 * ne + 2
}

/// Bytes of the K-loop staging (`sA[64][40] + sB[128][40]` halves).
pub fn w6_k6_stage_bytes() -> usize {
    (W6_K6_MTILE + W6_K6_NTILE) * W6_K6_LDS * 2
}

/// Total TG memory of `k_stq_k6_gemm_f16_smem_w6`: staging aliased with the `32 x 128` FP32 epilogue.
pub fn w6_k6_tg_bytes() -> usize {
    w6_k6_stage_bytes().max(32 * 128 * 4)
}

/// TG memory of the MoE kernels (bytes): pass 1, pass 2, and the 32-row MMA epilogue.
pub fn w6_moe_tg_bytes(ne: usize) -> [usize; 3] {
    [W6_BLK * 2 + ne * 4, ne * 4 + 2 * 16 * 4, 32 * 128 * 4]
}

/// Reject model shapes the Wave 6A planner / kernels do not support.
pub fn w6_validate_shape(cfg: &ModelCfg) -> Result<(), String> {
    if cfg.ne == 0 || cfg.ne > W6_MAX_NE || cfg.ne > W6_PLAN_THREADS {
        return Err(format!(
            "Wave 6A: ne={} out of range 1..={W6_MAX_NE}",
            cfg.ne
        ));
    }
    if cfg.topk == 0 || cfg.topk > W6_MAX_TOPK {
        return Err(format!(
            "Wave 6A: topk={} out of range 1..={W6_MAX_TOPK}",
            cfg.topk
        ));
    }
    if cfg.d % 128 != 0 || cfg.inter % 128 != 0 {
        return Err(format!(
            "Wave 6A: d={} and inter={} must be multiples of 128",
            cfg.d, cfg.inter
        ));
    }
    Ok(())
}

/// Whole-chunk MoE scratch plan for `mo` MoE rows (`ERALLM_METAL_WAVE6_PF_MOE2048=1`).
///
/// Sequential reuse inside one layer (every dispatch is barrier-separated): the sorted FP16 gate/up inputs and then
/// the SwiGLU activations live in `pd` (dead until `k_stq_edn_mma_h_m32_w6` writes it), and the sorted FP16 down
/// inputs live in `gu` (dead after the SwiGLU). Only the planner arrays and the per-row scales are new buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6MoePlan {
    /// Row stride of the sorted FP16 inputs (`slot_cap + 32`).
    pub xh_rows: usize,
    /// Allocated routed slots (`mo * topk`).
    pub slot_cap: usize,
    pub blocks: usize,
    pub max_tiles: usize,
    /// Minimum `pd` / `gu` lengths in FP32 elements.
    pub pd_floats: usize,
    pub gu_floats: usize,
    /// Bytes of the new buffers: rank, block counts, sorted slots, tiles, meta, indirect args, scales.
    pub rank_bytes: usize,
    pub blk_bytes: usize,
    pub sorted_bytes: usize,
    pub tiles_bytes: usize,
    pub meta_bytes: usize,
    pub ia_bytes: usize,
    pub sc_bytes: usize,
}

impl W6MoePlan {
    pub fn try_new(cfg: &ModelCfg, mo: usize) -> Result<Self, String> {
        let ov = |w: &str| format!("W6MoePlan: `{w}` overflows usize at mo={mo}");
        let mul = |w: &str, a: usize, b: usize| a.checked_mul(b).ok_or_else(|| ov(w));
        let slot_cap = mul("slot_cap", mo, cfg.topk)?;
        let xh_rows = slot_cap
            .checked_add(W6_XH_PAD_ROWS)
            .ok_or_else(|| ov("xh_rows"))?;
        let (blocks, max_tiles) = (w6_blocks(slot_cap), w6_max_tiles(cfg.ne, slot_cap));
        let pd_base = mul("pd_base", mul("pd_rows", mo, cfg.pd_slots())?, cfg.d)?;
        // `pd` holds xh_gu [2][xh_rows][D] halves, then act [slot_cap][I] floats; `gu` holds gate/up, then xh_dn.
        let pd_floats = pd_base
            .max(mul("xh_gu", xh_rows, cfg.d)?)
            .max(mul("act", slot_cap, cfg.inter)?);
        let gu_min = mul(
            "gu_sk",
            mul("gu_sk_s", 32 * cfg.topk, 2 * super::STQ_EGU_GU_SK)?,
            cfg.inter,
        )?;
        let gu_base = mul("gu", mul("gu_2", slot_cap, 2)?, cfg.inter)?.max(gu_min);
        let gu_floats = gu_base.max(mul("xh_dn", xh_rows, cfg.inter)?.div_ceil(2));
        Ok(Self {
            xh_rows,
            slot_cap,
            blocks,
            max_tiles,
            pd_floats,
            gu_floats,
            rank_bytes: mul("rank_bytes", slot_cap.max(1), 4)?,
            blk_bytes: mul("blk_bytes", mul("blk_elems", blocks.max(1), cfg.ne)?, 4)?,
            sorted_bytes: mul("sorted_bytes", slot_cap.max(1), 4)?,
            tiles_bytes: mul("tiles_bytes", max_tiles.max(1), 16)?,
            meta_bytes: mul("meta_bytes", w6_meta_len(cfg.ne), 4)?,
            ia_bytes: 32,
            sc_bytes: mul("sc_bytes", xh_rows, 8)?,
        })
    }

    pub fn new(cfg: &ModelCfg, mo: usize) -> Self {
        Self::try_new(cfg, mo).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Bytes of the new Wave 6A MoE buffers (planner + scales).
    pub fn new_buf_bytes(&self) -> usize {
        self.rank_bytes
            + self.blk_bytes
            + self.sorted_bytes
            + self.tiles_bytes
            + self.meta_bytes
            + self.ia_bytes
            + self.sc_bytes
    }
}

/// MoE-local scratch bytes (`rs`, `eid`, `ew`, `gu`, `act`, `sact`, `pd`) plus the FP16 MoE input buffers, for
/// `mscr` minimum rows at `alloc_m` chunk rows: `(wave2_moe_half, wave6a)`. Wave 2 keeps `<= 256` MoE rows and its
/// own `W2Buf::MoeXh` / `MoeSc`; Wave 6A sizes the whole chunk, keeps `act` at the Wave 2 rows (the SwiGLU output
/// lives in `pd`), and drops the Wave 2 MoE input buffers.
pub fn w6_moe_scratch_bytes(cfg: &ModelCfg, alloc_m: usize, mscr: usize) -> (u64, u64) {
    let (topk, inter, d) = (cfg.topk, cfg.inter, cfg.d);
    let rsh = cfg.rsh();
    let mo2 = mscr.max(alloc_m.min(STQ_PF_MAX_M));
    let mo6 = mscr.max(alloc_m);
    let gu2 = (mo2 * topk * 2 * inter).max(32 * topk * 2 * super::STQ_EGU_GU_SK * inter);
    let common = |mo: usize| mo * (rsh + 2 * topk + cfg.sh_inter);
    let xh_rows2 = STQ_PF_MAX_M * topk + 16;
    let w2_xh = (2 * xh_rows2 * d).max(xh_rows2 * inter) * 2 + 2 * xh_rows2 * 4;
    let w2 = 4 * (common(mo2) + gu2 + mo2 * topk * inter + mo2 * cfg.pd_slots() * d) + w2_xh;
    let p = W6MoePlan::new(cfg, mo6);
    let w6 = 4 * (common(mo6) + p.gu_floats + mo2 * topk * inter + p.pd_floats) + p.new_buf_bytes();
    (w2 as u64, w6 as u64)
}

/// Standalone `wave6a.metal`: the baseline `stq.metal` source (helpers) followed by the Wave 6A kernels.
pub fn wave6a_library_src(cfg: &ModelCfg) -> String {
    w6_validate_shape(cfg).unwrap_or_else(|e| panic!("wave6a_library_src: {e}"));
    let mut s = stq_msl_for(cfg);
    emit_w6_header(&mut s, cfg);
    emit_w6_plan(&mut s);
    emit_w6_pre(&mut s);
    emit_w6_mma_loop(&mut s);
    emit_w6_mma(&mut s, true);
    emit_w6_mma(&mut s, false);
    s.push_str(K6_W6_SRC);
    s.push_str(MOE_WRITE_W6_SRC);
    s.push_str(WAVE6K1_W6A_SRC);
    s
}

fn emit_w6_header(s: &mut String, cfg: &ModelCfg) {
    let slots = w6_max_slots(cfg.topk);
    writeln!(
        s,
        r#"// ---- ADR-0003 Wave 6A (opt-in, EVORUN_METAL_WAVE6_PF_MOE2048 / EVORUN_METAL_WAVE6_DENSE_SMEM) ----
constant constexpr uint STQ_W6_MTILE = {W6_MTILE}u;
constant constexpr uint STQ_W6_MTILE_MAX = {W6_MTILE_MAX}u;
constant constexpr uint STQ_W6_BLK = {W6_BLK}u;
constant constexpr uint STQ_W6_PLAN_THREADS = {W6_PLAN_THREADS}u;
constant constexpr uint STQ_W6_MAX_M = {W6_MAX_M}u;
constant constexpr uint STQ_W6_MAX_SLOTS = {slots}u;
constant constexpr uint STQ_W6_MAX_TILES = {tiles}u;
constant constexpr uint STQ_W6_NTILES_IDX = {ntiles_idx}u;
constant constexpr ushort STQ_W6_NO_EXPERT = 0xFFFFu;

// Effective planner / pre-rotation tile rows: 0 -> 32 (Wave 6A default), else clamped to [32, 64].
__attribute__((always_inline)) static inline uint stq_w6_tile_rows(uint raw) {{
  return (raw == 0u) ? STQ_W6_MTILE : clamp(raw, STQ_W6_MTILE, STQ_W6_MTILE_MAX);
}}

// Slots of a chunk: min(M * TOPK, STQ_W6_MAX_SLOTS, slot_cap) (slot_cap = allocated scratch slots).
__attribute__((always_inline)) static inline uint stq_w6_nslots(uint m, uint slot_cap) {{
  return min(min(min(m, STQ_W6_MAX_M) * STQ_TOPK, STQ_W6_MAX_SLOTS), slot_cap);
}}

// Validated Wave 6A tile header (returns 0 when the TG has no work): 1 <= count <= 32, start < slot_cap.
__attribute__((always_inline)) static inline uint stq_w6_tile_cnt(
    device const StqMoeTile* tiles, device const uint* n_tiles_buf, uint ti, uint slot_cap, thread StqMoeTile& tile) {{
  const uint n_tiles = min(n_tiles_buf[0], STQ_W6_MAX_TILES);
  if (ti >= n_tiles) return 0u;
  tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > STQ_W6_MTILE || tile.start >= slot_cap) return 0u;
  return min(tile.count, slot_cap - tile.start);
}}

// Validated tile header for variable tile width `max_tile` in [STQ_W6_MTILE, STQ_W6_MTILE_MAX] (pre-rotation).
__attribute__((always_inline)) static inline uint stq_w6_tile_cnt(
    device const StqMoeTile* tiles, device const uint* n_tiles_buf, uint ti, uint slot_cap,
    uint max_tile, thread StqMoeTile& tile) {{
  const uint n_tiles = min(n_tiles_buf[0], STQ_W6_MAX_TILES);
  if (ti >= n_tiles) return 0u;
  tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > max_tile || tile.start >= slot_cap) return 0u;
  return min(tile.count, slot_cap - tile.start);
}}
"#,
        tiles = w6_max_tiles(cfg.ne, slots),
        ntiles_idx = w6_meta_ntiles(cfg.ne),
    )
    .unwrap();
}

fn emit_w6_plan(s: &mut String) {
    s.push_str(
        r#"// Wave 6A pass 1: per-block expert histogram + stable in-block rank. Out-of-range eids (>= ne) are dropped.
// cfg = (M_act, num_experts, slot_cap, 0). Grid: (ceil(nslots / 256), 1, 1) x 256 threads.
// rank[s] = #{j < s in the block : eid[j] == eid[s]}; blk_cnt[blk][e] = #{s in the block : eid[s] == e}.
kernel void k_stq_moe_count_w6(
    device const uint* eid [[buffer(0)]],
    device uint* rank [[buffer(1)]],
    device uint* blk_cnt [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup ushort s_e[STQ_W6_BLK];
  threadgroup uint s_h[STQ_NUM_EXPERTS];
  const uint nslots = stq_w6_nslots(cfg.x, cfg.z);
  const uint ne = min(cfg.y, STQ_NUM_EXPERTS);
  const uint s0 = blk * STQ_W6_BLK;
  if (s0 >= nslots) return;
  const uint n = min(STQ_W6_BLK, nslots - s0);
  for (uint e = tid; e < STQ_NUM_EXPERTS; e += STQ_W6_BLK) s_h[e] = 0u;
  const uint s = s0 + tid;
  ushort e = STQ_W6_NO_EXPERT;
  if (tid < n) {
    const uint v = eid[s];
    if (v < ne) e = ushort(v);
  }
  s_e[tid] = e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e != STQ_W6_NO_EXPERT) {
    uint r = 0u, tot = 0u;
    for (uint j = 0u; j < n; j++) {
      const uint same = (s_e[j] == e) ? 1u : 0u;
      tot += same;
      r += (j < tid) ? same : 0u;
    }
    rank[s] = r;
    if (r + 1u == tot) s_h[e] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint x = tid; x < STQ_NUM_EXPERTS; x += STQ_W6_BLK) blk_cnt[ulong(blk) * STQ_NUM_EXPERTS + x] = s_h[x];
}

// Wave 6A pass 2 (1 TG x 512 threads, thread e = expert e): blk_cnt[blk][e] -> exclusive per-block base (in place),
// counts / offsets / tile_rows (`cfg.w`: 0 or 32 -> 32, 64 -> 64) tile prefix sums, StqMoeTile emission, stable
// scatter, and indirect args. cfg = (M_act, num_experts, slot_cap, tile_rows).
// meta = counts[NE] | offsets[NE + 1] | tile_off[NE + 1] | n_tiles.
// ia = (I_H128, n_tiles, 2, 0) for gate/up, then (D_H128, n_tiles, 1, 0) for pre-rotation + down (zeros if empty).
kernel void k_stq_moe_plan_w6(
    device const uint* eid [[buffer(0)]],
    device const uint* rank [[buffer(1)]],
    device uint* blk_cnt [[buffer(2)]],
    device uint* sorted [[buffer(3)]],
    device StqMoeTile* tiles [[buffer(4)]],
    device uint* meta [[buffer(5)]],
    device uint* ia [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint s_off[STQ_NUM_EXPERTS];
  threadgroup uint sg_c[STQ_W6_PLAN_THREADS / 32u];
  threadgroup uint sg_t[STQ_W6_PLAN_THREADS / 32u];
  const uint nslots = stq_w6_nslots(cfg.x, cfg.z);
  const uint ne = min(cfg.y, STQ_NUM_EXPERTS);
  const uint tile_rows = stq_w6_tile_rows(cfg.w);
  const uint nblk = (nslots + STQ_W6_BLK - 1u) / STQ_W6_BLK;
  uint c = 0u;
  if (tid < ne) {
    for (uint b = 0u; b < nblk; b++) {
      const ulong i = ulong(b) * STQ_NUM_EXPERTS + tid;
      const uint v = blk_cnt[i];
      blk_cnt[i] = c;
      c += v;
    }
  }
  const uint nt = (c + tile_rows - 1u) / tile_rows;
  const uint c_lx = simd_prefix_exclusive_sum(c);
  const uint t_lx = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) {
    sg_c[sg] = c_lx + c;
    sg_t[sg] = t_lx + nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c_off = 0u, t_off = 0u, c_all = 0u, t_all = 0u;
  for (uint k = 0u; k < STQ_W6_PLAN_THREADS / 32u; k++) {
    c_off += (k < sg) ? sg_c[k] : 0u;
    t_off += (k < sg) ? sg_t[k] : 0u;
    c_all += sg_c[k];
    t_all += sg_t[k];
  }
  const uint off = c_off + c_lx, toff = t_off + t_lx;
  if (tid < STQ_NUM_EXPERTS) {
    s_off[tid] = off;
    meta[tid] = c;
    meta[STQ_NUM_EXPERTS + tid] = off;
    meta[2u * STQ_NUM_EXPERTS + 1u + tid] = toff;
  }
  for (uint j = 0u; j < nt; j++) {
    const uint ti = toff + j;
    if (ti < STQ_W6_MAX_TILES) {
      tiles[ti] = { tid, off + j * tile_rows, min(tile_rows, c - j * tile_rows), 0u };
    }
  }
  // Block bases (device, written by thread e) and expert offsets (TG) are read by every thread below.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint s = tid; s < nslots; s += STQ_W6_PLAN_THREADS) {
    const uint e = eid[s];
    if (e < ne) {
      const uint dst = s_off[e] + blk_cnt[ulong(s / STQ_W6_BLK) * STQ_NUM_EXPERTS + e] + rank[s];
      if (dst < nslots) sorted[dst] = s;
    }
  }
  if (tid == 0u) {
    const uint n = min(t_all, STQ_W6_MAX_TILES);
    meta[2u * STQ_NUM_EXPERTS] = c_all;
    meta[3u * STQ_NUM_EXPERTS + 1u] = t_all;
    meta[STQ_W6_NTILES_IDX] = n;
    ia[0] = (n == 0u) ? 0u : STQ_I_H128;
    ia[1] = n;
    ia[2] = (n == 0u) ? 0u : 2u;
    ia[3] = 0u;
    ia[4] = (n == 0u) ? 0u : STQ_D_H128;
    ia[5] = n;
    ia[6] = (n == 0u) ? 0u : 1u;
    ia[7] = 0u;
  }
}

"#,
    );
}

fn emit_w6_pre(s: &mut String) {
    s.push_str(
        r#"// Wave 6A sorted gate/up pre-rotation (Wave 2 math, 32/64-slot tiles): xh[pass][p][D], p = tile.start + r.
// w6 = (xh_rows, slot_cap, tile_rows, 0). Grid: indirect (D_H128, n_tiles, 1) x 128 threads; TG x strides r < cnt.
kernel void k_stq_moe_h128_pre_gu_w6(
    device const half* suh_gu [[buffer(0)]],
    device const StqExpertMeta* em_g [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device half* xh [[buffer(3)]],
    device float* xsc [[buffer(4)]],
    device const StqMoeTile* tiles [[buffer(5)]],
    device const uint* slot_list [[buffer(6)]],
    device const uint* n_tiles_buf [[buffer(7)]],
    constant uint4& w6 [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint xh_rows = w6.x, slot_cap = min(w6.y, STQ_W6_MAX_SLOTS), max_tile = stq_w6_tile_rows(w6.z);
  StqMoeTile tile;
  const uint cnt = stq_w6_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, max_tile, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = em_g[tile.eid];
  threadgroup float red[4];
  for (uint r = tgp.x; r < cnt; r += tgn.x) {
    const uint p = tile.start + r;
    const uint slot = min(slot_list[p], slot_cap - 1u);
    const device float4* x4 = (const device float4*)(x + ulong(slot / STQ_TOPK) * STQ_D);
    for (uint pass = 0u; pass < 2u; pass++) {
      const device half4* su4 = (const device half4*)(suh_gu + ulong(em.suh_off) + ulong(pass) * STQ_D);
      device half4* o4 = (device half4*)(xh + (ulong(pass) * xh_rows + p) * STQ_D);
      const float sc = stq_w2_row_pre<STQ_D_H128>(x4, su4, o4, red, sg, lane);
      if (sg == 0u && lane == 0u) xsc[ulong(pass) * xh_rows + p] = sc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Wave 6A sorted down_proj pre-rotation: xh[p][I] = half(H128(act[slot] * suh_dn / sc)). Grid as `_pre_gu_w6`.
kernel void k_stq_moe_h128_pre_dn_w6(
    device const half* suh_dn [[buffer(0)]],
    device const StqExpertMeta* em_d [[buffer(1)]],
    device const float* act [[buffer(2)]],
    device half* xh [[buffer(3)]],
    device float* xsc [[buffer(4)]],
    device const StqMoeTile* tiles [[buffer(5)]],
    device const uint* slot_list [[buffer(6)]],
    device const uint* n_tiles_buf [[buffer(7)]],
    constant uint4& w6 [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint slot_cap = min(w6.y, STQ_W6_MAX_SLOTS), max_tile = stq_w6_tile_rows(w6.z);
  StqMoeTile tile;
  const uint cnt = stq_w6_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, max_tile, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = em_d[tile.eid];
  threadgroup float red[4];
  const device half4* su4 = (const device half4*)(suh_dn + ulong(em.suh_off));
  for (uint r = tgp.x; r < cnt; r += tgn.x) {
    const uint p = tile.start + r;
    const uint slot = min(slot_list[p], slot_cap - 1u);
    const device float4* x4 = (const device float4*)(act + ulong(slot) * STQ_I);
    device half4* o4 = (device half4*)(xh + ulong(p) * STQ_I);
    const float sc = stq_w2_row_pre<STQ_I_H128>(x4, su4, o4, red, sg, lane);
    if (sg == 0u && lane == 0u) xsc[p] = sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#,
    );
}

fn emit_w6_mma_loop(s: &mut String) {
    s.push_str(
        r#"// Wave 6A zero-barrier grouped-expert K-loop over 32-row tiles: SG `sg` owns output tiles (blk * 8 + 2 * sg + ct).
// acc[ct * 8 + hf * 4 + tb]: hf = 8-row half of the 16-col weight tile, tb = 8-token block (ntb = ceil(cnt / 8)).
// Each accumulator sees the same a00*b0 + a01*b1 K order as Wave 2 `stq_w2_moe_mma`. A partial 8-token block
// (cnt % 8 != 0) loads only its rows r < cnt (b(k, tok) at thread element (fm, fn) / (fm, fn + 1)); rows >= cnt
// stay 0.0h and are never read (they belong to the next expert's tile or the pad rows).
template<uint N, uint OT, uint K>
__attribute__((always_inline)) static inline void stq_w6_moe_mma(
    const device ushort* trellis_u16, ulong tr_base, const device half* xb,
    uint blk, uint sg, uint g, uint cnt, ushort fm, ushort fn, thread simdgroup_matrix<float, 8, 8>* acc) {
  const uint ntb = (cnt + 7u) >> 3u;
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  const device uint* wp = (const device uint*)(trellis_u16 + tr_base) + (blk * 8u + sg * 2u) * PACKED_W;
  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 2u; u++) {
      const uint kk = k0 + u * 16u;
      simdgroup_matrix<half, 8, 8> b[8];
      #pragma clang loop unroll(full)
      for (uint tb = 0u; tb < 4u; tb++) {
        b[tb * 2u] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        b[tb * 2u + 1u] = b[tb * 2u];
        if (tb * 8u + 8u <= cnt) {
          simdgroup_load(b[tb * 2u], xb + tb * 8u * K + kk, K, ulong2(0, 0), true);
          simdgroup_load(b[tb * 2u + 1u], xb + tb * 8u * K + kk + 8u, K, ulong2(0, 0), true);
        } else if (tb < ntb) {
          const uint t0 = tb * 8u + uint(fn);
          const device half* xr = xb + kk + uint(fm);
          if (t0 < cnt) {
            b[tb * 2u].thread_elements()[0] = xr[t0 * K];
            b[tb * 2u + 1u].thread_elements()[0] = xr[t0 * K + 8u];
          }
          if (t0 + 1u < cnt) {
            b[tb * 2u].thread_elements()[1] = xr[(t0 + 1u) * K];
            b[tb * 2u + 1u].thread_elements()[1] = xr[(t0 + 1u) * K + 8u];
          }
        }
      }
      #pragma clang loop unroll(full)
      for (uint ct = 0u; ct < 2u; ct++) {
        half2 p0, p1, p2, p3;
        stq_smat_tile_n<N>(wp + ct * PACKED_W, g, p0, p1, p2, p3);
        simdgroup_matrix<half, 8, 8> a00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        simdgroup_matrix<half, 8, 8> a01 = a00, a10 = a00, a11 = a00;
        a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;
        a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;
        a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;
        a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 4u; tb++) {
          if (tb < ntb) {
            const uint lo = ct * 8u + tb, hi = ct * 8u + 4u + tb;
            simdgroup_multiply_accumulate(acc[lo], a00, b[tb * 2u], acc[lo]);
            simdgroup_multiply_accumulate(acc[lo], a01, b[tb * 2u + 1u], acc[lo]);
            simdgroup_multiply_accumulate(acc[hi], a10, b[tb * 2u], acc[hi]);
            simdgroup_multiply_accumulate(acc[hi], a11, b[tb * 2u + 1u], acc[hi]);
          }
        }
      }
      wp += ROW_STRIDE_W;
    }
  }
}

// Spill the 16 accumulators of SG `sg` into token-major TG smem [32][128] (one barrier, after the K-loop).
__attribute__((always_inline)) static inline void stq_w6_moe_spill(
    threadgroup float* sm, thread simdgroup_matrix<float, 8, 8>* acc, uint sg, ushort fm, ushort fn, uint ntb) {
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; i++) {
    const uint ct = i >> 3u, hf = (i >> 2u) & 1u, tb = i & 3u;
    if (tb < ntb) stq_w2_acc_st(sm, acc[i], tb * 8u, sg * 32u + ct * 16u + hf * 8u + uint(fm), fn);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

"#,
    );
}

fn emit_w6_mma(s: &mut String, gate_up: bool) {
    let (name, tr, sv, em, xin, out, grid, extra_tg, n_blk) = if gate_up {
        (
            "k_stq_egu_mma_h_m32_w6",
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
            "k_stq_edn_mma_h_m32_w6",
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
    writeln!(
        s,
        r#"// Wave 6A 32-row grouped-expert MMA ({name}). Grid: {grid} x 128 threads (4 SGs x 32 cols).
// w6 = (xh_rows, slot_cap, 0, 0). TG memory: sm[32][128] FP32 = 16 KiB.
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
  const uint xh_rows = w6.x, slot_cap = min(w6.y, STQ_W6_MAX_SLOTS);
  StqMoeTile tile;
  const uint cnt = stq_w6_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = {em}[tile.eid];
  const uint rate_n = uint(em.rate_n);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint ntb = (cnt + 7u) >> 3u;
  simdgroup_matrix<float, 8, 8> acc[16];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"#
    )
    .unwrap();
    if gate_up {
        s.push_str(
            "  const device half* xb = xh_gu + (ulong(pass) * xh_rows + tile.start) * STQ_D;\n  switch (rate_n) {\n",
        );
        for n in STQ_RATES {
            writeln!(s, "    case {n}u: stq_w6_moe_mma<{n}u, STQ_OT_I, STQ_D>(trellis_gu, em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_IT_D) * ulong(STQ_OT_I) * {n}ul) : 0ul), xb, blk, sg, g, cnt, fm, fn, acc); break;").unwrap();
        }
    } else {
        s.push_str(
            "  const device half* xb = xh_dn + ulong(tile.start) * STQ_I;\n  switch (rate_n) {\n",
        );
        for n in STQ_RATES {
            writeln!(s, "    case {n}u: stq_w6_moe_mma<{n}u, STQ_IT_D, STQ_I>(trellis_dn, em.trellis_u16_off, xb, blk, sg, g, cnt, fm, fn, acc); break;").unwrap();
        }
    }
    let (svh_p, ob) = if gate_up {
        (
            "svh_gu + em.svh_off + pass * STQ_I + col0",
            "(ulong(slot) * 2ul + pass) * STQ_I + col0",
        )
    } else {
        (
            "svh_dn + em.svh_off + col0",
            "(ulong(slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0",
        )
    };
    writeln!(
        s,
        r#"    default: break;
  }}
  threadgroup float sm[32 * 128];
  stq_w6_moe_spill(sm, acc, sg, fm, fn, ntb);
  const uint col0 = blk * 128u;
  const device half* svh_p = {svh_p};
  for (uint t = sg; t < cnt; t += 4u) {{
    const float rsc = xsc[pass * xh_rows + tile.start + t];
    const float4 v = float4(sm[t * 128u + lane], sm[t * 128u + lane + 32u], sm[t * 128u + lane + 64u], sm[t * 128u + lane + 96u]) * 4096.0f;
    const float4 h = stq_h128_simd(v, lane) * rsc;
    const uint slot = min(slot_list[tile.start + t], slot_cap - 1u);
    const ulong ob = {ob};
    {out}[ob + lane] = h.x * float(svh_p[lane]);
    {out}[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
    {out}[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
    {out}[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
  }}
}}
"#
    )
    .unwrap();
}

const K6_W6_SRC: &str = r#"// Wave 6A TG-staged unpack-once K6 GEMM: same bindings, grid, and epilogue as `k_stq_k6_gemm_f16`.
// Per BK = 32 step the TG stages A = xh[m0 .. m0 + 64][k0 .. k0 + 32] (rows >= M zero-filled) and
// B = w[col0 .. col0 + 128][k0 .. k0 + 32] into padded smem (row stride 40 halves, conflict-free 8x8 loads), then
// runs the baseline 8-wide K MMA order. Staging (15 KiB) aliases the 32 x 128 FP32 epilogue (16 KiB total).
// dims = (K, M, y_stride, n_cols) with K % 128 == 0, n_cols % 128 == 0; opts = (y_col_off + n0, n0, 0, 0).
constant constexpr uint STQ_W6_K6_LDS = 40u;
kernel void k_stq_k6_gemm_f16_smem_w6(
    device const half* w [[buffer(0)]],
    device const half* xh [[buffer(1)]],
    device const float* xsc [[buffer(2)]],
    device const half* svh [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& opts [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint K = dims.x, M = dims.y, y_stride = dims.z, n_cols = dims.w;
  const uint col0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (col0 >= n_cols || m0 >= M) return;
  const uint ti = sg >> 2u, oj = sg & 3u;
  threadgroup float sm[32 * 128];
  threadgroup half* sa = (threadgroup half*)sm;
  threadgroup half* sb = sa + 64u * STQ_W6_K6_LDS;
  const uint lr = tid >> 2u, lc = (tid & 3u) * 8u;
  const bool a_ok = (m0 + lr) < M;
  const device half* ga = xh + ulong(m0 + lr) * K + lc;
  const device half* gb0 = w + ulong(col0 + lr) * K + lc;
  const device half* gb1 = w + ulong(col0 + 64u + lr) * K + lc;
  threadgroup uint4* da = (threadgroup uint4*)(sa + lr * STQ_W6_K6_LDS + lc);
  threadgroup uint4* db0 = (threadgroup uint4*)(sb + lr * STQ_W6_K6_LDS + lc);
  threadgroup uint4* db1 = (threadgroup uint4*)(sb + (64u + lr) * STQ_W6_K6_LDS + lc);
  const threadgroup half* ra = sa + ti * 32u * STQ_W6_K6_LDS;
  const threadgroup half* rb = sb + oj * 32u * STQ_W6_K6_LDS;
  simdgroup_matrix<float, 8, 8> c[16];
  #pragma clang loop unroll(full)
  for (uint q = 0u; q < 16u; q++) c[q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    const uint4 va = a_ok ? *((const device uint4*)(ga + k0)) : uint4(0u);
    const uint4 vb0 = *((const device uint4*)(gb0 + k0));
    const uint4 vb1 = *((const device uint4*)(gb1 + k0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *da = va;
    *db0 = vb0;
    *db1 = vb1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_matrix<half, 8, 8> a[4], b[4];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; i++) {
        simdgroup_load(a[i], ra + i * 8u * STQ_W6_K6_LDS + kk, STQ_W6_K6_LDS);
        simdgroup_load(b[i], rb + i * 8u * STQ_W6_K6_LDS + kk, STQ_W6_K6_LDS, ulong2(0, 0), true);
      }
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; i++) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; j++) {
          simdgroup_multiply_accumulate(c[i * 4u + j], a[i], b[j], c[i * 4u + j]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device half* sv = svh + opts.y + col0;
  for (uint pass = 0u; pass < 2u; pass++) {
    if (ti == pass) {
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 16u; q++) {
        simdgroup_store(c[q], sm + (q >> 2u) * 8u * 128u + oj * 32u + (q & 3u) * 8u, 128);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0u; rr < 4u; rr++) {
      const uint r = sg * 4u + rr;
      const uint t = m0 + pass * 32u + r;
      if (t < M) {
        const float4 v = float4(sm[r * 128u + lane], sm[r * 128u + lane + 32u], sm[r * 128u + lane + 64u], sm[r * 128u + lane + 96u]) * 4096.0f;
        const float4 h = stq_h128_simd(v, lane) * xsc[t];
        const ulong ob = ulong(t) * ulong(y_stride) + ulong(opts.x) + ulong(col0);
        y[ob + lane] = h.x * float(sv[lane]);
        y[ob + lane + 32u] = h.y * float(sv[lane + 32u]);
        y[ob + lane + 64u] = h.z * float(sv[lane + 64u]);
        y[ob + lane + 96u] = h.w * float(sv[lane + 96u]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#;
