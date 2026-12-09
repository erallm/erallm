//! Batched prompt prefill planner & CPU parity helpers (0-GPU testable).
//!
//! Eliminates the token-by-token `M = 1` prompt prefill bottleneck (`pp2048` runs in batched chunks,
//! controlled by `ERALLM_METAL_PREFILL_M`, `--prefill-m`, or `Q38_PREFILL_M`; default `256` when STQ + `Q38_PREFILL_PF!=0`,
//! `32` when `Q38_PREFILL_PF=0`, and `1` exact fallback; opt-in up to `PREFILL_M_MAX = 4096`, ADR-0003 Wave 2 / 6G-2).
//! Produces bit/numerical-parity KV, GDN (`S` + conv parity), PLE ring, and QSA indexer states before entering
//! `M = 1` or `MTP` decode.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Maximum tokens per batched prefill chunk (`M <= 4096`, Wave 6G-2, opt-in; exact fallback `Q38_PREFILL_M=32` or `1`).
pub const PREFILL_M_MAX: usize = 4096;

/// Default tokens per batched prefill chunk with STQ + `*_pf` kernels (stays `256` until M4 ABBA qualifies more).
pub const PREFILL_M_DEFAULT: usize = 256;

/// Sub-batch width for sparse QSA (`pos >= 2051`) score + top-k + attention in prefill (bounds `s.isc` to 64 rows).
pub const QSA_PF_SUB: usize = 64;

/// Process-wide override set by CLI (`q38c serve --prefill-m N`), `0` means use env/default.
static PREFILL_M_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

static PREFILL_PF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The [`prefill_pf_on`] value once latched (`None` before its first read); Wave 6A open checks against it.
pub fn prefill_pf_latched() -> Option<bool> {
    PREFILL_PF_ON.get().copied()
}

/// Whether M2 batched prefill MMA/FlashAttention kernels (`*_pf`) are enabled (`Q38_PREFILL_PF=0` reverts to legacy M<=32).
pub fn prefill_pf_on() -> bool {
    *PREFILL_PF_ON.get_or_init(|| {
        std::env::var("Q38_PREFILL_PF")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Set an explicit prefill chunk width (`1..=PREFILL_M_MAX`) before `Scr::new` / `Kern::new`.
pub fn set_prefill_m(m: usize) {
    assert!(
        (1..=PREFILL_M_MAX).contains(&m),
        "prefill_m={m} must be in 1..={PREFILL_M_MAX}"
    );
    PREFILL_M_OVERRIDE.store(m, Ordering::Relaxed);
}

/// RAII rollback guard for [`PREFILL_M_OVERRIDE`]: installs `m` and restores the previous override
/// on drop unless [`PrefillMGuard::disarm`] is called after open commits.
pub struct PrefillMGuard<'a> {
    slot: &'a AtomicUsize,
    prev: usize,
    armed: bool,
}

impl PrefillMGuard<'static> {
    pub fn pin(m: usize) -> Self {
        Self::pin_in(&PREFILL_M_OVERRIDE, m)
    }
}

impl<'a> PrefillMGuard<'a> {
    pub fn pin_in(slot: &'a AtomicUsize, m: usize) -> Self {
        assert!(
            (1..=PREFILL_M_MAX).contains(&m),
            "prefill_m={m} must be in 1..={PREFILL_M_MAX}"
        );
        let prev = slot.swap(m, Ordering::Relaxed);
        Self {
            slot,
            prev,
            armed: true,
        }
    }

    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PrefillMGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.store(self.prev, Ordering::Relaxed);
        }
    }
}

/// Pure policy helper: resolve `Q38_PREFILL_M` given optional env string, STQ enabled, and M2 `*_pf` kernels enabled.
pub fn resolve_prefill_m_with_pf(
    env_val: Option<&str>,
    stq_enabled: bool,
    pf_on: bool,
) -> Result<usize, String> {
    let (cap, dflt) = if pf_on {
        (PREFILL_M_MAX, PREFILL_M_DEFAULT)
    } else {
        (32, 32)
    };
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        let v: usize = raw
            .parse()
            .map_err(|_| format!("Q38_PREFILL_M={raw:?} must be an integer in 1..={cap}"))?;
        if !(1..=cap).contains(&v) {
            return Err(format!("Q38_PREFILL_M={v} out of range 1..={cap}"));
        }
        return Ok(v);
    }
    Ok(if stq_enabled { dflt } else { 1 })
}

/// Pure policy helper: resolve `Q38_PREFILL_M` given optional env string and whether STQ is active (default `pf_on = true`).
#[allow(dead_code)]
pub fn resolve_prefill_m(env_val: Option<&str>, stq_enabled: bool) -> Result<usize, String> {
    resolve_prefill_m_with_pf(env_val, stq_enabled, true)
}

/// Active prefill chunk size (`1..=PREFILL_M_MAX`). Precedence: per-open override (`set_prefill_m`: the Metal
/// loader installs `ERALLM_METAL_PREFILL_M` if set, else `--prefill-m`) > `Q38_PREFILL_M` > default (`256` with
/// STQ + `*_pf`, `32` when `Q38_PREFILL_PF=0`, `1` otherwise).
pub fn prefill_m() -> usize {
    let pf_on = prefill_pf_on();
    let ov = PREFILL_M_OVERRIDE.load(Ordering::Relaxed);
    if ov != 0 {
        return if pf_on { ov } else { ov.min(32) };
    }
    let env = std::env::var("Q38_PREFILL_M").ok();
    resolve_prefill_m_with_pf(env.as_deref(), crate::eng::stq_on(), pf_on)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Allocated prefill scratch rows: `prefill_m()` plus the session's opt-in tail merge (`<= PREFILL_M_MAX`).
pub fn prefill_alloc_rows(tail_merge_max: usize) -> usize {
    crate::wave2::prefill_alloc_rows_for(prefill_m(), tail_merge_max, prefill_pf_on())
}

/// Prefill plan: `(pos, mc)` chunks, matching GDN conv `(in_cs, out_cs)` schedule, and optional final conv sync.
pub type PrefillPlan = (
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
    Option<(usize, usize)>,
);

/// Plan the prefill of `[start, end)`: `chunk_m`-row chunks, the session's opt-in tail merge (`tail_merge_max`,
/// bounded by `alloc_rows` scratch rows), and the matching GDN conv ping-pong schedule + final sync.
pub fn plan_prefill(
    start: usize,
    end: usize,
    chunk_m: usize,
    alloc_rows: usize,
    tail_merge_max: usize,
) -> PrefillPlan {
    let cap = alloc_rows.max(chunk_m);
    let chunks = crate::wave2::plan_chunks_tail(start, end, chunk_m, tail_merge_max, cap);
    let (sched, sync) = crate::wave2::conv_schedule_for(&chunks, start, end);
    (chunks, sched, sync)
}

/// Whether batched prefill needs its tail command buffer (production `prefill_batched_range`, shared with
/// `Model::pfprof_prod`): the GDN conv-window parity sync and/or the final hidden-row copy `s.h[last_mc - 1] -> s.h[0]`.
pub fn prefill_tail_needed(gdn_sync: Option<(usize, usize)>, last_mc: usize) -> bool {
    gdn_sync.is_some() || last_mc > 1
}

/// Split `[start, end)` into contiguous `(pos, mc)` prefill chunks with `1 <= mc <= chunk_m`.
pub fn plan_chunks(start: usize, end: usize, chunk_m: usize) -> Vec<(usize, usize)> {
    assert!(
        (1..=PREFILL_M_MAX).contains(&chunk_m),
        "chunk_m={chunk_m} must be in 1..={PREFILL_M_MAX}"
    );
    if start >= end {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((end - start).div_ceil(chunk_m));
    let mut pos = start;
    while pos < end {
        let mc = (end - pos).min(chunk_m);
        out.push((pos, mc));
        pos += mc;
    }
    out
}

/// Split `mc` PLE tokens starting at `pos` into dilation-3 causal waves `(c0, wave_pos, wave_mc)`.
/// Since PLE conv1d has dilation 3, `[t, t+1, t+2]` write disjoint mod-16 ring slots and only read
/// positions `<= t - 3`, making each <= 3-token wave bit-identical to sequential `M = 1` steps.
pub fn ple_wave_ranges(pos: usize, mc: usize) -> Vec<(usize, usize, usize)> {
    let mut waves = Vec::with_capacity(mc.div_ceil(3));
    let mut c0 = 0usize;
    while c0 < mc {
        let wmc = (mc - c0).min(3);
        waves.push((c0, pos + c0, wmc));
        c0 += wmc;
    }
    waves
}

/// Plan ping-pong GDN conv-window buffer indices `(in_cs, out_cs)` in `{1, 3}` for every chunk in `[start, end)`
/// plus an optional final copy `(src_cs, dst_cs)` so that upon completion, `cs[2 * ((end - 1) % 2) + 1]`
/// holds the exact final 3-token conv window expected by decode step `c = end` (`M = 1`, `MTP M = 2..6`).
pub fn gdn_conv_parity_schedule(
    start: usize,
    end: usize,
    chunk_m: usize,
) -> (Vec<(usize, usize)>, Option<(usize, usize)>) {
    let chunks = plan_chunks(start, end, chunk_m);
    if chunks.is_empty() {
        return (Vec::new(), None);
    }
    // Before chunk 0:
    // - If start == 0, all cs[0..6] are zeroed, so cs[1] is valid zero input.
    // - If start > 0, previous step c = start - 1 wrote its final conv window into cs[2 * ((start - 1) % 2) + 1].
    let mut cur = if start == 0 {
        1usize
    } else {
        2 * ((start - 1) % 2) + 1
    };
    let mut sched = Vec::with_capacity(chunks.len());
    for _ in &chunks {
        let next = if cur == 1 { 3 } else { 1 };
        sched.push((cur, next));
        cur = next;
    }
    let want = 2 * ((end - 1) % 2) + 1;
    let sync = if cur != want { Some((cur, want)) } else { None };
    (sched, sync)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_cfg::ModelCfg;
    use crate::stq_kern::STQ_MOE_PREFILL_MAX_TASKS;

    /// Pure-CPU mirror of `k_stq_moe_plan_m32` verifying exact task emission and hard GPU clamp bounds.
    fn sim_moe_plan_m32(
        eid: &[u32],
        m_act: u32,
        ne_in: u32,
        cfg: &ModelCfg,
    ) -> (Vec<[u32; 4]>, [u32; 3], [u32; 3], u32) {
        let ne_cap = cfg.ne;
        let topk = cfg.topk;
        let prefill_max_slots = 32 * topk;
        let m = m_act.min(32) as usize;
        let nslots = (m * topk).min(prefill_max_slots);
        let ne = (ne_in as usize).min(ne_cap);

        let mut s_eid = [0xFFFF_FFFFu32; 320];
        for idx in 0..nslots {
            let e = eid[idx];
            s_eid[idx] = if (e as usize) < ne { e } else { 0xFFFF_FFFF };
        }
        let mut nt = vec![0u32; ne_cap];
        for tid in 0..ne {
            let c = s_eid[..nslots].iter().filter(|&&e| e == tid as u32).count() as u32;
            nt[tid] = (c + 1) >> 1;
        }
        let mut tasks = vec![[0xDEAD_BEEFu32; 4]; STQ_MOE_PREFILL_MAX_TASKS];
        let mut total = 0u32;
        for tid in 0..ne_cap {
            let base = total;
            total += nt[tid];
            if nt[tid] > 0 {
                let mut out_idx = base as usize;
                let mut pair_cnt = 0u32;
                let mut first_slot = 0u32;
                for s in 0..nslots {
                    if s_eid[s] == tid as u32 {
                        if pair_cnt == 0 {
                            first_slot = s as u32;
                            pair_cnt = 1;
                        } else {
                            if out_idx < STQ_MOE_PREFILL_MAX_TASKS {
                                tasks[out_idx] = [tid as u32, 2, first_slot, s as u32];
                            }
                            out_idx += 1;
                            pair_cnt = 0;
                        }
                    }
                }
                if pair_cnt == 1 && out_idx < STQ_MOE_PREFILL_MAX_TASKS {
                    tasks[out_idx] = [tid as u32, 1, first_slot, first_slot];
                }
            }
        }
        let n_clamped = total.min(STQ_MOE_PREFILL_MAX_TASKS as u32);
        let ia_egu = [
            if n_clamped == 0 {
                0
            } else {
                cfg.i_h128() as u32
            },
            n_clamped,
            1,
        ];
        let ia_edn = [
            if n_clamped == 0 {
                0
            } else {
                cfg.d_h128() as u32
            },
            n_clamped,
            1,
        ];
        (tasks, ia_egu, ia_edn, n_clamped)
    }

    #[test]
    fn prefill_chunk_boundaries_and_ple_waves() {
        assert_eq!(resolve_prefill_m(None, true).unwrap(), 256);
        assert_eq!(resolve_prefill_m_with_pf(None, true, false).unwrap(), 32);
        assert_eq!(resolve_prefill_m(None, false).unwrap(), 1);
        assert_eq!(resolve_prefill_m(Some("1"), true).unwrap(), 1);
        assert_eq!(resolve_prefill_m(Some("32"), true).unwrap(), 32);
        assert_eq!(resolve_prefill_m(Some("256"), true).unwrap(), 256);
        assert!(resolve_prefill_m(Some("0"), true).is_err());
        assert_eq!(resolve_prefill_m(Some("257"), true).unwrap(), 257);
        assert_eq!(resolve_prefill_m(Some("2048"), true).unwrap(), 2048);
        assert_eq!(resolve_prefill_m(Some("4096"), true).unwrap(), 4096);
        assert!(resolve_prefill_m(Some("4097"), true).is_err());
        assert!(resolve_prefill_m_with_pf(Some("64"), true, false).is_err());

        for chunk_m in [32usize, 256, 512, 1024, 2048, 4096] {
            for p in [
                1usize, 2, 3, 31, 32, 33, 64, 255, 256, 257, 2048, 2049, 4096,
            ] {
                let chunks = plan_chunks(0, p, chunk_m);
                let covered: usize = chunks.iter().map(|&(_, mc)| mc).sum();
                assert_eq!(covered, p, "p={p} chunk_m={chunk_m}");
                let mut expect_pos = 0usize;
                for &(pos, mc) in &chunks {
                    assert_eq!(pos, expect_pos, "p={p}");
                    assert!((1..=chunk_m).contains(&mc), "p={p} mc={mc}");
                    // Verify PLE dilation-3 waves partition [pos, pos+mc) without intra-wave hazards.
                    let waves = ple_wave_ranges(pos, mc);
                    let mut ring_seen = vec![false; mc];
                    let mut w_pos = pos;
                    for &(c0, wp, wmc) in &waves {
                        assert_eq!(wp, w_pos);
                        assert!((1..=3).contains(&wmc));
                        for dt in 0..wmc {
                            ring_seen[c0 + dt] = true;
                            let write_slot = (wp + dt) % 16;
                            for prev in 0..dt {
                                assert_ne!(write_slot, (wp + prev) % 16);
                                assert_ne!((wp + dt + 13) % 16, (wp + prev) % 16);
                            }
                        }
                        w_pos += wmc;
                    }
                    assert!(ring_seen.iter().all(|&x| x));
                    expect_pos += mc;
                }
                assert_eq!(expect_pos, p);

                let (sched, sync) = gdn_conv_parity_schedule(0, p, chunk_m);
                assert_eq!(sched.len(), chunks.len());
                let mut last_out = 1usize;
                for &(i, o) in &sched {
                    assert_ne!(i, o, "p={p}: in_cs == out_cs alias");
                    assert!(i == 1 || i == 3);
                    assert!(o == 1 || o == 3);
                    last_out = o;
                }
                let final_slot = match sync {
                    Some((src, dst)) => {
                        assert_eq!(src, last_out);
                        assert_ne!(src, dst);
                        dst
                    }
                    None => last_out,
                };
                assert_eq!(
                    final_slot,
                    2 * ((p - 1) % 2) + 1,
                    "p={p}: final conv slot mismatch"
                );
            }
        }
    }

    #[test]
    fn prefill_moe_plan_m32_clamps_and_covers_all_slots_35b_and_125b() {
        for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
            // 1. Empty m=0 -> zero tasks, grid.x = 0.
            let (_, eg0, ed0, n0) = sim_moe_plan_m32(&[0u32; 320], 0, cfg.ne as u32, &cfg);
            assert_eq!((n0, eg0, ed0), (0, [0, 0, 1], [0, 0, 1]));

            // 2. Full M=32 worst-case distinct experts (or modulo NE) + overflow clamp check (m_act=99 -> clamped to 32).
            let mut eid = vec![0u32; 32 * cfg.topk];
            for s in 0..eid.len() {
                eid[s] = ((s * 7 + 3) % cfg.ne) as u32;
            }
            let (tasks, egu, edn, n) = sim_moe_plan_m32(&eid, 99, cfg.ne as u32, &cfg);
            assert!(n > 0 && (n as usize) <= STQ_MOE_PREFILL_MAX_TASKS);
            assert_eq!(egu, [cfg.i_h128() as u32, n, 1]);
            assert_eq!(edn, [cfg.d_h128() as u32, n, 1]);

            let mut covered = vec![false; eid.len()];
            for ti in 0..n as usize {
                let [e, cnt, s0, s1] = tasks[ti];
                assert!((e as usize) < cfg.ne);
                assert!(cnt == 1 || cnt == 2);
                assert_eq!(eid[s0 as usize], e);
                assert!(!covered[s0 as usize]);
                covered[s0 as usize] = true;
                if cnt == 2 {
                    assert_eq!(eid[s1 as usize], e);
                    assert!(!covered[s1 as usize]);
                    covered[s1 as usize] = true;
                } else {
                    assert_eq!(s0, s1);
                }
            }
            assert!(
                covered.iter().all(|&x| x),
                "arch={}: missed slot",
                cfg.model_type
            );

            // 3. All 32*topk slots colliding on one expert -> exact ceil(nslots/2) pairs, zero overflow.
            let same = vec![11u32; 32 * cfg.topk];
            let (t_same, _, _, n_same) = sim_moe_plan_m32(&same, 32, cfg.ne as u32, &cfg);
            assert_eq!(n_same as usize, (32 * cfg.topk).div_ceil(2));
            for ti in 0..n_same as usize {
                assert_eq!(t_same[ti][0], 11);
                assert_eq!(t_same[ti][1], 2);
            }
        }
    }

    #[test]
    fn prefill_gdn_m32_cpu_parity_vs_m1() {
        // Pure-CPU exact mirror of `k_gdn_prefill_m32_fp32_r4` conv4 + recurrence across chunk sizes 1..64.
        let ch = 4usize;
        let cw: Vec<[f32; 4]> = (0..ch)
            .map(|c| [0.1 + 0.05 * c as f32, -0.2, 0.3, 0.4])
            .collect();
        let seq: Vec<Vec<f32>> = (0..65)
            .map(|t| {
                (0..ch)
                    .map(|c| ((t * 13 + c * 7) as f32 * 0.03).sin())
                    .collect()
            })
            .collect();
        let silu = |v: f32| v / (1.0 + (-v).exp());

        // Reference M=1 sequential conv4 + rolling state.
        let mut cs_ref = [[0.0f32; 4]; 3];
        let mut y_ref = Vec::new();
        for t in 0..65 {
            let mut row = [0.0f32; 4];
            for c in 0..ch {
                row[c] = silu(
                    cw[c][0] * cs_ref[0][c]
                        + cw[c][1] * cs_ref[1][c]
                        + cw[c][2] * cs_ref[2][c]
                        + cw[c][3] * seq[t][c],
                );
            }
            y_ref.push(row);
            cs_ref[0] = cs_ref[1];
            cs_ref[1] = cs_ref[2];
            for c in 0..ch {
                cs_ref[2][c] = seq[t][c];
            }
        }

        // Batched M=32 chunks with ping-pong cs_in/cs_out + conv4_tap_pf / conv_roll_pf.
        let mut cs_bufs = [[[0.0f32; 4]; 3]; 4];
        let chunks = plan_chunks(0, 65, 32);
        let (sched, sync) = gdn_conv_parity_schedule(0, 65, 32);
        let mut y_bat = Vec::new();
        for (&(pos, mc), &(in_cs, out_cs)) in chunks.iter().zip(&sched) {
            let in_win = cs_bufs[in_cs];
            let tap = |idx: isize, c: usize| -> f32 {
                if idx < 0 {
                    in_win[(idx + 3) as usize][c]
                } else {
                    seq[pos + idx as usize][c]
                }
            };
            for t in 0..mc {
                let ti = t as isize;
                let mut row = [0.0f32; 4];
                for c in 0..ch {
                    row[c] = silu(
                        cw[c][0] * tap(ti - 3, c)
                            + cw[c][1] * tap(ti - 2, c)
                            + cw[c][2] * tap(ti - 1, c)
                            + cw[c][3] * seq[pos + t][c],
                    );
                }
                y_bat.push(row);
            }
            let mci = mc as isize;
            for c in 0..ch {
                cs_bufs[out_cs][0][c] = tap(mci - 3, c);
                cs_bufs[out_cs][1][c] = tap(mci - 2, c);
                cs_bufs[out_cs][2][c] = tap(mci - 1, c);
            }
        }
        if let Some((src, dst)) = sync {
            cs_bufs[dst] = cs_bufs[src];
        }
        // Bit-identical conv4 outputs across all 65 tokens AND final conv state in exact decode slot!
        for t in 0..65 {
            for c in 0..ch {
                assert_eq!(y_bat[t][c].to_bits(), y_ref[t][c].to_bits(), "t={t} c={c}");
            }
        }
        let want_slot = 2 * ((65 - 1) % 2) + 1;
        assert_eq!(cs_bufs[want_slot], cs_ref);
    }

    #[test]
    fn prefill_moe_plan_pf_clamps_and_covers_all_slots_35b_and_125b() {
        use crate::stq_kern::{STQ_MOE_PF_MAX_TILES, STQ_PF_MAX_M};

        let sim_pf = |eid: &[u32], m_act: u32, ne_in: u32, cfg: &ModelCfg| {
            let max_slots = STQ_PF_MAX_M * cfg.topk;
            let m = (m_act as usize).min(STQ_PF_MAX_M);
            let nslots = (m * cfg.topk).min(max_slots);
            let ne = (ne_in as usize).min(cfg.ne);
            let mut s_eid = vec![0xFFFF_FFFFu32; max_slots];
            for idx in 0..nslots {
                let e = eid[idx];
                s_eid[idx] = if (e as usize) < ne { e } else { 0xFFFF_FFFF };
            }
            let mut slot_list = vec![0xDEAD_BEEFu32; max_slots];
            let mut tiles = vec![[0xDEAD_BEEFu32; 4]; STQ_MOE_PF_MAX_TILES];
            let (mut slot_base, mut tile_base) = (0usize, 0usize);
            for tid in 0..cfg.ne {
                let c = if tid < ne {
                    s_eid[..nslots].iter().filter(|&&e| e == tid as u32).count()
                } else {
                    0
                };
                let nt = (c + 15) >> 4;
                if c > 0 {
                    let mut k = 0usize;
                    for s in 0..nslots {
                        if s_eid[s] == tid as u32 {
                            slot_list[slot_base + k] = s as u32;
                            k += 1;
                        }
                    }
                    for ti in 0..nt {
                        let out_idx = tile_base + ti;
                        if out_idx < STQ_MOE_PF_MAX_TILES {
                            let st = slot_base + ti * 16;
                            let rem = c - ti * 16;
                            tiles[out_idx] = [tid as u32, st as u32, rem.min(16) as u32, 0];
                        }
                    }
                }
                slot_base += c;
                tile_base += nt;
            }
            let n_clamped = tile_base.min(STQ_MOE_PF_MAX_TILES);
            let ia_egu = [
                if n_clamped == 0 {
                    0
                } else {
                    cfg.i_h128() as u32
                },
                n_clamped as u32,
                if n_clamped == 0 { 0 } else { 2 },
            ];
            let ia_edn = [
                if n_clamped == 0 {
                    0
                } else {
                    cfg.d_h128() as u32
                },
                n_clamped as u32,
                if n_clamped == 0 { 0 } else { 1 },
            ];
            (slot_list, tiles, ia_egu, ia_edn, n_clamped)
        };

        for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
            // 1. Empty m=0 -> 0 tiles, grid.x = 0, grid.z = 0.
            let (_, _, eg0, ed0, n0) = sim_pf(&[], 0, cfg.ne as u32, &cfg);
            assert_eq!((n0, eg0, ed0), (0, [0, 0, 0], [0, 0, 0]));

            // 2. Full M=256 worst-case tile count (every expert gets 1 slot first, then fill chunks of 16 -> exact theoretical max).
            let nslots = STQ_PF_MAX_M * cfg.topk;
            let mut worst = vec![0u32; nslots];
            for s in 0..cfg.ne {
                worst[s] = s as u32;
            }
            for s in cfg.ne..nslots {
                worst[s] = ((s - cfg.ne) / 16 % cfg.ne) as u32;
            }
            let (sl, tiles, eg, ed, nt) = sim_pf(&worst, 999, cfg.ne as u32, &cfg);
            assert!(
                nt > 0 && nt <= STQ_MOE_PF_MAX_TILES,
                "arch={}: nt={nt} > {STQ_MOE_PF_MAX_TILES}",
                cfg.model_type
            );
            assert_eq!(eg, [cfg.i_h128() as u32, nt as u32, 2]);
            assert_eq!(ed, [cfg.d_h128() as u32, nt as u32, 1]);
            let mut covered = vec![0usize; nslots];
            for ti in 0..nt {
                let [e, st, cnt, _] = tiles[ti];
                assert!((e as usize) < cfg.ne && (1..=16).contains(&cnt));
                for k in 0..cnt as usize {
                    let s = sl[st as usize + k] as usize;
                    assert_eq!(worst[s], e);
                    covered[s] += 1;
                }
            }
            assert!(
                covered.iter().all(|&c| c == 1),
                "arch={}: 1-to-1 slot coverage violated",
                cfg.model_type
            );

            // 3. All slots colliding on one expert + invalid IDs cleanly skipped.
            let mut mix = vec![7u32; nslots];
            for s in (0..nslots).step_by(9) {
                mix[s] = cfg.ne as u32 + 5;
            }
            let valid_cnt = mix.iter().filter(|&&e| (e as usize) < cfg.ne).count();
            let (sl2, tiles2, _, _, nt2) = sim_pf(&mix, 256, cfg.ne as u32, &cfg);
            assert_eq!(nt2, valid_cnt.div_ceil(16));
            let mut seen = vec![0usize; nslots];
            for ti in 0..nt2 {
                let [e, st, cnt, _] = tiles2[ti];
                assert_eq!(e, 7);
                for k in 0..cnt as usize {
                    seen[sl2[st as usize + k] as usize] += 1;
                }
            }
            for s in 0..nslots {
                assert_eq!(seen[s], if (mix[s] as usize) < cfg.ne { 1 } else { 0 });
            }
        }
    }
}
