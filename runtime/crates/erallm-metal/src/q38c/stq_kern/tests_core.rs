use super::*;
use crate::stq::{trellis_lut, unpack_tile, TENSOR_CORE_PERM};

/// Pure-CPU mirror of MSL `stq_funnel32` + `stq_lane_read` + `stq_word_at` to verify
/// bit-exactness against `stq::unpack_tile` across all 9 rate tiers with 0 GPU.
fn cpu_funnel32(late: u32, early: u32, s: u32) -> u32 {
    if s == 0 {
        late
    } else {
        (late >> s) | (early << (32 - s))
    }
}

pub(super) fn cpu_word_at(bits: (u32, u32), sh: u32) -> u16 {
    let w = if sh == 0 {
        bits.0
    } else if sh <= 16 {
        bits.0 >> sh
    } else if sh < 32 {
        (bits.0 >> sh) | (bits.1 << (32 - sh))
    } else {
        bits.1 >> (sh - 32)
    };
    (w & 0xFFFF) as u16
}

pub(super) fn cpu_lane_read(words: &[u32], n: usize, g: usize) -> (u32, u32) {
    let w = n / 2;
    let sh0 = w - (n >> 4);
    if n == 64 {
        (words[g], words[(g + 31) & 31])
    } else if n == 96 {
        let end = 48 * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { 47 } else { last - 1 };
        if (g & 1) != 0 {
            (words[last], words[prev])
        } else {
            let third = if prev == 0 { 47 } else { prev - 1 };
            let (a, b, c) = (words[last], words[prev], words[third]);
            ((a >> 16) | (b << 16), (b >> 16) | (c << 16))
        }
    } else if sh0 + 16 <= 32 {
        let end = w * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { w - 1 } else { last - 1 };
        let s = (0u32.wrapping_sub(end as u32)) & 31;
        (cpu_funnel32(words[last], words[prev], s), 0)
    } else {
        let low = w & w.wrapping_neg();
        let need_third = (sh0 + 16) > (32 + low.min(32));
        let end = w * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { w - 1 } else { last - 1 };
        let s = (0u32.wrapping_sub(end as u32)) & 31;
        let (a, b) = (words[last], words[prev]);
        let w0 = cpu_funnel32(a, b, s);
        if need_third {
            let third = if prev == 0 { w - 1 } else { prev - 1 };
            (w0, cpu_funnel32(b, words[third], s))
        } else {
            (w0, b >> s)
        }
    }
}

#[test]
fn stq_kern_msl_trellis_w15_and_clamp_guards() {
    let src = stq_msl();

    // 1. Must strictly carry trellis-w15 0x7FFF mask and digest 37f72431.
    assert!(
        src.contains("0x7FFFu"),
        "missing 0x7FFF trellis-w15 window mask"
    );
    assert!(
        src.contains("cw &= uint2(STQ_WINDOW_MASK);"),
        "missing unconditional window mask"
    );
    assert!(
        src.contains(TRELLIS_W15_DIGEST),
        "missing trellis-w15 digest"
    );

    // 2. Must NEVER emit R87 TRELLIS-w16 constants or conditional w16 skip (`if (N > 64u)`).
    assert!(
        !src.contains("TRELLIS_W16"),
        "TRELLIS_W16 reference forbidden"
    );
    assert!(
        !src.contains("trellis-w16"),
        "trellis-w16 reference forbidden"
    );
    assert!(!src.contains("753ffa03"), "TRELLIS-w16 digest forbidden");
    assert!(
        !src.contains("if (N > 64u)"),
        "conditional w16 mask skip forbidden"
    );
    // Spot-check R87 w16 n=64 multiplier (0x81512925) is absent while w15 n=64 (0x3FED4CEF) is present.
    assert!(
        !src.contains("81512925"),
        "R87 TRELLIS-w16 n=64 mult must not appear"
    );
    assert!(src.contains("0x3FED4CEFu"), "trellis-w15 n=64 mult missing");
    assert!(src.contains("0xD0003751u"), "trellis-w15 n=96 mult missing");

    // 3. Every required kernel entry point must be present.
    for name in kernel_names() {
        let sig = format!("kernel void {name}(");
        assert!(src.contains(&sig), "missing kernel {name}");
    }

    // 4. Indirect-dispatch clamp guards, empty-grid safety, and argmax finite guards.
    assert!(
        src.contains("min(total, STQ_MOE_MAX_TASKS)"),
        "missing MoE decode planner task clamp"
    );
    assert!(
        src.contains("min(total, STQ_MOE_PREFILL_MAX_TASKS)"),
        "missing MoE prefill planner task clamp"
    );
    assert!(
        src.contains("min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS)"),
        "missing MoE kernel task clamp"
    );
    assert!(
        src.contains("ia_egu[0] = (n_clamped == 0u) ? 0u : 5u;"),
        "missing empty grid.x=0 guard for egu"
    );
    assert!(
        src.contains("ia_edn[0] = (n_clamped == 0u) ? 0u : 20u;"),
        "missing empty grid.x=0 guard for edn"
    );
    assert!(
        src.contains("if (n_tasks == 0u || blk >= 5u || ti >= n_tasks) return;"),
        "missing egu early return"
    );
    assert!(
        src.contains("if (n_tasks == 0u || blk >= 20u || ti >= n_tasks) return;"),
        "missing edn early return"
    );
    assert!(
        !src.contains("min(eid[tid], ne - 1u)"),
        "must not alias out-of-range expert IDs onto 511"
    );
    assert!(
        src.contains(
            "min(atomic_load_explicit(&cnt, memory_order_relaxed), STQ_LM_DRAFT_MAX_BLKS)"
        ),
        "missing lm_head dedup clamp"
    );
    assert!(
        src.contains("min(n_blks_buf[0], STQ_LM_DRAFT_MAX_BLKS)"),
        "missing lm_head rescore clamp"
    );
    assert!(
        src.contains("out[out_base + t] = (g_ok && fi < V) ? fi : 0xFFFFFFFFu;"),
        "missing dense argmax finite sentinel"
    );
    assert!(
        src.contains("out_row[0] = (f_ok && fr < STQ_LM_VOCAB) ? fr : 0xFFFFFFFFu;"),
        "missing draft argmax finite sentinel"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CpuMoeTask {
    eid: u32,
    count: u32,
    slot0: u32,
    slot1: u32,
}

/// Exact pure-CPU mirror of MSL `k_stq_moe_plan` (512 threads, 16 simdgroups x 32 lanes).
fn cpu_moe_plan(
    eid: &[u32],
    ctl3: u32,
    cfg: [u32; 4],
    tasks: &mut [CpuMoeTask; STQ_MOE_MAX_TASKS],
) -> (u32, [u32; 3], [u32; 3], usize) {
    const TOPK: u32 = 10;
    const NUM_EXPERTS: u32 = 512;
    let m_max = cfg[0].min(6);
    let m_ctl = if m_max == 0 {
        0
    } else if cfg[1] != 0 && ctl3 != 0 {
        ctl3.min(m_max)
    } else {
        m_max
    };
    let nslots = (m_ctl * TOPK) as usize;
    let ne = cfg[2].min(NUM_EXPERTS);

    let mut s_eid = [0xFFFF_FFFFu32; 64];
    for tid in 0..nslots {
        let e = eid[tid];
        s_eid[tid] = if e < ne { e } else { 0xFFFF_FFFFu32 };
    }

    let mut c = [0u32; 512];
    let mut nt = [0u32; 512];
    for tid in 0..512usize {
        if (tid as u32) < ne {
            let mut cnt = 0u32;
            for &se in &s_eid[..nslots] {
                if se == tid as u32 {
                    cnt += 1;
                }
            }
            c[tid] = cnt;
        }
        nt[tid] = (c[tid] + 1) >> 1;
    }

    let mut sg_tot = [0u32; 16];
    let mut lx = [0u32; 512];
    for sg in 0..16usize {
        let mut acc = 0u32;
        for lane in 0..32usize {
            let tid = sg * 32 + lane;
            lx[tid] = acc;
            acc += nt[tid];
            if lane == 31 {
                sg_tot[sg] = acc;
            }
        }
    }

    let mut init_mask = [false; STQ_MOE_MAX_TASKS];
    for tid in 0..512usize {
        if nt[tid] > 0 {
            let sg = tid / 32;
            let sg_off: u32 = sg_tot[..sg].iter().sum();
            let mut out_idx = (sg_off + lx[tid]) as usize;
            let mut pair_cnt = 0u32;
            let mut first_slot = 0u32;
            for s in 0..nslots {
                if s_eid[s] == tid as u32 {
                    if pair_cnt == 0 {
                        first_slot = s as u32;
                        pair_cnt = 1;
                    } else {
                        if out_idx < STQ_MOE_MAX_TASKS {
                            tasks[out_idx] = CpuMoeTask {
                                eid: tid as u32,
                                count: 2,
                                slot0: first_slot,
                                slot1: s as u32,
                            };
                            init_mask[out_idx] = true;
                        }
                        out_idx += 1;
                        pair_cnt = 0;
                    }
                }
            }
            if pair_cnt == 1 && out_idx < STQ_MOE_MAX_TASKS {
                tasks[out_idx] = CpuMoeTask {
                    eid: tid as u32,
                    count: 1,
                    slot0: first_slot,
                    slot1: first_slot,
                };
                init_mask[out_idx] = true;
            }
        }
    }

    let total: u32 = sg_tot.iter().sum();
    let n_clamped = total.min(STQ_MOE_MAX_TASKS as u32);
    let ia_egu = [if n_clamped == 0 { 0 } else { 5 }, n_clamped, 1];
    let ia_edn = [if n_clamped == 0 { 0 } else { 20 }, n_clamped, 1];
    let initialized = init_mask[..n_clamped as usize]
        .iter()
        .filter(|&&b| b)
        .count();
    assert_eq!(
        init_mask.iter().filter(|&&b| b).count(),
        initialized,
        "writes outside 0..n_clamped"
    );
    (n_clamped, ia_egu, ia_edn, initialized)
}

#[test]
fn stq_kern_moe_plan_exact_init_and_bounds() {
    const SENTINEL: CpuMoeTask = CpuMoeTask {
        eid: 9999,
        count: 99,
        slot0: 999,
        slot1: 999,
    };

    let verify_case = |label: &str, eids: &[u32], ctl3: u32, cfg: [u32; 4]| {
        let mut tasks = [SENTINEL; STQ_MOE_MAX_TASKS];
        let (n_tasks, ia_egu, ia_edn, initialized) = cpu_moe_plan(eids, ctl3, cfg, &mut tasks);
        assert_eq!(
            n_tasks as usize, initialized,
            "{label}: n_tasks != initialized_tasks"
        );
        let m_max = cfg[0].min(6);
        let m_ctl = if m_max == 0 {
            0
        } else if cfg[1] != 0 && ctl3 != 0 {
            ctl3.min(m_max)
        } else {
            m_max
        };
        let nslots = (m_ctl * 10) as usize;
        let ne = cfg[2].min(512);

        if n_tasks == 0 {
            assert_eq!(ia_egu, [0, 0, 1], "{label}: empty ia_egu must set grid.x=0");
            assert_eq!(ia_edn, [0, 0, 1], "{label}: empty ia_edn must set grid.x=0");
        } else {
            assert_eq!(ia_egu, [5, n_tasks, 1], "{label}: non-empty ia_egu");
            assert_eq!(ia_edn, [20, n_tasks, 1], "{label}: non-empty ia_edn");
        }

        let mut seen_slots = vec![0usize; nslots];
        for (ti, task) in tasks[..n_tasks as usize].iter().enumerate() {
            assert_ne!(*task, SENTINEL, "{label}: stale sentinel task at {ti}");
            assert!(task.eid < ne, "{label}: task {ti} eid {} >= {ne}", task.eid);
            assert!(
                task.count == 1 || task.count == 2,
                "{label}: task {ti} bad count {}",
                task.count
            );
            assert!(
                (task.slot0 as usize) < nslots,
                "{label}: task {ti} slot0 OOB"
            );
            assert!(
                (task.slot1 as usize) < nslots,
                "{label}: task {ti} slot1 OOB"
            );
            assert_eq!(
                eids[task.slot0 as usize], task.eid,
                "{label}: task {ti} slot0 eid mismatch"
            );
            seen_slots[task.slot0 as usize] += 1;
            if task.count == 2 {
                assert_ne!(task.slot0, task.slot1, "{label}: duplicate slot in pair");
                assert_eq!(
                    eids[task.slot1 as usize], task.eid,
                    "{label}: task {ti} slot1 eid mismatch"
                );
                seen_slots[task.slot1 as usize] += 1;
            } else {
                assert_eq!(task.slot0, task.slot1, "{label}: count=1 must mirror slot0");
            }
        }
        for s in 0..nslots {
            let expect = if eids[s] < ne { 1 } else { 0 };
            assert_eq!(
                seen_slots[s], expect,
                "{label}: slot {s} (eid={}) coverage mismatch",
                eids[s]
            );
        }
        n_tasks
    };

    // Case 1: w = 0 / empty input -> n_tasks = 0, grid.x = 0.
    assert_eq!(verify_case("w=0", &[], 0, [0, 0, 512, 0]), 0);
    assert_eq!(verify_case("w=0 with ctl", &[1; 10], 3, [0, 1, 512, 0]), 0);

    // Case 2: w = 1 with 10 identical expert IDs -> 5 tasks, all 5 initialized (previously dropped tasks 3..5!).
    let ten_same = [7u32; 10];
    assert_eq!(
        verify_case("w=1 10 identical", &ten_same, 0, [1, 0, 512, 0]),
        5
    );

    // Case 3: invalid expert IDs (>= 512) cleanly skipped without aliasing onto 511.
    let all_invalid = [512u32, 513, 1000, u32::MAX, 600, 700, 800, 900, 512, 99999];
    assert_eq!(
        verify_case("all invalid >=512", &all_invalid, 0, [1, 0, 512, 0]),
        0
    );
    let mixed_invalid = [511u32, 512, 511, 999, u32::MAX, 511, 512, 513, 514, 515];
    // Only the 3 genuine 511s should be scheduled (ceil(3/2) = 2 tasks), never the 7 invalid IDs.
    assert_eq!(
        verify_case(
            "mixed valid 511 + invalid",
            &mixed_invalid,
            0,
            [1, 0, 512, 0]
        ),
        2
    );

    // Case 4: w = 6 worst-case collisions (all 60 slots on 1 expert, odd-count collisions, and 60 distinct).
    let all_60_same = [42u32; 60];
    assert_eq!(
        verify_case("w=6 all 60 identical", &all_60_same, 0, [6, 0, 512, 0]),
        30
    );

    let mut odd_buckets = Vec::with_capacity(60);
    odd_buckets.extend(std::iter::repeat(0u32).take(11)); // 6 tasks
    odd_buckets.extend(std::iter::repeat(511u32).take(13)); // 7 tasks
    odd_buckets.extend(std::iter::repeat(255u32).take(9)); // 5 tasks
    odd_buckets.extend(std::iter::repeat(512u32).take(7)); // invalid -> 0 tasks
    odd_buckets.extend(std::iter::repeat(128u32).take(20)); // 10 tasks
    assert_eq!(
        verify_case(
            "w=6 odd collisions + invalid",
            &odd_buckets,
            0,
            [6, 0, 512, 0]
        ),
        28
    );

    let all_60_distinct: Vec<u32> = (0..60u32).map(|i| i * 7).collect();
    assert_eq!(
        verify_case("w=6 60 distinct", &all_60_distinct, 0, [6, 0, 512, 0]),
        60
    );
}

#[test]
fn stq_kern_32bit_lane_reader_matches_unpack_tile_all_rates() {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u16 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 16) as u16
    };
    for &n in &STQ_RATES {
        let lut = trellis_lut(n);
        for _trial in 0..8 {
            let tile_hw: Vec<u16> = (0..n).map(|_| next_u16()).collect();
            let words: Vec<u32> = tile_hw
                .chunks_exact(2)
                .map(|c| (c[0] as u32) | ((c[1] as u32) << 16))
                .collect();
            let want = unpack_tile(&tile_hw, n, &lut);
            let mut got = [0u16; 256];
            for g in 0..32usize {
                let bits = cpu_lane_read(&words, n, g);
                for j in 0..8usize {
                    let sh = ((n / 2) - (((j + 1) * n) >> 4)) as u32;
                    let cw = cpu_word_at(bits, sh);
                    let t = g * 8 + j;
                    got[TENSOR_CORE_PERM[t] as usize] = lut[cw as usize];
                }
            }
            assert_eq!(
                got, want,
                "32-bit lane reader diverged from unpack_tile at n={n}"
            );
        }
    }
}
