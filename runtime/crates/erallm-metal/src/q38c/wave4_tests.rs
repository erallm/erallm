//! 0-GPU tests for ADR-0003 Metal Wave 4: toggle parsing, `sp` / `phat` sizing and slot disjointness, MTP chain
//! position / `tmax` arithmetic, reserved control blocks, and a CPU mirror of `k_w4_mtp_ctlx`.

use super::*;
use crate::eng::{CTLW, MMAX};
use std::env::VarError;

fn lk(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
fn wave4_toggles_default_and_accept_exact_values() {
    assert_eq!(Wave4Cfg::from_lookup(|_| None).unwrap(), WAVE4_OFF);
    assert_eq!(WAVE4_OFF.mtp_max_drafts, 2);
    assert!(!WAVE4_OFF.any() && !WAVE4_OFF.mtp_chain() && !WAVE4_OFF.k6_m6 && !WAVE4_OFF.mtp_adapt);
    for v in ["", "  "] {
        assert_eq!(parse_mtp_max_drafts(Some(v)).unwrap(), 2, "{v:?}");
    }
    for (v, n) in [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), (" 4 ", 4)] {
        assert_eq!(parse_mtp_max_drafts(Some(v)).unwrap(), n, "{v:?}");
    }
    let on = Wave4Cfg::from_lookup(lk(&[
        (ENV_K6_M6, "1"),
        (ENV_MTP_MAX_DRAFTS, "5"),
        (ENV_MTP_ADAPT, "1"),
    ]))
    .unwrap();
    assert!(on.k6_m6 && on.mtp_max_drafts == 5 && on.mtp_adapt && on.any() && on.mtp_chain());
    let ad = Wave4Cfg::from_lookup(lk(&[(ENV_MTP_ADAPT, "1")])).unwrap();
    assert!(ad.mtp_adapt && ad.any() && !ad.mtp_chain());
    let d1 = Wave4Cfg::from_lookup(lk(&[(ENV_MTP_MAX_DRAFTS, "1")])).unwrap();
    assert!(d1.any() && !d1.mtp_chain());
    let off = Wave4Cfg::from_lookup(lk(&[
        (ENV_K6_M6, "0"),
        (ENV_MTP_MAX_DRAFTS, "2"),
        (ENV_MTP_ADAPT, "0"),
    ]))
    .unwrap();
    assert_eq!(off, WAVE4_OFF);
}

#[test]
fn wave4_toggles_reject_out_of_range_non_integer_and_non_utf8() {
    for v in [
        "0", "6", "7", "10", "-1", "+3", "03", "2.0", "abc", "3x", "1 2",
    ] {
        let e = parse_mtp_max_drafts(Some(v)).unwrap_err();
        assert!(
            e.contains(ENV_MTP_MAX_DRAFTS) && e.contains("1..=5"),
            "{v:?}: {e}"
        );
    }
    for key in [ENV_K6_M6, ENV_MTP_ADAPT] {
        for v in ["2", "yes", "true", "on"] {
            let e = crate::wave2::parse_flag(key, Some(v)).unwrap_err();
            assert!(e.contains(key), "{key}={v:?}: {e}");
        }
    }
    use std::os::unix::ffi::OsStringExt;
    for key in [ENV_MTP_MAX_DRAFTS, ENV_K6_M6, ENV_MTP_ADAPT] {
        let r = open_cfg(|k| {
            if k == key {
                Err(VarError::NotUnicode(std::ffi::OsString::from_vec(vec![
                    b'3', 0xff,
                ])))
            } else {
                Err(VarError::NotPresent)
            }
        });
        let e = r.unwrap_err();
        assert!(e.contains(key) && e.contains("UTF-8"), "{key}: {e}");
    }
}

#[test]
fn wave4_open_cfg_is_parsed_fresh_per_call_without_process_cache() {
    let a = open_cfg(|k| {
        (k == ENV_MTP_MAX_DRAFTS)
            .then(|| "5".to_string())
            .ok_or(VarError::NotPresent)
    })
    .unwrap();
    let b = open_cfg(|_| Err(VarError::NotPresent)).unwrap();
    let c = open_cfg(|k| {
        (k == ENV_MTP_MAX_DRAFTS)
            .then(|| "1".to_string())
            .ok_or(VarError::NotPresent)
    })
    .unwrap();
    assert_eq!(
        (a.mtp_max_drafts, b.mtp_max_drafts, c.mtp_max_drafts),
        (5, 2, 1)
    );
    let src = include_str!("wave4.rs");
    assert!(!src.contains("OnceLock::") && !src.contains("OnceLock<") && !src.contains("static "));
}

#[test]
fn wave4_sp_and_phat_sizes_add_zero_bytes_at_default_and_hold_every_slot() {
    assert_eq!(
        (sp_bytes(2), phat_bytes(2)),
        (64, 16),
        "default must stay 64 B / 16 B"
    );
    for n in 1..=4 {
        assert_eq!((sp_bytes(n), phat_bytes(n)), (64, 16), "n={n}");
    }
    assert_eq!((sp_bytes(5), phat_bytes(5)), (80, 32));
    for n in 1..=MTP_DRAFTS_MAX {
        let sp_slots = sp_bytes(n) as usize / 4;
        assert!(SP_HOST_D1 + n <= sp_slots, "host drafts n={n}");
        assert!(SP_FUSED_D1 + n <= sp_slots && SP_SEED_ANCHOR < sp_slots);
        assert!(n <= phat_bytes(n) as usize / 4, "phat n={n}");
        assert_eq!(sp_bytes(n) % 16, 0);
    }
}

fn disjoint(a: std::ops::Range<usize>, b: std::ops::Range<usize>) -> bool {
    a.end <= b.start || b.end <= a.start
}

#[test]
fn wave4_sp_slot_regions_never_overlap_within_one_command_buffer() {
    assert_eq!(SP_FUSED_D1, MMAX, "k_acceptx reads d1' at sp[MMAX]");
    let n = MTP_DRAFTS_MAX;
    // Fused cb_b: greedy g_0..g_{w-1} at [0, MMAX), drafts d1..d5 at [MMAX, MMAX + 5).
    let fused = SP_FUSED_D1..SP_FUSED_D1 + n;
    assert!(disjoint(0..MMAX, fused.clone()));
    assert!(
        fused.end <= SP_SEED_ANCHOR,
        "fused d5 must stay below the seed anchor"
    );
    // Host refresh: emitted [6, 6 + A) with A <= MMAX, drafts [12, 12 + n).
    let host = SP_HOST_D1..SP_HOST_D1 + n;
    assert!(disjoint(SP_EMITTED..SP_EMITTED + MMAX, host.clone()));
    // Seed: anchor [11], drafts [12, 12 + n).
    assert!(disjoint(SP_SEED_ANCHOR..SP_SEED_ANCHOR + 1, host.clone()));
    // Every chain input / output slot stays inside its own draft region.
    for (d1, region) in [(SP_FUSED_D1, fused), (SP_HOST_D1, host)] {
        for k in 2..=n {
            let (src, dst, ph) = chain_io(d1, k);
            assert!(region.contains(&src) && region.contains(&dst) && src + 1 == dst);
            assert_eq!(ph, k - 1);
        }
    }
    assert_eq!(
        chain_io(SP_HOST_D1, 2),
        (12, 13, 1),
        "baseline host d2 mapping"
    );
    assert_eq!(
        chain_io(MMAX, 2),
        (MMAX, MMAX + 1, 1),
        "baseline fused d2 mapping"
    );
}

#[test]
fn wave4_draft_count_clamps_rows_below_tmax_and_matches_baseline_at_two() {
    let tmax = 4096usize;
    for row2 in tmax - 8..=tmax + 2 {
        // Baseline host semantics: can_d2 = want_d2 && row2 < tmax.
        assert_eq!(
            draft_count(2, true, row2, tmax),
            if row2 < tmax { 2 } else { 1 }
        );
        assert_eq!(draft_count(2, false, row2, tmax), 1);
        for max in 1..=MTP_DRAFTS_MAX {
            let n = draft_count(max, true, row2, tmax);
            assert!((1..=max).contains(&n));
            for k in 2..=n {
                assert!(
                    row2 + k - 2 < tmax,
                    "max={max} row2={row2} d{k} row overflows"
                );
            }
            if n < max {
                assert!(
                    row2 + n - 1 >= tmax,
                    "max={max} row2={row2}: n={n} is not maximal"
                );
            }
        }
    }
    assert!((0..tmax).all(|r| draft_count(1, true, r, tmax) == 1));
}

#[test]
fn wave4_fused_chain_never_writes_past_tmax_even_when_every_draft_is_accepted() {
    for tmax in [4096usize, 32768] {
        let nslot = tmax + 64;
        for pos in tmax - 24..tmax {
            let c = pos - 3;
            for w in 2..=MMAX {
                if !crate::backend::mtp_step_fits(c, pos, pos, w, tmax, nslot) {
                    continue;
                }
                assert_eq!(
                    fused_draft_count(2, c, pos, w, tmax, nslot),
                    2,
                    "baseline d2"
                );
                assert_eq!(fused_draft_count(1, c, pos, w, tmax, nslot), 1);
                for max in 1..=MTP_DRAFTS_MAX {
                    let n = fused_draft_count(max, c, pos, w, tmax, nslot);
                    assert!(
                        n >= max.min(3) && n <= max,
                        "pos={pos} w={w} max={max} n={n}"
                    );
                    for a in 1..=w {
                        let new_pos = pos + a;
                        for k in 2..=n {
                            assert!(new_pos + k - 2 < tmax, "A={a} d{k} MTP KV row");
                        }
                        assert!(new_pos + 1 < nslot && c + 1 < nslot);
                    }
                }
            }
        }
    }
}

#[test]
fn wave4_reserved_chain_blocks_sit_above_tmax_and_never_alias_step_blocks() {
    // `nslot = tmax + 64` mirrors `crate::eng::nslot()` without touching its process-wide `OnceLock`.
    for tmax in [4096usize, 32768] {
        let nslot = tmax + 64;
        let blocks: Vec<usize> = (3..=MTP_DRAFTS_MAX)
            .map(|k| chain_ctl_block(nslot, k))
            .collect();
        assert!(blocks.windows(2).all(|p| p[0] < p[1]));
        assert!(blocks.iter().all(|&b| b > tmax && b < nslot));
        // check_decode_context_fits keeps pos + 1 <= tmax and c <= pos, so every d2 block c + 1 <= tmax.
        for c2 in [0, 1, tmax / 2, tmax - 1, tmax] {
            assert!(chain_blocks_free(c2, tmax, nslot) && !blocks.contains(&c2));
        }
        assert!(!chain_blocks_free(nslot - CHAIN_CTL_TAIL, tmax, nslot));
        assert_eq!(host_draft_count(5, true, nslot - 1, 10, tmax, nslot), 2);
        assert_eq!(fused_draft_count(5, nslot - 2, 10, 2, tmax, nslot), 2);
    }
}

/// CPU mirror of `k_w4_mtp_ctlx` (grid 1 x 32): `dst[t] = t == 0 ? src[0] + off : src[t]` for `t < CTLW`.
fn ctlx_mirror(ctl: &mut [u32], src_blk: usize, dst_blk: usize, off: u32) {
    for t in 0..32usize {
        if t >= CTLW {
            continue;
        }
        let v = ctl[src_blk * CTLW + t];
        ctl[dst_blk * CTLW + t] = if t == 0 { v + off } else { v };
    }
}

#[test]
fn wave4_ctlx_mirror_offsets_position_and_preserves_the_next_step_block() {
    let (tmax, pos, c, w) = (4096usize, 1000usize, 700usize, 6usize);
    let nslot = tmax + 64;
    for a in 1..=w {
        let mut ctl = vec![0u32; nslot * CTLW];
        // k_acceptx: ctl[c + 1] = (pos + A, 3 + A, rope delta, M).
        let rope_delta = (-7i32) as u32;
        let next = [
            (pos + a) as u32,
            3 + a as u32,
            rope_delta,
            w as u32,
            0,
            0,
            0,
            0,
        ];
        ctl[(c + 1) * CTLW..(c + 2) * CTLW].copy_from_slice(&next);
        for k in 3..=MTP_DRAFTS_MAX {
            let blk = chain_ctl_block(nslot, k);
            ctlx_mirror(&mut ctl, c + 1, blk, (k - 2) as u32);
            let got = &ctl[blk * CTLW..(blk + 1) * CTLW];
            // Host refresh for the same accepted state sets ctl[new_c] = (new_pos, ...); d_k sits at new_pos + k - 2.
            assert_eq!(got[0] as usize, pos + a + k - 2, "A={a} d{k} position");
            assert_eq!(&got[1..], &next[1..], "A={a} d{k} acc / rope / M words");
        }
        assert_eq!(
            &ctl[(c + 1) * CTLW..(c + 2) * CTLW],
            &next,
            "ctl[c + 1] must stay intact"
        );
    }
    let msl = wave4_mtp_msl();
    assert!(msl.contains(&format!("if (tid >= {CTLW}u) return;")));
    assert!(msl.contains("dst[tid] = (tid == 0u) ? (src[0] + off) : src[tid];"));
    for n in WAVE4_MTP_KERNELS {
        assert!(msl.contains(&format!("kernel void {n}(")));
    }
}

#[test]
fn wave4_k6_m6_gate_is_m4_to_m6_unmasked_only() {
    for mt in 0..=8usize {
        assert!(!k6_m6_eligible(false, mt, true));
        assert_eq!(
            k6_m6_eligible(true, mt, true),
            (4..=6).contains(&mt),
            "mt={mt}"
        );
        assert!(!k6_m6_eligible(true, mt, false));
    }
}

#[test]
fn wave4_fused_tail_qsa_boundary_routes_to_host_commit() {
    // R1-M1: topk=512, pos=2047, w=3 -> d3 writes 2049 (dense) at A=1 vs 2051 (sparse) at fused hint pos+w.
    assert!(fused_tail_crosses_qsa_boundary(3, 2047, 3, 512, false));
    assert!(fused_tail_crosses_qsa_boundary(5, 2047, 3, 512, false));
    // Wave 5 R1-M1: adaptive depth 2 still checks d2 across the 2051 boundary (pos=2048, w=3 -> 2049 vs 2051).
    assert!(fused_tail_crosses_qsa_boundary(2, 2048, 3, 512, true));
    assert!(!fused_tail_crosses_qsa_boundary(1, 2048, 3, 512, true));
    // Non-adaptive baseline max_drafts <= 2 or serial w = 1 never redirect.
    assert!(!fused_tail_crosses_qsa_boundary(2, 2047, 3, 512, false));
    assert!(!fused_tail_crosses_qsa_boundary(2, 2048, 3, 512, false));
    assert!(!fused_tail_crosses_qsa_boundary(5, 2047, 1, 512, true));
    // Strictly dense (far below 4*topk) and strictly sparse (above 4*topk) stay on the fast fused GPU path.
    assert!(!fused_tail_crosses_qsa_boundary(5, 100, 6, 512, true));
    assert!(!fused_tail_crosses_qsa_boundary(5, 2055, 6, 512, true));
}

#[test]
fn wave4_adaptive_draft_depth_passthrough_when_off_and_hysteretic_when_on() {
    // Disabled: pure pass-through at configured max_drafts regardless of acceptance.
    let mut off = AdaptiveDraftDepth::new(false, 5);
    assert!(!off.is_enabled() && off.active_max() == 5);
    for _ in 0..20 {
        assert!(!off.observe(5, 0, true));
        assert_eq!(off.active_max(), 5);
    }
    // Enabled at max_drafts=5: starts at 2, demotes to 1 after 3 low-acceptance rounds, skips 1 stale-depth obs.
    let mut ad = AdaptiveDraftDepth::new(true, 5);
    assert!(ad.is_enabled() && ad.active_max() == 2);
    assert!(!ad.observe(2, 0, true));
    assert!(!ad.observe(2, 0, true));
    assert_eq!(ad.active_max(), 2); // < 3 rounds: holds
    assert!(ad.observe(2, 0, true));
    assert_eq!(ad.active_max(), 1); // 3 rounds at 0% < 48%: demotes 2 -> 1 with cooldown=6 + skip_next_obs
                                    // First obs after switch is the stale depth-2 draft cache (ignored, does not tick cooldown or window).
    assert!(!ad.observe(2, 2, true));
    // 5 genuine depth-1 rounds at 100% still held by cooldown/min_promote; 6th promotes 1 -> 2.
    for _ in 0..5 {
        assert!(!ad.observe(1, 1, true));
        assert_eq!(ad.active_max(), 1);
    }
    assert!(ad.observe(1, 1, true));
    assert_eq!(ad.active_max(), 2);
    // Promotion 2 -> 3 with stale next drafts: 3 rejected rounds immediately after switch only charge 2 rounds
    // to depth 3 (first is skipped), so depth 3 stays until the 4th rejected round (Wave 5 R1-m1).
    assert!(!ad.observe(1, 0, true)); // skipped stale depth-1 obs
    for _ in 0..5 {
        assert!(!ad.observe(2, 2, true));
    }
    assert!(ad.observe(2, 2, true));
    assert_eq!(ad.active_max(), 3);
    assert!(!ad.observe(2, 0, true)); // skipped stale depth-2 obs
    assert!(!ad.observe(3, 0, true)); // depth-3 round 1
    assert!(!ad.observe(3, 0, true)); // depth-3 round 2
    assert_eq!(ad.active_max(), 3);
    assert!(ad.observe(3, 0, true)); // depth-3 round 3 -> demotes 3 -> 2
    assert_eq!(ad.active_max(), 2);
    // Rolling ring buffer wraparound beyond ADAPT_WINDOW (32 neutral 50% rounds stay stable).
    ad.clear_skip_next_obs();
    for _ in 0..32 {
        assert!(!ad.observe(2, 1, false));
        assert_eq!(ad.active_max(), 2);
    }
    // Zero-draft rounds (e.g. pure PLD) never alter window or cooldown.
    let snap = ad.clone();
    assert!(!ad.observe(0, 0, false));
    assert_eq!(ad, snap);
    // Clamps accepted > drafted safely and starts at 1 when max_drafts = 1.
    let mut d1 = AdaptiveDraftDepth::new(true, 1);
    assert_eq!(d1.active_max(), 1);
    assert!(!d1.observe(1, 99, true));
    assert_eq!(d1.active_max(), 1);
}
