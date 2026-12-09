//! Offline deterministic trace replay & falsification tests for SOTA `erallm_runtime::speculative`:
//! - Prose/math replay: asserts SOTA guards (`suffix automaton + crosses_line + CopyBackoff`) cut wasted
//!   PLD draft tokens by >= 50% vs legacy 3-gram PLD.
//! - Code-edit/echo replay: asserts SOTA guards preserve >= 98% of accepted PLD tokens and
//!   handle longest-suffix disambiguation + unconditional >= 32-token echoes.
//! - `RoundCostTable`: JSON roundtrip, `epoch_moved` contention rejection, implausible outlier
//!   rejection, KV bucket lookup, and stale reseed.
//! - `DinkelbachDepthSelector`: `w = 5` selection, online `pld_q` EMA, and `max_mtp_ctx` cutoff.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::speculative::{
    CopyBackoff, DinkelbachDepthSelector, PromptLookupDrafter, RoundCostTable, RoundCostVerdict,
    QWEN4_CUDA_PRIOR, ROUND_COST_BUCKETS,
};

struct ExclusiveTestDir(PathBuf);

impl ExclusiveTestDir {
    fn create(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/ref_audit");
        std::fs::create_dir_all(&root).expect("create target/ref_audit");
        let pid = std::process::id();
        for _ in 0..64 {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = root.join(format!("{prefix}_{pid}_{n}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create exclusive test dir failed: {e}"),
            }
        }
        panic!("exhausted exclusive test dir attempts");
    }
}

impl Drop for ExclusiveTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const NL: u32 = 198;

#[derive(Debug, Default)]
struct ReplayMetrics {
    drafted: usize,
    accepted: usize,
    wasted: usize,
    rounds: usize,
}

fn replay_pld_trace(
    prompt: &[u32],
    response: &[u32],
    pld: &mut PromptLookupDrafter,
    max_extra: usize,
) -> ReplayMetrics {
    pld.reset();
    pld.observe(prompt);
    let mut anchor = *prompt.last().expect("non-empty prompt");
    let mut idx = 0usize;
    let mut m = ReplayMetrics::default();
    while idx < response.len() {
        let ext = pld.extend(&[anchor], max_extra);
        let mut accepted = 0usize;
        for (k, &draft_tok) in ext.iter().enumerate() {
            if idx + k < response.len() && response[idx + k] == draft_tok {
                accepted += 1;
            } else {
                break;
            }
        }
        m.drafted += ext.len();
        m.accepted += accepted;
        m.wasted += ext.len().saturating_sub(accepted);
        m.rounds += 1;
        if !ext.is_empty() {
            pld.observe_pld_outcome(ext.len(), accepted);
        }
        let step = (1 + accepted).min(response.len() - idx);
        pld.observe(&response[idx..idx + step]);
        anchor = response[idx + step - 1];
        idx += step;
    }
    m
}

/// Prose/math corpus with frequent repeated 3-gram and single-line 6-gram phrases that diverge
/// immediately afterward (simulating real mathematical/prose reasoning traces).
fn build_prose_math_trace() -> (Vec<u32>, Vec<u32>) {
    let mut prompt = Vec::new();
    let shared_phrases: [&[u32]; 6] = [
        &[101, 102, 103, 104],
        &[201, 202, 203, 204, 205, 206],
        &[301, 302, 303],
        &[401, 402, 403, 404, 405],
        &[501, 502, 503, 504],
        &[601, 602, 603, 604, 605, 606, 607],
    ];
    for step in 0..36u32 {
        let ph = shared_phrases[(step as usize) % shared_phrases.len()];
        prompt.push(10_000 + step * 11);
        prompt.extend_from_slice(ph);
        prompt.extend_from_slice(&[20_000 + step * 7, 20_001 + step * 7, 20_002 + step * 7, NL]);
    }
    // Also add 4 repeated cross-line boilerplate headers with differing bodies to test CopyBackoff.
    for k in 0..4u32 {
        prompt.extend_from_slice(&[NL, 700, 701, 702, 703, NL, 704, 705, 706, 707, 708]);
        prompt.extend_from_slice(&[30_000 + k * 5, 30_001 + k * 5, 30_002 + k * 5, NL]);
    }

    let mut response = Vec::new();
    for step in 0..60u32 {
        let ph = shared_phrases[(step as usize) % shared_phrases.len()];
        response.push(40_000 + step * 13);
        response.extend_from_slice(ph);
        response.extend_from_slice(&[
            50_000 + step * 17,
            50_001 + step * 17,
            50_002 + step * 17,
            50_003 + step * 17,
            NL,
        ]);
    }
    // Trigger cross-line false positives that diverge so CopyBackoff exponentially suppresses them.
    for k in 0..10u32 {
        response.extend_from_slice(&[NL, 700, 701, 702, 703, NL, 704, 705, 706, 707, 708]);
        response.extend_from_slice(&[60_000 + k * 9, 60_001 + k * 9, 60_002 + k * 9, NL]);
    }
    (prompt, response)
}

/// Code-edit/echo corpus: realistic 48-line multi-line file with one edited hunk in the middle
/// plus a long single-line >= 32 token schema echoed verbatim.
fn build_code_edit_trace() -> (Vec<u32>, Vec<u32>) {
    let mut block_a = Vec::new();
    for line in 0..32u32 {
        for col in 0..12u32 {
            block_a.push(1_000 + line * 20 + col);
        }
        block_a.push(NL);
    }
    let mut block_b = Vec::new();
    for line in 0..32u32 {
        for col in 0..12u32 {
            block_b.push(2_000 + line * 20 + col);
        }
        block_b.push(NL);
    }
    let long_single_line: Vec<u32> = (3_000..3_056).collect();

    let mut prompt = vec![9_000, NL];
    prompt.extend_from_slice(&block_a);
    prompt.extend_from_slice(&[9_001, 9_002, 9_003, NL]);
    prompt.extend_from_slice(&block_b);
    prompt.extend_from_slice(&long_single_line);
    prompt.push(NL);

    let mut response = Vec::new();
    response.extend_from_slice(&block_a);
    // Small edited hunk between two verbatim multi-line code blocks.
    response.extend_from_slice(&[8_100, 8_101, 8_102, 8_103, NL]);
    response.extend_from_slice(&block_b);
    response.extend_from_slice(&long_single_line);
    response.push(NL);
    (prompt, response)
}

#[test]
fn offline_trace_replay_sota_cuts_prose_waste_and_preserves_code_echo() {
    let (prose_p, prose_r) = build_prose_math_trace();
    let mut legacy_prose = PromptLookupDrafter::new(3);
    let mut sota_prose = PromptLookupDrafter::new(4).with_sota_guards(&[NL], 8, 32);
    let leg_p = replay_pld_trace(&prose_p, &prose_r, &mut legacy_prose, 3);
    let sot_p = replay_pld_trace(&prose_p, &prose_r, &mut sota_prose, 3);

    assert!(
        leg_p.wasted >= 100,
        "prose trace must trigger legacy false positives: {leg_p:?}"
    );
    assert!(
        sot_p.wasted * 2 <= leg_p.wasted,
        "SOTA guards must cut prose/math wasted drafts by >= 50%: legacy={leg_p:?} sota={sot_p:?}"
    );

    let (code_p, code_r) = build_code_edit_trace();
    let mut legacy_code = PromptLookupDrafter::new(3);
    let mut sota_code = PromptLookupDrafter::new(4).with_sota_guards(&[NL], 8, 32);
    let leg_c = replay_pld_trace(&code_p, &code_r, &mut legacy_code, 3);
    let sot_c = replay_pld_trace(&code_p, &code_r, &mut sota_code, 3);

    assert!(
        sot_c.accepted >= 200,
        "code-edit trace must yield substantial accepted PLD tokens: {sot_c:?}"
    );
    assert!(
        sot_c.accepted * 100 >= leg_c.accepted * 98,
        "SOTA guards must preserve >= 98% of code-edit accepted tokens: legacy={leg_c:?} sota={sot_c:?}"
    );
    let prose_waste_cut_pct = 100.0 * (1.0 - (sot_p.wasted as f64) / (leg_p.wasted as f64));
    let code_accept_keep_pct = 100.0 * (sot_c.accepted as f64) / (leg_c.accepted as f64);
    println!(
        "spec_replay_metrics: prose_wasted legacy={} sota={} (cut={:.1}%), code_accepted legacy={} sota={} (keep={:.2}%)",
        leg_p.wasted, sot_p.wasted, prose_waste_cut_pct, leg_c.accepted, sot_c.accepted, code_accept_keep_pct
    );
}

#[test]
fn pld_sota_8_candidate_longest_suffix_crosses_line_and_backoff() {
    // 1. Longest-suffix match picks the earlier site with a longer suffix over a newer edited copy.
    let mut pld = PromptLookupDrafter::new(4).with_sota_guards(&[NL], 8, 32);
    pld.observe(&[
        NL, 20, 21, 22, 23, 1, 2, 3, 4, 5, 6, 7, NL, 40, 41, 1, 2, 3, 4, 99, 98, NL, 20, 21, 22,
        23, 1, 2, 3,
    ]);
    let ext = pld.extend(&[3, 4], 3);
    assert_eq!(ext, vec![5, 6, 7]);

    // 2. Single-line match of length 12 (< 32) without crossing a newline is rejected.
    let mut single_line = PromptLookupDrafter::new(4).with_sota_guards(&[NL], 8, 32);
    single_line.observe(&[NL, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 77, 88]);
    single_line.observe(&[NL, 99, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]);
    assert!(single_line.extend(&[22], 2).is_empty());

    // 3. CopyBackoff skips exponentially on negative edge and resets on >= 32-token match.
    let mut cb = CopyBackoff::new();
    for _ in 0..4 {
        cb.observe_stage(3, 30.0);
    }
    assert!(cb.take());
    cb.observe_copy(6, 0, 40.0, 4);
    assert!(cb.edge() < 0.0);
    assert_eq!(cb.owed(), 1);
    assert!(!cb.take());
    assert!(cb.take());
    cb.observe_copy(6, 0, 40.0, 4);
    assert_eq!(cb.owed(), 2);
    cb.reset_on_long_match();
    assert_eq!(cb.owed(), 0);
    assert_eq!(cb.period(), 1);
}

#[test]
fn round_cost_table_buckets_epoch_moved_and_json_roundtrip() {
    assert_eq!(RoundCostTable::bucket_for(0), 0);
    assert_eq!(RoundCostTable::bucket_for(2_047), 0);
    assert_eq!(RoundCostTable::bucket_for(2_048), 1);
    assert_eq!(RoundCostTable::bucket_for(4_096), 2);
    assert_eq!(RoundCostTable::bucket_for(8_192), 3);
    assert_eq!(RoundCostTable::bucket_for(16_384), 4);
    assert_eq!(RoundCostTable::bucket_for(32_768), ROUND_COST_BUCKETS - 1);

    let mut tbl = RoundCostTable::new(QWEN4_CUDA_PRIOR);
    assert_eq!(
        tbl.observe(3, 1_000, 12.0, 3, false, false),
        RoundCostVerdict::Reseeded
    );
    assert_eq!(
        tbl.observe(3, 1_000, 14.0, 3, false, false),
        RoundCostVerdict::Folded
    );
    assert!(tbl.measured_ms(3, 1_000).is_none());
    assert_eq!(
        tbl.observe(3, 1_000, 13.0, 3, false, false),
        RoundCostVerdict::Folded
    );
    assert!((tbl.measured_ms(3, 1_000).unwrap() - 13.0).abs() < 1e-6);

    // epoch_moved == true rejects contention spike without altering cell EMA.
    assert_eq!(
        tbl.observe(3, 1_000, 95.0, 3, true, false),
        RoundCostVerdict::Contended
    );
    assert_eq!(tbl.dropped_contended(), 1);
    assert!((tbl.measured_ms(3, 1_000).unwrap() - 13.0).abs() < 1e-6);

    // Self-spike (> 3x trusted EMA) rejected as Implausible.
    assert_eq!(
        tbl.observe(3, 1_000, 60.0, 3, false, false),
        RoundCostVerdict::Implausible
    );
    assert_eq!(tbl.dropped_implausible(), 1);

    // Seed width 5 and width 6 in bucket 0, then verify JSON string + file roundtrip.
    for _ in 0..3 {
        assert_ne!(
            tbl.observe(5, 1_000, 16.0, 4, false, false),
            RoundCostVerdict::Implausible
        );
        assert_ne!(
            tbl.observe(6, 1_000, 22.0, 4, false, false),
            RoundCostVerdict::Implausible
        );
    }
    let json = tbl.to_json();
    let parsed = RoundCostTable::from_json(&json).expect("valid JSON roundtrip");
    assert!((parsed.measured_ms(3, 1_000).unwrap() - 13.0).abs() < 1e-4);
    assert!((parsed.measured_ms(5, 1_000).unwrap() - 16.0).abs() < 1e-4);
    assert!((parsed.measured_ms(6, 1_000).unwrap() - 22.0).abs() < 1e-4);
    assert_eq!(parsed.prior(), QWEN4_CUDA_PRIOR);
    assert!(
        RoundCostTable::from_json("{\"version\":99,\"prior\":[1,1,1,1,1,1],\"cells\":[]}")
            .is_none()
    );
    assert!(RoundCostTable::from_json("{bad").is_none());

    // Strict RFC 8259 JSON rejection & unicode-escaped key decoding (m1) + sub-1e-6 float roundtrip (m2).
    assert!(
        RoundCostTable::from_json("{\"version\":1,\"prior\":[1,1,1,1,1,1],\"cells\":[],}")
            .is_none()
    );
    assert!(
        RoundCostTable::from_json("{\"version\":+1,\"prior\":[1,1,1,1,1,1],\"cells\":[]}")
            .is_none()
    );
    assert!(
        RoundCostTable::from_json("{\"version\":01,\"prior\":[1,1,1,1,1,1],\"cells\":[]}")
            .is_none()
    );
    assert!(RoundCostTable::from_json(
        "{\"version\":1,\"version\":1,\"prior\":[1,1,1,1,1,1],\"cells\":[]}"
    )
    .is_none());
    assert!(
        RoundCostTable::from_json("{\"version\":1,\"prior\":[1,1,1,1,1,1,],\"cells\":[]}")
            .is_none()
    );
    assert!(
        RoundCostTable::from_json("{\"version\":1,\"prior\":[+1,1,1,1,1,1],\"cells\":[]}")
            .is_none()
    );
    assert!(
        RoundCostTable::from_json("{\"version\":1,\"prior\":[01,1,1,1,1,1],\"cells\":[]}")
            .is_none()
    );
    let escaped_key_json = "{\"\\u0076ersion\":1,\"\\u0070rior\":[1e-8,1.2,1.3,1.4,1.5,1.6],\"cells\":[[1,0,1e-8,1,3]]}";
    let tiny = RoundCostTable::from_json(escaped_key_json).expect("RFC 8259 escaped keys + 1e-8");
    assert!((tiny.prior()[0] - 1e-8).abs() < 1e-16);
    assert!((tiny.measured_ms(1, 0).unwrap() - 1e-8).abs() < 1e-16);
    let tiny_rt = RoundCostTable::from_json(&tiny.to_json()).expect("roundtrip 1e-8");
    assert_eq!(tiny_rt.prior()[0], 1e-8);
    assert_eq!(tiny_rt.measured_ms(1, 0).unwrap(), 1e-8);

    // Atomic save_to_path in an exclusive per-invocation directory (m3, m6).
    let dir = ExclusiveTestDir::create("round_cost_rt");
    let path = dir.0.join("round_cost_profile.json");
    tbl.save_to_path(&path).expect("save round_cost JSON");
    tbl.save_to_path(&path)
        .expect("atomic overwrite round_cost JSON");
    let loaded = RoundCostTable::load_from_path(&path).expect("load round_cost JSON");
    assert!((loaded.measured_ms(5, 1_000).unwrap() - 16.0).abs() < 1e-4);
    let entries: Vec<_> = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        entries.len(),
        1,
        "no lingering sibling temp files: {entries:?}"
    );
}

#[test]
fn dinkelbach_v2_selects_w5_updates_pld_q_and_enforces_max_mtp_ctx() {
    let mut tbl = RoundCostTable::new(QWEN4_CUDA_PRIOR);
    // Construct a realistic w=6 cliff (e.g. kernel regime jump at M=6) so w=5 is uniquely optimal.
    let measured = [
        (1, 10.0),
        (2, 11.5),
        (3, 13.0),
        (4, 14.5),
        (5, 15.8),
        (6, 22.5),
    ];
    for (w, ms) in measured {
        for _ in 0..3 {
            let v = tbl.observe(w, 1_024, ms, w, false, false);
            assert!(matches!(
                v,
                RoundCostVerdict::Folded | RoundCostVerdict::Reseeded
            ));
        }
    }
    let mut sel = DinkelbachDepthSelector {
        pld_q: 0.90,
        ..Default::default()
    };
    // With 2 high-confidence MTP drafts + 3 PLD drafts (cap=6), w=5 beats w=4 and w=6!
    assert_eq!(
        sel.choose_width_v2(&[0.95, 0.92], 3, 1_024, Some(&tbl), None),
        5
    );
    // With cap=5 (2 MTP + 2 PLD) and no table, w=5 is also selected cleanly.
    assert_eq!(sel.choose_width_v2(&[0.95, 0.92], 2, 1_024, None, None), 5);

    // max_mtp_ctx cutoff forces serial w=1 strictly past the ceiling.
    assert_eq!(
        sel.choose_width_v2(&[0.95, 0.92], 3, 4_096, Some(&tbl), Some(4_096)),
        5
    );
    assert_eq!(
        sel.choose_width_v2(&[0.95, 0.92], 3, 4_097, Some(&tbl), Some(4_096)),
        1
    );

    // Online pld_q EMA reacts to zero-accept PLD rounds by shrinking width back to MTP-only (w=3).
    let q_before = sel.pld_q;
    for _ in 0..10 {
        sel.observe_pld_outcome(3, 0);
    }
    assert!(sel.pld_q < q_before * 0.25);
    assert_eq!(
        sel.choose_width_v2(&[0.95, 0.92], 3, 1_024, Some(&tbl), None),
        3
    );

    // Overflow-safe public count inputs (m4): usize::MAX must never panic/wrap.
    assert_eq!(
        sel.choose_width_v2(&[0.95, 0.92], usize::MAX, 1_024, Some(&tbl), None),
        3
    );
    let mut bo = CopyBackoff::new();
    bo.observe_copy(usize::MAX, usize::MAX, 10.0, 2);
    assert!(bo.edge().is_finite());
}
