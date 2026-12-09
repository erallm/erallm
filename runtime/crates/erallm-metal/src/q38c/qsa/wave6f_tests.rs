//! Wave 6F-1 GPU-free tests: whole-chunk sparse masked dispatch. `sparse_eligible_prefix` vs per-sub-batch
//! `eligible`, CPU mirrors of the exact flat MSL indexing of `k_qsa_pf_mask_w6e` (sub-batch-local `sel`, chunk-local
//! `qmask` / `skip` at `dst_q0`) accumulated over several sub-batches and ONE `k_attn_pf_qsa_masked_w6e` dispatch
//! over `[0, n_elig)`, checked key by key against the `k_attn_pf_qsa_g` key set, plus host fail-fast anchors.

use super::wave6e::*;
use super::wave6e_tests::{baseline_keys, kernel_visible, lcg_sel};
use crate::prefill::{PREFILL_M_MAX, QSA_PF_SUB};
use std::collections::BTreeSet;

const GARBAGE_QM: u32 = 0xDEAD_BEEF;

#[test]
fn eligible_prefix_cases() {
    for (pos, mt, want) in [
        (0, 2048, 2048),
        (0, 4096, 4096),
        (2048, 2048, 2048),
        (4096, 2048, 2048),
        (4096, 4096, 4096),
        (6144, 2048, 2048),
        (6144, 4096, 2048),
        (7680, 2048, 512),
        (7680, 4096, 512),
        (8160, 64, 0),
        (8160, 2048, 0),
        (8192, 2048, 0),
        (8192, 4096, 0),
        (16384, 2048, 0),
        (0, 100, 100),
        (0, 200, 200),
        (8092, 100, 100),
        (8100, 100, 64),
        (7992, 300, 192),
        (8000, 200, 192),
        (8191, 1, 1),
        (8191, 2, 0),
        (usize::MAX, 2048, 0),
    ] {
        assert_eq!(sparse_eligible_prefix(pos, mt), want, "pos={pos} mt={mt}");
    }
}

/// Sub-batch `sub_off` is inside the prefix iff the Wave 6E-1 per-sub-batch `eligible` held (no row changes path).
#[test]
fn eligible_prefix_matches_per_sub_batch_eligibility() {
    for pos in (0..=8400).step_by(7).chain(8100..8200) {
        for mt in [1, 2, 63, 64, 65, 100, 128, 200, 257, 1000, 2048, 4096] {
            let n = sparse_eligible_prefix(pos, mt);
            assert!(n <= mt && n <= W6E_MASK_ROWS && (n == mt || n % QSA_PF_SUB == 0));
            for sub_off in (0..mt).step_by(QSA_PF_SUB) {
                let sub_m = (mt - sub_off).min(QSA_PF_SUB);
                assert_eq!(
                    sub_off < n,
                    eligible(pos, sub_off, sub_m),
                    "pos={pos} mt={mt} sub_off={sub_off}"
                );
            }
            assert!(n == 0 || eligible(pos, 0, n));
        }
    }
}

/// CPU mirror of one `k_qsa_pf_mask_w6e` dispatch (`cfg = (sub_off, sub_m, dst_q0, 0)`, `ctl[0] = pos`), flat
/// buffers sized exactly like the scratch (`s.isel` = `QSA_PF_SUB x topk`). Returns the `sel` rows it read.
fn mask_dispatch(
    pos: usize,
    (sub_off, sub_m, dst_q0): (usize, usize, usize),
    topk: usize,
    sel0: &[u32],
    qmask: &mut [u32],
    skip: &mut [u8],
) -> BTreeSet<usize> {
    let mut read = BTreeSet::new();
    for tqx in 0..sub_m.div_ceil(W6E_BQ) {
        let (q0, npw) = (tqx * W6E_BQ, W6E_NPW);
        let (q_rows, pos0) = (W6E_BQ.min(sub_m - q0), pos + sub_off + q0);
        let mut tm = vec![0u32; W6E_BQ * npw];
        for r in 0..q_rows {
            let p = pos0 + r;
            let (qc_full, qc) = ((p + 1) / 4, ((p + 1) / 4).min(npw * 32));
            if qc_full > topk {
                read.insert(q0 + r);
                for k in 0..topk {
                    let pl = sel0[(q0 + r) * topk + k] as usize;
                    if pl < qc {
                        tm[r * npw + (pl >> 5)] |= 1 << (pl & 31);
                    }
                }
            } else {
                for w in 0..npw {
                    let b0 = 32 * w;
                    tm[r * npw + w] = if qc >= b0 + 32 {
                        u32::MAX
                    } else if qc > b0 {
                        (1 << (qc - b0)) - 1
                    } else {
                        0
                    };
                }
            }
        }
        for (i, &v) in tm.iter().enumerate() {
            if i / npw < q_rows {
                qmask[(dst_q0 + q0 + i / npw) * npw + i % npw] = v;
            }
        }
        for kb in 0..W6E_SKIP_STRIDE {
            let (w, sh, k_lo, k_hi) =
                (kb >> 2, (kb & 3) * 8, kb * W6E_BK, kb * W6E_BK + W6E_BK - 1);
            let any = (0..q_rows).any(|r| {
                let (p, tail0) = (pos0 + r, 4 * ((pos0 + r + 1) / 4));
                (tm[r * npw + w] >> sh) & 0xFF != 0 || (tail0 <= p && tail0 <= k_hi && p >= k_lo)
            });
            skip[(dst_q0 / W6E_BQ + tqx) * W6E_SKIP_STRIDE + kb] = any as u8;
        }
    }
    read
}

/// Host loop of `prefill_attn_pf_qsa` (Wave 6F-1 / 6J-1 dense/sparse split) over chunk `[pos, pos + mt)`,
/// skipping indexer + mask on `[0, n_dense)` (`is_sparse = 0`), then ONE sparse masked dispatch over
/// `[n_dense, n_elig)` (`sub_off = n_dense, is_sparse = 1`); every visible key must equal `baseline_keys`.
fn check_whole_chunk(pos: usize, mt: usize, topk: usize, seed: u64) -> usize {
    let n_elig = sparse_eligible_prefix(pos, mt);
    let n_dense = dense_prefix_for(pos, n_elig, topk);
    assert!(n_dense <= n_elig && (n_dense == n_elig || n_dense % W6E_BQ == 0));
    let mut qmask = vec![GARBAGE_QM; W6E_QMASK_BYTES / 4];
    let mut skip = vec![1u8; W6E_SKIP_BYTES];
    let mut sels: Vec<Vec<u32>> = Vec::new(); // chunk row -> its top-k (empty for dense rows)
    for sub_off in (0..mt).step_by(QSA_PF_SUB) {
        let sub_m = (mt - sub_off).min(QSA_PF_SUB);
        let sparse_at = |t: usize| (pos + sub_off + t + 1) / 4 > topk;
        let t0s = (0..sub_m).find(|&t| sparse_at(t));
        if sub_off < n_dense {
            assert!(t0s.is_none(), "dense prefix row must never be sparse");
            for _ in 0..sub_m {
                sels.push(Vec::new());
            }
            continue;
        }
        let mut isel = vec![0u32; QSA_PF_SUB * topk];
        for t in 0..sub_m {
            let sel = match t0s {
                Some(t0) if t >= t0 => lcg_sel(
                    seed + (sub_off + t) as u64,
                    (pos + sub_off + t + 1) / 4,
                    topk,
                ),
                _ => Vec::new(),
            };
            isel[t * topk..t * topk + sel.len()].copy_from_slice(&sel);
            sels.push(sel);
        }
        if sub_off >= n_elig {
            continue;
        }
        let read = mask_dispatch(
            pos,
            (sub_off, sub_m, sub_off),
            topk,
            &isel,
            &mut qmask,
            &mut skip,
        );
        let want: BTreeSet<usize> = t0s.map_or(0..0, |t0| t0..sub_m).collect();
        assert_eq!(read, want, "sel rows read: pos={pos} sub_off={sub_off}");
    }
    // Dense prefix [0, n_dense): dispatched with is_sparse = 0, never touches qmask/skip.
    let none = [0u32; W6E_NPW];
    for r in 0..n_dense {
        let row_pos = pos + r;
        let want = baseline_keys(row_pos, topk, &sels[r]);
        for col in 0..=(pos + n_dense - 1) {
            assert_eq!(
                kernel_visible(row_pos, col, false, &none),
                want.contains(&col),
                "dense prefix pos={pos} row={r} col={col} topk={topk}"
            );
        }
    }
    assert!(
        qmask[..n_dense * W6E_NPW].iter().all(|&w| w == GARBAGE_QM),
        "dense prefix qmask untouched"
    );
    // Sparse suffix [n_dense, n_elig): dispatched with cfg = (n_dense, mt, n_elig - n_dense, 1).
    let n_sparse = n_elig - n_dense;
    for tqx in 0..n_sparse.div_ceil(W6E_BQ) {
        let (q0, sub_off) = (tqx * W6E_BQ, n_dense);
        let q_rows = W6E_BQ.min(n_sparse - q0);
        let t0 = sub_off + q0;
        let pos0 = pos + t0;
        let (pos_hi, skip_row) = (pos0 + q_rows - 1, (t0 / W6E_BQ) * W6E_SKIP_STRIDE);
        let kb_lim = pos_hi / W6E_BK + 1;
        let mut seen = vec![false; W6E_SKIP_STRIDE];
        for lr in 0..W6E_BQ {
            let qm_off = (t0 + lr.min(q_rows - 1)) * W6E_NPW;
            assert!(qm_off < n_elig * W6E_NPW, "reads only rows the masks wrote");
            if lr >= q_rows {
                continue;
            }
            let (t, row_pos) = (t0 + lr, pos0 + lr);
            let qm: &[u32; W6E_NPW] = qmask[qm_off..qm_off + W6E_NPW].try_into().unwrap();
            assert!(qm.iter().all(|&w| w != GARBAGE_QM), "row {t} overwritten");
            let want = baseline_keys(row_pos, topk, &sels[t]);
            for col in 0..=pos_hi {
                let kb = col / W6E_BK;
                let got = kb < kb_lim
                    && skip[skip_row + kb] != 0
                    && kernel_visible(row_pos, col, true, qm);
                assert_eq!(
                    got,
                    want.contains(&col),
                    "pos={pos} row={t} col={col} topk={topk}"
                );
                seen[kb] |= got;
            }
        }
        for (kb, &s) in seen.iter().enumerate() {
            assert_eq!(
                skip[skip_row + kb] != 0,
                s,
                "skip[{}][{kb}] pos={pos}",
                t0 / W6E_BQ
            );
        }
    }
    assert!(
        skip[n_elig.div_ceil(W6E_BQ) * W6E_SKIP_STRIDE..]
            .iter()
            .all(|&s| s == 1),
        "tiles past n_elig untouched"
    );
    n_elig
}

#[test]
fn dense_prefix_split_cases() {
    assert_eq!(dense_prefix_for(0, 4096, 512), 2048);
    assert_eq!(dense_prefix_for(1984, 228, 512), 64);
    assert_eq!(dense_prefix_for(2048, 2048, 512), 0);
    assert_eq!(dense_prefix_for(0, 4096, 10), 0);
    assert_eq!(dense_prefix_for(8000, 192, 2048), 192);
    assert_eq!(dense_prefix_for(0, 0, 512), 0);
}

#[test]
fn mixed_chunk_dense_straddling_and_sparse_sub_batches_share_one_dispatch() {
    // topk 512: pos <= 2050 dense. sub_off 0 = 1984..2047 dense-only (t0s None), 64 = 2048..2111 straddles
    // (t0 = 3), 128 = 2112..2175 fully sparse, 192 = 36-row partial tail.
    assert_eq!(check_whole_chunk(1984, 228, 512, 11), 228);
    assert_eq!(check_whole_chunk(1984, 192, 512, 12), 192);
    // Straddling the 8192-key limit: rows [0, 192) masked, [192, 300) stay on k_attn_pf_qsa_g.
    assert_eq!(check_whole_chunk(8192 - 200, 300, 512, 13), 192);
    assert_eq!(check_whole_chunk(8192 - 100, 100, 512, 14), 100);
    assert_eq!(check_whole_chunk(8192, 64, 512, 15), 0);
}

#[test]
fn full_2048_row_chunk_fills_every_mask_row_and_skip_tile() {
    assert_eq!(
        check_whole_chunk(2048, PREFILL_M_MAX, 32, 21),
        W6E_MASK_ROWS
    );
    assert_eq!(check_whole_chunk(0, PREFILL_M_MAX, 4, 22), W6E_MASK_ROWS);
}

/// Host fail-fast contract of the two Wave 6E dispatches (panics, never a silent fallback).
#[test]
fn host_dispatch_contract_anchors() {
    let h = include_str!("../eng/enc_wave6e.rs");
    for needle in [
        "return Err(format!(\"{} is off\", w6e::ENV_W6E_QSA_MASKED));",
        "return Err(format!(\"pipeline `{n}` missing\"));",
        "(qm.length() as usize) < want_qm || (sk.length() as usize) < want_sk",
        "!(1..=crate::prefill::QSA_PF_SUB).contains(&sub_m) || sub_off % W6E_BQ != 0",
        "end_rows > W6E_MASK_ROWS || !w6e::eligible(pos, sub_off, sub_m)",
        "let cfg_m = [sub_off as u32, sub_m as u32, sub_off as u32, 0u32];",
        "!w6e::eligible(pos, sub_off, rows) || sub_off + rows > mt",
        "sparse && (sub_off != 0 || rows > s.w6e.mask_rows || rows > W6E_MASK_ROWS)",
        "let cfg_a = [sub_off as u32, mt as u32, rows as u32, sparse as u32];",
        "qmask: Some(zbuf(dev, qm_bytes)),",
        "skip: Some(zbuf(dev, sk_bytes)),",
        "Err(why) => fail(why),",
    ] {
        assert!(h.contains(needle), "{needle}");
    }
    assert_eq!(h.matches("Err(why) => fail(why),").count(), 2);
    assert_eq!(h.matches("refusing to fall back").count(), 2);
    // Index bounds: `sel` stays sub-batch-local (64 rows), qmask / skip are chunk-sized.
    assert_eq!(index_bounds((16, 2, 256), 32768, 1 << 26, 64), Ok(()));
    assert!(index_bounds((16, 2, 256), 32768, (1 << 26) + 1, 64)
        .unwrap_err()
        .contains("sel"));
}
