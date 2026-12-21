//! Wave 6E-1 GPU-free tests: simdgroup fragment layout (CPU MMA emulation of the kernel's exact smem / register index
//! formulas), qmask / skip / masking semantics vs the `k_attn_pf_qsa_g` key set (dense / sparse / mixed boundary
//! around `pos = 2047..2052`, max-KV edge), toggle / preflight / open checks, and checked `u128` bounds.

use super::wave6e::*;
use std::collections::BTreeSet;

const HD: usize = W6E_HD;
const LDK: usize = W6E_BK + 8;
const LDV: usize = HD + 8;

/// `w6e_coord(lane)` = `(fn, fm)`.
fn coord(lane: usize) -> (usize, usize) {
    let qid = lane >> 2;
    (
        (qid & 2) * 2 + (lane & 1) * 2,
        (qid & 4) + ((lane >> 1) & 3),
    )
}

/// 8x8 tile from per-lane `float2` fragments.
fn gather(frag: &[[f64; 2]; 32]) -> [[f64; 8]; 8] {
    let mut m = [[f64::NAN; 8]; 8];
    for (lane, v) in frag.iter().enumerate() {
        let (n, r) = coord(lane);
        m[r][n] = v[0];
        m[r][n + 1] = v[1];
    }
    m
}

/// `simdgroup_multiply_accumulate(D, A, B, C)` on fragments (A, B, C, D in the same layout).
fn mma(d: &mut [[f64; 2]; 32], a: &[[f64; 2]; 32], b: &[[f64; 2]; 32]) {
    let (am, bm, cm) = (gather(a), gather(b), gather(d));
    for (lane, v) in d.iter_mut().enumerate() {
        let (n, r) = coord(lane);
        for j in 0..2 {
            v[j] = cm[r][n + j] + (0..8).map(|k| am[r][k] * bm[k][n + j]).sum::<f64>();
        }
    }
}

#[test]
fn fragment_coords_are_a_bijection_with_row_lanes_xor_1_and_8() {
    let mut seen = [[false; 8]; 8];
    for lane in 0..32 {
        let (n, r) = coord(lane);
        assert!(n % 2 == 0 && n < 8 && r < 8);
        for j in 0..2 {
            assert!(!seen[r][n + j], "lane {lane} duplicates ({r}, {})", n + j);
            seen[r][n + j] = true;
        }
        let row: BTreeSet<usize> = [lane, lane ^ 1, lane ^ 8, lane ^ 9].into();
        let same: BTreeSet<usize> = (0..32).filter(|&l| coord(l).1 == r).collect();
        assert_eq!(
            row, same,
            "row {r}: shuffle_xor 1 / 8 must span exactly its 4 lanes"
        );
    }
    assert!(seen.iter().flatten().all(|&s| s));
}

/// One simdgroup (`warp`) of one block through the kernel's exact index formulas: Q prologue scratch -> `Qfrag`,
/// `K^T` staging -> S, P -> `V` staging -> O, and the epilogue's `d = 8 id + sn`; compared with direct math.
#[test]
fn simdgroup_qk_and_pv_index_formulas_match_dense_math() {
    let val = |a: usize, b: usize, s: usize| ((a * 31 + b * 17 + s * 7) % 23) as f64 / 8.0 - 1.0;
    let warp = 5usize;
    let q = |r: usize, d: usize| val(r, d, 1);
    let k = |key: usize, d: usize| val(key, d, 2);
    let v = |key: usize, d: usize| val(key, d, 3);
    // Q prologue pass p = warp >> 1 stages tile rows 16 p .. 16 p + 15 in qs[rr * HD + d].
    let p = warp >> 1;
    let qs: Vec<f64> = (0..16 * HD).map(|i| q(16 * p + i / HD, i % HD)).collect();
    let mut ks = vec![0.0; HD * LDK];
    let mut vs = vec![0.0; W6E_BK * LDV];
    for i in 0..W6E_BK * (HD / 8) {
        let (r, c8) = (i % W6E_BK, i / W6E_BK);
        for e in 0..8 {
            ks[(8 * c8 + e) * LDK + r] = k(r, 8 * c8 + e);
        }
        let (r, c8) = (i / (HD / 8), i % (HD / 8));
        for e in 0..8 {
            vs[r * LDV + 8 * c8 + e] = v(r, 8 * c8 + e);
        }
    }
    let mut s = vec![[[0.0; 2]; 32]; 4];
    for dd in 0..HD / 8 {
        let mut qf = [[0.0; 2]; 32];
        let mut kf = vec![[[0.0; 2]; 32]; 4];
        for lane in 0..32 {
            let (sn, sm) = coord(lane);
            let rq = ((warp & 1) * 8 + sm) * HD + sn;
            qf[lane] = [qs[rq + 8 * dd], qs[rq + 8 * dd + 1]];
            let kbase = sm * LDK + sn + 8 * dd * LDK;
            for (kt, f) in kf.iter_mut().enumerate() {
                f[lane] = [ks[kbase + 8 * kt], ks[kbase + 8 * kt + 1]];
            }
        }
        for kt in 0..4 {
            mma(&mut s[kt], &qf, &kf[kt]);
        }
    }
    for lane in 0..32 {
        let (sn, sm) = coord(lane);
        let row = 8 * warp + sm;
        for kt in 0..4 {
            for j in 0..2 {
                let key = 8 * kt + sn + j;
                let want: f64 = (0..HD).map(|d| q(row, d) * k(key, d)).sum();
                assert!((s[kt][lane][j] - want).abs() < 1e-9, "S[{row}][{key}]");
            }
        }
    }
    // O += P V with P = S (fragment layout reused as the A operand).
    for id in 0..HD / 8 {
        let mut o = [[0.0; 2]; 32];
        for kt in 0..4 {
            let mut vf = [[0.0; 2]; 32];
            for (lane, f) in vf.iter_mut().enumerate() {
                let (sn, sm) = coord(lane);
                let vb = sm * LDV + sn + 8 * id + 8 * kt * LDV;
                *f = [vs[vb], vs[vb + 1]];
            }
            mma(&mut o, &s[kt], &vf);
        }
        for (lane, ov) in o.iter().enumerate() {
            let (sn, sm) = coord(lane);
            let row = 8 * warp + sm;
            for j in 0..2 {
                let d = 8 * id + sn + j;
                let want: f64 = (0..W6E_BK)
                    .map(|key| (0..HD).map(|dd| q(row, dd) * k(key, dd)).sum::<f64>() * v(key, d))
                    .sum();
                assert!(
                    (ov[j] - want).abs() < 1e-6 * want.abs().max(1.0),
                    "O[{row}][{d}]"
                );
            }
        }
    }
}

#[test]
fn shared_tile_and_q_scratch_fit_20_kib() {
    let smem_u16 = HD * LDK;
    assert_eq!(2 * smem_u16, 20_480);
    // Total kernel TG memory: `KVw` (20,480 B, well inside 32 KiB limit).
    assert!(2 * smem_u16 <= 32 * 1024);
    assert!(W6E_BK * LDV <= smem_u16, "V tile aliases the K^T tile");
    assert!(
        4 * (16 * HD + HD + 8) <= 2 * smem_u16,
        "Q prologue scratch aliases the tile"
    );
    assert!((8 * (HD / 8 - 1) + 7) * LDK + W6E_BK - 1 < smem_u16);
    assert_eq!((LDV * 2) % 16, 0, "uint4 V row stores stay 16 B aligned");
    assert_eq!(4 * W6E_BQ * W6E_NPW, 16 * 1024, "mask builder TG atomics");
    assert_eq!(W6E_MAX_M, 4096);
    assert_eq!((W6E_QMASK_BYTES, W6E_SKIP_BYTES), (1024 * 1024, 16 * 1024));
    assert_eq!((W6E_MASK_ROWS, W6E_SKIP_TILES), (4096, 64));
    assert_eq!(qmask_bytes_for(256), Some(256 * 64 * 4));
    assert_eq!(skip_bytes_for(256), Some(4 * 256));
    assert_eq!(qmask_bytes_for(4096), Some(1024 * 1024));
    assert_eq!(skip_bytes_for(4096), Some(16 * 1024));
    assert_eq!(qmask_bytes_for(usize::MAX), None);
    assert_eq!(skip_bytes_for(usize::MAX), None);
}

/// `k_attn_pf_qsa_g` key list of position `pos` (dense = every key `<= pos`; sparse = selected pools + tail).
pub(super) fn baseline_keys(pos: usize, topk: usize, sel: &[u32]) -> BTreeSet<usize> {
    let qc = (pos + 1) / 4;
    if qc <= topk {
        return (0..=pos).collect();
    }
    let mut s: BTreeSet<usize> = sel[..topk]
        .iter()
        .flat_map(|&p| (0..4).map(move |j| 4 * p as usize + j))
        .collect();
    s.extend(4 * qc..=pos);
    s
}

/// CPU mirror of `k_qsa_pf_mask_w6e` for one tile (`pos0` = position of tile row 0).
fn build_tile(pos0: usize, topk: usize, sels: &[Vec<u32>]) -> (Vec<[u32; W6E_NPW]>, Vec<u8>) {
    let mut qm = vec![[0u32; W6E_NPW]; sels.len()];
    for (r, sel) in sels.iter().enumerate() {
        let pos = pos0 + r;
        let (qc_full, qc) = ((pos + 1) / 4, ((pos + 1) / 4).min(W6E_NPW * 32));
        if qc_full > topk {
            for &p in &sel[..topk] {
                if (p as usize) < qc {
                    qm[r][p as usize >> 5] |= 1 << (p & 31);
                }
            }
        } else {
            for w in 0..W6E_NPW {
                let b0 = 32 * w;
                qm[r][w] = if qc >= b0 + 32 {
                    u32::MAX
                } else if qc > b0 {
                    (1 << (qc - b0)) - 1
                } else {
                    0
                };
            }
        }
    }
    let skip = (0..W6E_SKIP_STRIDE)
        .map(|kb| {
            let (w, sh, lo, hi) = (kb >> 2, (kb & 3) * 8, kb * W6E_BK, kb * W6E_BK + W6E_BK - 1);
            let any = (0..sels.len()).any(|r| {
                let (pos, tail0) = (pos0 + r, 4 * ((pos0 + r + 1) / 4));
                (qm[r][w] >> sh) & 0xFF != 0 || (tail0 <= pos && tail0 <= hi && pos >= lo)
            });
            any as u8
        })
        .collect();
    (qm, skip)
}

/// CPU mirror of the attention kernel's element mask (one `qm_byte` per block, bit `(col - c0) / 4`).
pub(super) fn kernel_visible(
    row_pos: usize,
    col: usize,
    sparse: bool,
    qm: &[u32; W6E_NPW],
) -> bool {
    let (kb, c0, tail0) = (col / W6E_BK, col / W6E_BK * W6E_BK, 4 * ((row_pos + 1) / 4));
    let qm_byte = if sparse {
        (qm[kb >> 2] >> ((kb & 3) * 8)) & 0xFF
    } else {
        0xFF
    };
    let mut vis = col <= row_pos;
    if vis && sparse && col < tail0 {
        vis = (qm_byte >> ((col - c0) >> 2)) & 1 != 0;
    }
    vis
}

/// Distinct pools `< qc` (the top-k contract), deterministic LCG.
pub(super) fn lcg_sel(seed: u64, qc: usize, topk: usize) -> Vec<u32> {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut out = BTreeSet::new();
    while out.len() < topk.min(qc) {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.insert(((x >> 33) % qc as u64) as u32);
    }
    let mut v: Vec<u32> = out.into_iter().collect();
    v.resize(topk, u32::MAX); // never read for rows with qc <= topk
    v
}

/// One tile: every key of every row matches the baseline set, and `skip` is exact (set iff some row sees the block).
fn check_tile(pos0: usize, rows: usize, topk: usize, seed: u64) {
    let sels: Vec<Vec<u32>> = (0..rows)
        .map(|r| lcg_sel(seed + r as u64, ((pos0 + r + 1) / 4).max(1), topk))
        .collect();
    let sparse = (0..rows).any(|r| (pos0 + r + 1) / 4 > topk);
    let (qm, skip) = build_tile(pos0, topk, &sels);
    let pos_hi = pos0 + rows - 1;
    let mut seen = vec![false; pos_hi / W6E_BK + 1];
    for r in 0..rows {
        let want = baseline_keys(pos0 + r, topk, &sels[r]);
        for col in 0..=pos_hi {
            let kb = col / W6E_BK;
            let got = (!sparse || skip[kb] != 0) && kernel_visible(pos0 + r, col, sparse, &qm[r]);
            assert_eq!(
                got,
                want.contains(&col),
                "pos0={pos0} row={r} col={col} topk={topk}"
            );
            seen[kb] |= got;
        }
    }
    if sparse {
        for (kb, &s) in seen.iter().enumerate() {
            assert_eq!(skip[kb] != 0, s, "skip[{kb}] pos0={pos0} topk={topk}");
        }
        assert!(skip[seen.len()..].iter().all(|&s| s == 0));
    }
}

#[test]
fn mask_semantics_match_qsa_g_at_dense_sparse_boundary() {
    // topk = 512: rows with pos <= 2050 are dense, pos >= 2051 sparse; 2047..2052 straddle both.
    for pos0 in [2047, 2048, 2049, 2050, 2051, 2052] {
        check_tile(pos0, 1, 512, pos0 as u64);
    }
    for (pos0, rows) in [(2000, 64), (2016, 64), (2040, 13), (2051, 64), (1987, 64)] {
        check_tile(pos0, rows, 512, 7 + pos0 as u64);
    }
}

#[test]
fn mask_semantics_match_qsa_g_small_budgets_and_max_kv_edge() {
    for topk in [1usize, 2, 4, 7, 32] {
        for pos0 in [0usize, 3, 4, 5, 30, 31, 32, 33, 127, 500] {
            check_tile(pos0, 64, topk, (topk * 1000 + pos0) as u64);
        }
    }
    let last = W6E_QSA_MASKED_MAX_KV - W6E_BQ;
    check_tile(last, 64, 512, 99);
    check_tile(last, 64, 2047, 98);
    check_tile(W6E_QSA_MASKED_MAX_KV - 1, 1, 512, 97);
    assert!(eligible(last, 0, 64) && !eligible(last + 1, 0, 64));
}

#[test]
fn dense_dispatch_is_exact_causal() {
    let none = [0u32; W6E_NPW];
    for row_pos in [0usize, 1, 31, 32, 2050, 8191] {
        for col in 0..(row_pos + 40).min(8192) {
            assert_eq!(kernel_visible(row_pos, col, false, &none), col <= row_pos);
        }
    }
}

#[test]
fn eligibility_threshold_and_overflow() {
    assert!(eligible(0, 0, 1) && eligible(8191, 0, 1) && eligible(4096, 4032, 64));
    assert!(!eligible(8192, 0, 1) && !eligible(4096, 4033, 64) && !eligible(0, 0, 0));
    assert!(!eligible(usize::MAX, 1, 1) && !eligible(1, usize::MAX, 1));
}

fn env<'a>(
    pairs: &'a [(&'a str, &'a str)],
) -> impl Fn(&str) -> Result<String, std::env::VarError> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
            .ok_or(std::env::VarError::NotPresent)
    }
}

#[test]
fn toggle_is_strict_raw() {
    assert_eq!(parse_toggle(Err(std::env::VarError::NotPresent)), Ok(false));
    for (v, want) in [("", Ok(false)), ("0", Ok(false)), ("1", Ok(true))] {
        assert_eq!(parse_toggle(Ok(v.into())).map_err(|_| ()), want);
    }
    for bad in [" 1", "1 ", "true", "2", "01", "0 "] {
        assert!(parse_toggle(Ok(bad.into())).is_err(), "{bad:?}");
    }
}

#[test]
fn preflight_rejects_conflicts_only_when_on() {
    let on = (ENV_W6E_QSA_MASKED, "1");
    assert_eq!(preflight_env(env(&[on]), None), Ok(true));
    assert_eq!(
        preflight_env(env(&[on, ("Q38_MEGA", "0"), ("Q38_FUSE", "1")]), Some(true)),
        Ok(true)
    );
    for bad in [
        ("ERALLM_METAL_QSA_PF_UNION", "1"),
        ("Q38_PREFILL_PF", "0"),
        ("Q38_MEGA", "1"),
        ("Q38_FUSE", "0"),
        ("Q38_BMAX", "x"),
    ] {
        let e = preflight_env(env(&[on, bad]), None).unwrap_err();
        assert!(
            e.starts_with(ENV_W6E_QSA_MASKED) || bad.0 == "ERALLM_METAL_QSA_PF_UNION",
            "{e}"
        );
        assert_eq!(
            preflight_env(env(&[bad]), None),
            Ok(false),
            "off ignores {bad:?}"
        );
    }
    let e = preflight_env(env(&[on]), Some(false)).unwrap_err();
    assert!(e.contains("already latched"), "{e}");
    assert!(preflight_env(env(&[(ENV_W6E_QSA_MASKED, "yes")]), None).is_err());
}

#[test]
fn shape_and_u128_bounds() {
    for cfg in [
        crate::model_cfg::ModelCfg::qwen4_35b(),
        crate::model_cfg::ModelCfg::qwen38_125b(),
    ] {
        let sh = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot);
        assert_eq!(validate_shape(sh, 32768, 512), Ok(()));
        assert_eq!(index_bounds((sh.0, sh.1, sh.2), 32768, 512, 4096), Ok(()));
        let got = open_check_at(
            true,
            &cfg,
            (512, 0),
            (32768, 512),
            env(&[(ENV_W6E_QSA_MASKED, "1")]),
            None,
            None,
        );
        assert_eq!(got, Ok(Some(0)));
        let got = open_check_at(
            true,
            &cfg,
            (512, 0),
            (32768, 512),
            env(&[("Q38_BMAX", "16")]),
            None,
            None,
        );
        assert!(got.is_err(), "open re-reads the toggle: unset now -> Err");
        let pinned = env(&[(ENV_W6E_QSA_MASKED, "1"), ("Q38_BMAX", "16")]);
        assert_eq!(
            open_check_at(true, &cfg, (512, 0), (32768, 512), &pinned, None, None),
            Ok(Some(16))
        );
        assert_eq!(
            open_check_at(true, &cfg, (512, 0), (32768, 512), &pinned, None, Some(3)),
            Ok(Some(3))
        );
        assert_eq!(
            open_check_at(false, &cfg, (512, 0), (0, 0), env(&[]), Some(false), None),
            Ok(None)
        );
        let e = open_check_at(true, &cfg, (512, 0), (32768, 0), &pinned, None, None).unwrap_err();
        assert!(e.contains("unsupported model shape"), "{e}");
    }
    assert!(validate_shape((16, 2, 128, 64), 1, 1).is_err());
    assert!(validate_shape((16, 3, 256, 64), 1, 1).is_err());
    assert!(
        validate_shape((0, 2, 256, 64), 1, 1).is_err()
            && validate_shape((16, 0, 256, 64), 1, 1).is_err()
    );
    assert!(
        validate_shape((16, 2, 256, 32), 1, 1).is_err()
            && validate_shape((16, 2, 256, 64), 0, 1).is_err()
    );
    // proj: rows * ASTR (16 heads: 2*16*256 + 2*2*256 = 9216) crosses 2^32 between 466,033 and 466,034 rows.
    let lim = (1u128 << 32) / 9216;
    assert_eq!(index_bounds((16, 2, 256), 32768, 512, lim as usize), Ok(()));
    let e = index_bounds((16, 2, 256), 32768, 512, lim as usize + 1).unwrap_err();
    assert!(e.contains("proj"), "{e}");
    let e = index_bounds((16, 2, 256), 1 << 30, 512, 64).unwrap_err();
    assert!(e.contains("kc / vc"), "{e}");
    for huge in [
        index_bounds((usize::MAX, usize::MAX, usize::MAX), 1, 1, usize::MAX),
        index_bounds((16, 2, 256), usize::MAX, usize::MAX, usize::MAX),
    ] {
        assert!(huge.is_err(), "checked u128, never a panic / wrap");
    }
    assert!(index_bounds((16, 2, 256), 32768, 1 << 27, 64)
        .unwrap_err()
        .contains("sel"));
}

/// Open ordering: env preflight before the reap / locks; shape + bounds under the lock before any q38c global is
/// mutated; the bind before `promote_ready`; the `Q38_BMAX` joins the RAII pin; both dispatch hooks precede baseline.
#[test]
fn open_and_dispatch_ordering() {
    let pa = include_str!("../../backend/prefill_auto.rs");
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(
        pa.contains("crate::qsa::wave6e::preflight_env(")
            && pao.contains("crate::qsa::wave6e::open_check_at(")
            && pao.contains("w6.bmax_raw.or(hc_bmax)")
    );
    let step = include_str!("../../backend/step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (pre, reap) = (
        lb.find("preflight_metal_open(spec.prefill_m)?").unwrap(),
        lb.find("reap_quarantined_devices();").unwrap(),
    );
    assert!(pre < reap);
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()
        ..step.find("pub(crate) fn preflight_qsa_env(").unwrap()];
    let at = |s: &str| lu.find(s).unwrap_or_else(|| panic!("{s}"));
    let (lock, chk, mark, pin, bind, ready) = (
        at("METAL_OPEN_LOCK"),
        at("resolve_prefill_open("),
        at("locked.profile.mark_entering_load("),
        at("BmaxPinGuard::pin(w6.bmax_raw)"),
        at("try_bind_prefill_waves_tri(&mut pf_tri)?;"),
        at("locked.profile.promote_ready(verified_profile);"),
    );
    assert!(lock < chk && chk < mark && mark < pin && pin < bind && bind < ready);
    let pf = include_str!("../eng/enc_prefill.rs");
    let at = |s: &str| pf.find(s).unwrap_or_else(|| panic!("{s}"));
    let (dense, base_dense) = (
        at("if self.w6e_attn(s, ly, pos, mt) {"),
        at("let kd = akn(ly.idx, \"k_attn_pf_dense\");"),
    );
    // Wave 6F-1 / 6L-1: n_elig + n_dense before fused indexer; dense prefix skips indexer/mask and runs
    // is_sparse = 0; sparse eligible suffix [n_dense, n_elig) uses fused MMA score + radix topk->qmask + skip;
    // rows >= n_elig stay on the legacy sub-batch loop.
    let (n_elig, n_dense, fused_ix, sub_loop, topk) = (
        at("crate::qsa::wave6e::sparse_eligible_prefix(pos, mt)"),
        at("crate::qsa::wave6e::dense_prefix_for(pos, n_elig, ix_topk)"),
        at("crate::qsa::wave6e::encode_fused_ix("),
        at("for sub_off in (0..mt).step_by(crate::prefill::QSA_PF_SUB) {"),
        at("e.set_buffer(1, Some(&s.isel), (4 * t0 * ix_topk) as u64);"),
    );
    let (union, mixed_disp, dense_disp, g_def) = (
        at("if !self.w3_pf_attn("),
        at("self.w6e_attn_mixed(s, ly, pos, mt, (n_elig, n_dense));"),
        at("self.w6e_attn_dispatch(s, ly, pos, mt, (0, n_dense), false);"),
        at("pub(super) fn pf_qsa_g_rows("),
    );
    assert!(dense < base_dense && base_dense < n_elig);
    assert!(
        n_elig < n_dense
            && n_dense < fused_ix
            && fused_ix < sub_loop
            && sub_loop < topk
            && topk < union
            && union < mixed_disp
            && mixed_disp < dense_disp
            && dense_disp < g_def
    );
    assert!(pf.contains("if sub_off < n_elig {\n                continue;\n            }"));
    assert_eq!(pf.matches("self.w6e_attn_dispatch(").count(), 2);
    assert!(
        pf.contains("let n_elig = if s.w6e.on {"),
        "0 eligible rows when off"
    );
    let audit = include_str!("../../backend/audit.rs");
    assert!(audit.contains("\"wave6e_qsa.metal\","));
}

#[test]
fn msl_library_text() {
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    let plain = super::wave6e_msl::wave6e_library_src(&cfg, 512, false);
    let kb = super::wave6e_msl::wave6e_library_src(&cfg, 512, true);
    for k in W6E_KERNELS {
        assert_eq!(
            plain.matches(&format!("kernel void {k}(")).count(),
            1,
            "{k}"
        );
    }
    assert!(!plain.contains("_kb(") && kb.contains(&format!("kernel void {W6E_ATTN_KERNEL}_kb(")));
    for k in [
        W6E_MASK_KERNEL,
        W6E_IX_SCORE_KERNEL,
        W6E_IX_TOPK_MASK_KERNEL,
        W6E_IX_SKIP_KERNEL,
    ] {
        assert!(!kb.contains(&format!("{k}_kb")), "{k} reads no KV");
    }
    assert!(validate_ix_shape(&cfg).is_ok());
    let mut bad_ix = cfg.clone();
    bad_ix.idx_hd = 64;
    assert!(validate_ix_shape(&bad_ix).is_err());
    for bad_kvh in [0usize, 2usize] {
        let mut bad_kvh_cfg = cfg.clone();
        bad_kvh_cfg.idx_kvh = bad_kvh;
        assert!(
            validate_ix_shape(&bad_kvh_cfg).is_err(),
            "idx_kvh={bad_kvh} must fail validate_ix_shape"
        );
        let pinned = env(&[(ENV_W6E_QSA_MASKED, "1")]);
        assert!(
            open_check_at(
                true,
                &bad_kvh_cfg,
                (512, 0),
                (32768, 512),
                &pinned,
                None,
                None
            )
            .is_err(),
            "idx_kvh={bad_kvh} must fail open_check_at"
        );
        let panicked = std::panic::catch_unwind(|| {
            super::wave6e_msl::wave6e_library_src(&bad_kvh_cfg, 512, false)
        });
        assert!(
            panicked.is_err(),
            "idx_kvh={bad_kvh} must panic in wave6e_library_src"
        );
    }
    assert_eq!(required_threads(W6E_IX_SCORE_KERNEL), 128);
    for k in [
        W6E_MASK_KERNEL,
        W6E_ATTN_KERNEL,
        W6E_IX_TOPK_MASK_KERNEL,
        W6E_IX_SKIP_KERNEL,
        "k_attn_pf_qsa_masked_w6e_kb",
    ] {
        assert_eq!(required_threads(k), 256, "{k}");
    }
    let ix_sc_start = plain
        .find(&format!("kernel void {W6E_IX_SCORE_KERNEL}("))
        .unwrap();
    let ix_tk_start = plain
        .find(&format!("kernel void {W6E_IX_TOPK_MASK_KERNEL}("))
        .unwrap();
    let ix_sc_body = &plain[ix_sc_start..ix_tk_start];
    assert!(
        ix_sc_body.contains("simd_sum(dot(") && !ix_sc_body.contains("simdgroup_float8x8"),
        "k_ix_score_w6e must use exact dot(float4)+simd_sum reduction order"
    );
    assert!(kb.contains("kv_ld8_b(kc,") && kb.contains("device const KVB* kc"));
    assert!(
        plain.contains("W6E_TOPK = 512u")
            && plain.contains("threadgroup uint KVw[(HD * W6E_LDK) / 2u];")
    );
    assert!(plain.contains("#pragma clang diagnostic ignored \"-Wunused-parameter\""));
    // Wave 6J-1: simdgroup_half8x8 MMA, half2 Qfrag + float2 Ofrag (never simdgroup_float8x8 array!),
    // exact FP32 fallback on extreme/non-finite K/V (no silent clamp), all-masked zero-denom guard, chunk-local t0.
    assert!(plain.contains("inline void w6e_mma_h16(thread float2& d, half2 a, half2 b)"));
    assert!(plain.contains("half2 Qfrag[HD / 8u];") && plain.contains("float2 Ofrag[HD / 8u];"));
    assert!(!plain.contains("simdgroup_float8x8 Ofrag["));
    assert!(
        !plain.contains("clamp(v, -65504.0f, 65504.0f)")
            && !plain.contains("tg_qext")
            && !plain.contains("p_subnorm")
            && plain
                .contains("const float inv_l = (sum_score == 0.0f) ? 0.0f : (1.0f / sum_score);")
    );
    assert!(!plain.contains("tg_nonfin") && !plain.contains("w6e_bf("));
    assert!(plain.contains("is_sparse ? (qmask + (t0 + min(lr, q_rows - 1u)) * W6E_NPW) : qmask;"));
    assert!(plain.contains("is_sparse ? (skip + (t0 / W6E_BQ) * W6E_SKIP) : skip;"));
    // Wave 6F-1 / 6J-1: sub-batch-local sel, chunk-local qmask / skip at dst_q0 = cfg.z.
    assert!(plain
        .contains("const uint sub_off = cfg.x, sub_m = cfg.y, dst_q0 = cfg.z, q0 = tqx * W6E_BQ;"));
    assert!(plain.contains("device const uint* sel = sel0 + (q0 + r) * W6E_TOPK;"));
    assert!(plain.contains("qmask[(dst_q0 + q0 + r) * W6E_NPW + (i % W6E_NPW)]"));
    assert!(plain.contains("skip[(dst_q0 / W6E_BQ + tqx) * W6E_SKIP + kb]"));
    assert!(plain.contains("TG smem = 20,480 B"));
}

#[test]
fn w6j_finite_clamp_gdn_latched_pf_and_loaded_gate() {
    // Finite FP16 clamp preserves finite range and prevents +/-Inf or f32::MAX from producing non-finite half.
    let clamp_f16 = |x: f32| x.clamp(-65504.0f32, 65504.0f32);
    for v in [
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        70000.0,
        -70000.0,
    ] {
        let c = clamp_f16(v);
        assert!(c.is_finite() && c.abs() <= 65504.0, "v={v} -> c={c}");
    }
    // Minor #4: explicit Q38_PREFILL_PF=0 rejected even when latched_pf == Some(true), plus Q38_GDN non-fp32.
    let on = (ENV_W6E_QSA_MASKED, "1");
    assert!(preflight_env(env(&[on, ("Q38_PREFILL_PF", "0")]), Some(true)).is_err());
    assert!(preflight_env(env(&[on, ("Q38_GDN", "f16w")]), None).is_err());
    assert!(preflight_env(env(&[on, ("Q38_GDN", "f32r4")]), None).is_ok());
    assert!(preflight_env(env(&[on, ("Q38_GDN", "f32r8")]), None).is_ok());
    // Major: chunk_m=1 (no tail merge) rejected at open; loaded_gate rejects batch_unmet / missing attn / pipe / scr.
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    assert!(open_check_at(true, &cfg, (1, 0), (32768, 512), env(&[on]), None, None).is_err());
    assert_eq!(
        loaded_gate(false, Some("Q38_GDN=f16w"), false, false, false),
        Ok(())
    );
    assert_eq!(loaded_gate(true, None, true, true, true), Ok(()));
    assert!(loaded_gate(true, Some("Q38_GDN=f16w"), true, true, true)
        .unwrap_err()
        .contains("batched prefill"));
    assert!(loaded_gate(true, None, false, true, true)
        .unwrap_err()
        .contains("attention layer"));
    assert!(loaded_gate(true, None, true, false, true)
        .unwrap_err()
        .contains("pipeline"));
    assert!(loaded_gate(true, None, true, true, false)
        .unwrap_err()
        .contains("scratch"));
    let ex = include_str!("../../backend/spec_exec.rs");
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(ex.contains("crate::qsa::wave6e::w6e_batch_gate(model.s.w6e.on, unmet)"));
    assert!(pao.contains("crate::qsa::wave6e::w6e_open_gate(model, unmet)"));
}
