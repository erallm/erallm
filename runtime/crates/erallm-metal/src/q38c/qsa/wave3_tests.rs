//! CPU-only tests for ADR-0003 Wave 3: per-open toggles (injected lookups, no env mutation), default scratch parity,
//! the split planner, and CPU mirrors of `k_attn_step_qsa_gsk` + `k_qsa_gsk_comb` and `k_qsa_pf_tile_union` +
//! `k_attn_pf_qsa_union` against independent FP64 references. Mirrors use a reduced head width (`HD = 16`); the
//! kernels' key partition, online-softmax update, merge, and union arithmetic are reproduced step for step.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let m: BTreeMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k| m.get(k).cloned()
}

#[test]
fn wave3_cfg_defaults_off_and_parses_injected_lookups() {
    assert_eq!(Wave3QsaCfg::from_lookup(lookup(&[])).unwrap(), WAVE3_OFF);
    assert!(!WAVE3_OFF.any());
    for v in ["0", "", " 0 "] {
        let c =
            Wave3QsaCfg::from_lookup(lookup(&[(ENV_QSA_DECODE_SPLIT, v), (ENV_QSA_PF_UNION, v)]));
        assert_eq!(c.unwrap(), WAVE3_OFF, "value {v:?}");
    }
    let d = Wave3QsaCfg::from_lookup(lookup(&[(ENV_QSA_DECODE_SPLIT, "1")])).unwrap();
    assert!(d.decode_split && !d.pf_union && d.any());
    let u = Wave3QsaCfg::from_lookup(lookup(&[(ENV_QSA_PF_UNION, " 1")])).unwrap();
    assert!(!u.decode_split && u.pf_union);
    for bad in ["2", "true", "on", "-1", "1.0", "yes"] {
        for k in [ENV_QSA_DECODE_SPLIT, ENV_QSA_PF_UNION] {
            let e = Wave3QsaCfg::from_lookup(lookup(&[(k, bad)])).unwrap_err();
            assert!(e.contains(k), "{k}={bad}: {e}");
        }
    }
}

#[test]
fn wave3_non_utf8_toggle_is_a_config_error() {
    use std::os::unix::ffi::OsStringExt;
    for k in [ENV_QSA_DECODE_SPLIT, ENV_QSA_PF_UNION] {
        let get = |name: &str| {
            if name == k {
                Err(std::env::VarError::NotUnicode(
                    std::ffi::OsString::from_vec(vec![0x31, 0xff]),
                ))
            } else {
                Err(std::env::VarError::NotPresent)
            }
        };
        let e = Wave3QsaCfg::from_var_lookup(get).unwrap_err();
        assert!(e.contains(k) && e.contains("UTF-8"), "{e}");
        assert!(open_cfg(get, 512, None).is_err());
    }
}

#[test]
fn wave3_open_cfg_is_fresh_per_open_and_checks_the_union_budget() {
    let on = |k: &str| match k {
        ENV_QSA_PF_UNION | ENV_QSA_DECODE_SPLIT => Ok("1".to_string()),
        _ => Err(std::env::VarError::NotPresent),
    };
    let off = |_: &str| Err(std::env::VarError::NotPresent);
    let both = Wave3QsaCfg {
        decode_split: true,
        pf_union: true,
        w6h: false,
    };
    assert_eq!(open_cfg(on, 512, Some((16, 2))).unwrap(), both);
    assert_eq!(open_cfg(off, 512, Some((16, 2))).unwrap(), WAVE3_OFF);
    assert_eq!(open_cfg(on, 16, Some((16, 2))).unwrap(), both);
    assert!(open_cfg(on, 513, Some((16, 2)))
        .unwrap_err()
        .contains(ENV_QSA_PF_UNION));
    assert!(open_cfg(on, 0, Some((16, 2))).is_err());
    assert_eq!(
        open_cfg(off, 4096, Some((16, 2))).unwrap(),
        WAVE3_OFF,
        "budget only matters with the union on"
    );
}

#[test]
fn wave3_default_scratch_is_empty_and_identical_at_m32_and_m256() {
    use crate::model_cfg::ModelCfg;
    assert!(crate::eng::W3QsaScr::default().bufs().is_empty());
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for m in [32usize, 256] {
            let pf_sub = crate::prefill::QSA_PF_SUB.min(m.max(crate::eng::MMAX));
            assert!(w3_buf_plan(&WAVE3_OFF, cfg.qsa_qh, cfg.qsa_hd, 512, 6, pf_sub).is_empty());
            assert_eq!(
                w3_scratch_bytes(&WAVE3_OFF, cfg.qsa_qh, cfg.qsa_hd, 512, 6, pf_sub),
                0
            );
            let w2 = crate::wave2::WAVE2_OFF;
            let base = crate::wave2::prefill_scratch_bytes(&cfg, m, &w2);
            let total = base + w3_scratch_bytes(&WAVE3_OFF, cfg.qsa_qh, cfg.qsa_hd, 512, 6, pf_sub);
            assert_eq!(total, base, "arch nq={} m={m}", cfg.qsa_qh);
        }
    }
    let both = Wave3QsaCfg {
        decode_split: true,
        pf_union: true,
        w6h: false,
    };
    let plan = w3_buf_plan(&both, 16, 256, 512, 6, 64);
    assert_eq!(
        plan,
        vec![
            (W3Buf::Split, 4 * 6 * 16 * 32 * 258),
            (W3Buf::UPools, 4 * 16 * 2048),
            (W3Buf::UMask, 16 * 2048),
            (W3Buf::UCnt, 4 * 16),
        ]
    );
    assert_eq!(
        w3_scratch_bytes(&both, 16, 256, 512, 6, 64),
        3_170_304 + 131_072 + 32_768 + 64
    );
}

#[test]
fn wave3_split_planner_and_key_counts() {
    assert_eq!(qsa_nk(0, 512), 1);
    assert_eq!(qsa_nk(2050, 512), 2051);
    assert_eq!(qsa_nk(2051, 512), 2048);
    assert_eq!(qsa_nk(4095, 512), 2048);
    assert_eq!(qsa_nk(4097, 512), 2050);
    assert_eq!(qsa_decode_split_cap(16, 8, 32), 32);
    assert_eq!(qsa_decode_split_cap(24, 6, 32), 16);
    assert_eq!(qsa_decode_split_cap(16, 8, 8), 8);
    assert_eq!(qsa_decode_split_cap(16, 0, 0), 1);
    assert_eq!(choose_qsa_decode_splits(32, 2051), 32);
    assert_eq!(choose_qsa_decode_splits(8, 4096), 8);
    assert_eq!(choose_qsa_decode_splits(16, 2048), 16);
    for nk in [0, 1, 7, 16, 31] {
        assert_eq!(choose_qsa_decode_splits(32, nk), 1, "nk={nk}");
    }
    assert_eq!(choose_qsa_decode_splits(32, 32), 2);
    assert_eq!(choose_qsa_decode_splits(0, 4096), 1);
    for cap in [1, 8, 16, 32] {
        for nk in [1, 17, 300, 2048, 2051, 9000] {
            let s = choose_qsa_decode_splits(cap, nk);
            assert!((1..=cap).contains(&s));
            assert!(s == 1 || nk / s >= W3_MIN_KEYS_PER_SPLIT);
        }
    }
    // grid y = the largest per-token S; positions 2049..2054 cross the dense -> sparse edge at topk 512
    assert_eq!(qsa_decode_grid_splits(32, 512, 2049..2055), 32);
    assert_eq!(qsa_decode_grid_splits(32, 512, [20, 40]), 2);
    assert_eq!(qsa_decode_grid_splits(32, 512, [66, 67]), 4);
    assert_eq!(qsa_decode_grid_splits(32, 16, [66, 67]), 4);
    assert_eq!(qsa_decode_grid_splits(32, 512, []), 1);
    assert_eq!(union_sort_len(512), 2048);
    assert_eq!(union_sort_len(24), 128);
    assert_eq!(pf_union_tiles(61), 16);
}

// ---------------------------------------------------------------------------------------------------------------
// CPU mirrors (HD = 16; pseudo-random K / V rows from a hash of (row, dim), so pool ids >= 8192 need no storage).

const HD: usize = 16;

fn hv(a: u64, b: u64, c: u64) -> f32 {
    let mut x = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(c.wrapping_mul(0x1656_67B1_9E37_79F9));
    x ^= x >> 31;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x ^= x >> 29;
    ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn krow(seed: u64, u: usize) -> [f32; HD] {
    std::array::from_fn(|d| 1.5 * hv(seed, u as u64, d as u64))
}
fn vrow(seed: u64, u: usize) -> [f32; HD] {
    std::array::from_fn(|d| hv(seed ^ 0xABCD, u as u64, d as u64))
}
fn qrow(seed: u64, t: usize, h: usize) -> [f32; HD] {
    std::array::from_fn(|d| hv(seed ^ 0x5151, (t * 64 + h) as u64, d as u64))
}
fn scale() -> f32 {
    1.0 / (HD as f32).sqrt()
}
fn dot(a: &[f32; HD], b: &[f32; HD]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Online-softmax state of one (simdgroup, head): (m, z, o).
#[derive(Clone)]
struct Os {
    m: f32,
    z: f32,
    o: [f32; HD],
}
impl Os {
    fn new() -> Os {
        Os {
            m: f32::NEG_INFINITY,
            z: 0.0,
            o: [0.0; HD],
        }
    }
    /// `mn = max(m, sc); c = exp(m - mn); p = exp(sc - mn); z = z c + p; o = o c + p v; m = mn`
    fn fold(&mut self, sc: f32, v: &[f32; HD]) {
        let mn = self.m.max(sc);
        let (c, p) = ((self.m - mn).exp(), (sc - mn).exp());
        self.z = self.z * c + p;
        for (o, x) in self.o.iter_mut().zip(v) {
            *o = *o * c + p * x;
        }
        self.m = mn;
    }
}

/// The kernels' 8-simdgroup merge: `MX = max m_k`; `Z, O += (z_k, o_k) exp(m_k - MX)` over `z_k > 0` in `k` order.
fn merge8(sgs: &[Os]) -> (f32, f32, [f32; HD]) {
    let mx = sgs.iter().fold(sgs[0].m, |a, s| a.max(s.m));
    let (mut z, mut o) = (0.0f32, [0.0f32; HD]);
    for s in sgs.iter().filter(|s| s.z > 0.0) {
        let e = (s.m - mx).exp();
        z += s.z * e;
        for (a, b) in o.iter_mut().zip(&s.o) {
            *a += b * e;
        }
    }
    (mx, z, o)
}

/// K / V rows of key `u`.
type Kv<'a> = &'a dyn Fn(usize) -> ([f32; HD], [f32; HD]);

/// `k_attn_step_qsa_gsk` mirror for one threadgroup `(group, sp, t)` over the hashed rows of `seed`.
fn gsk_tg(
    keys: &[usize],
    q: &[[f32; HD]],
    sp: usize,
    s: usize,
    seed: u64,
) -> Vec<(f32, f32, [f32; HD])> {
    gsk_tg_kv(keys, q, sp, s, &|u| (krow(seed, u), vrow(seed, u)))
}

/// `k_attn_step_qsa_gsk` mirror for one threadgroup `(group, sp, t)`: per head the partial `(MX, Z, O)`.
fn gsk_tg_kv(
    keys: &[usize],
    q: &[[f32; HD]],
    sp: usize,
    s: usize,
    kv: Kv,
) -> Vec<(f32, f32, [f32; HD])> {
    let mut sgs = vec![vec![Os::new(); 8]; q.len()];
    let mut ii = 8 * sp;
    while ii < keys.len() {
        for sg in 0..8 {
            if ii + sg >= keys.len() {
                break;
            }
            let (k, v) = kv(keys[ii + sg]);
            for (g, qg) in q.iter().enumerate() {
                sgs[g][sg].fold(dot(qg, &k) * scale(), &v);
            }
        }
        ii += 8 * s;
    }
    sgs.iter().map(|h| merge8(h)).collect()
}

/// `k_qsa_gsk_comb` mirror: ascending-s merge of the S partials (`Z == 0` skipped), `O / Z` (0 if empty).
fn comb(parts: &[(f32, f32, [f32; HD])]) -> [f32; HD] {
    let mx = parts
        .iter()
        .filter(|p| p.1 > 0.0)
        .fold(f32::NEG_INFINITY, |a, p| a.max(p.0));
    let (mut z, mut o) = (0.0f32, [0.0f32; HD]);
    for p in parts.iter().filter(|p| p.1 > 0.0) {
        let e = (p.0 - mx).exp();
        z += p.1 * e;
        for (a, b) in o.iter_mut().zip(&p.2) {
            *a += b * e;
        }
    }
    o.map(|x| if z > 0.0 { x / z } else { 0.0 })
}

/// Baseline `k_attn_step_qsa_g{G}` mirror: the S = 1 threadgroup's merge normalized directly (`O / Z`).
fn g_baseline(keys: &[usize], q: &[[f32; HD]], seed: u64) -> Vec<[f32; HD]> {
    gsk_tg(keys, q, 0, 1, seed)
        .into_iter()
        .map(|(_, z, o)| o.map(|x| x / z))
        .collect()
}

/// FP64 single-pass softmax attention over `keys`: dot products, scale, softmax, and the V sum all in `f64` (the
/// rows themselves are the f32 inputs the kernels read).
fn ref64(keys: &[usize], q: &[f32; HD], seed: u64) -> [f64; HD] {
    let sc_f64 = 1.0 / (HD as f64).sqrt();
    let sc: Vec<f64> = keys
        .iter()
        .map(|&u| {
            let k = krow(seed, u);
            q.iter()
                .zip(&k)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>()
                * sc_f64
        })
        .collect();
    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (mut z, mut o) = (0.0f64, [0.0f64; HD]);
    for (&u, &s) in keys.iter().zip(&sc) {
        let p = (s - mx).exp();
        z += p;
        for (a, b) in o.iter_mut().zip(vrow(seed, u)) {
            *a += p * b as f64;
        }
    }
    o.map(|x| x / z)
}

fn max_err(a: &[f32; HD], b: &[f64; HD]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn wave3_split_k_gqa_decode_mirror_matches_fp64_and_s1_is_baseline_exact() {
    let mut worst = 0.0f64;
    for (g, seed) in [(8usize, 11u64), (6, 23)] {
        for nk in [1usize, 7, 16, 31, 64, 2048, 2051, 4096] {
            for m in [1usize, 3, 6] {
                // token t attends nk + t keys (verify tokens see the earlier drafts); a sparse-like scattered key list
                let all: Vec<usize> = (0..nk + m).map(|i| 3 * i + (i % 5)).collect();
                for t in 0..m {
                    let keys = &all[..nk + t];
                    let q: Vec<[f32; HD]> = (0..g).map(|h| qrow(seed, t, h)).collect();
                    let base = g_baseline(keys, &q, seed);
                    for s in [1usize, 2, 4, 8, 16, 32] {
                        let parts: Vec<_> =
                            (0..s).map(|sp| gsk_tg(keys, &q, sp, s, seed)).collect();
                        for sp in (0..s).filter(|&sp| keys.len() <= 8 * sp) {
                            for p in &parts[sp] {
                                assert!(
                                    p.0 == f32::NEG_INFINITY
                                        && p.1 == 0.0
                                        && p.2.iter().all(|&x| x == 0.0)
                                );
                            }
                        }
                        for h in 0..g {
                            let ph: Vec<_> = parts.iter().map(|tg| tg[h]).collect();
                            let out = comb(&ph);
                            assert!(out.iter().all(|x| x.is_finite()));
                            let e = max_err(&out, &ref64(keys, &q[h], seed));
                            assert!(e < 1e-5, "g={g} nk={nk} m={m} t={t} s={s} h={h}: {e:e}");
                            worst = worst.max(e);
                            if s == 1 {
                                assert_eq!(
                                    out, base[h],
                                    "S=1 must equal the baseline G kernel bit for bit"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("wave3 split-K GQA decode mirror: max |err| vs FP64 = {worst:e}");
}

/// Kernel key list of position `pos` (`k_attn_step_qsa_gsk`): dense = `0 ..= pos`; sparse = the `4 topk` keys of
/// `sel` in sel order, then the tail `[4 qc, pos]`.
fn kernel_keys(pos: usize, topk: usize, sel: &[u32]) -> Vec<usize> {
    let qc = (pos + 1) / 4;
    if qc <= topk {
        return (0..=pos).collect();
    }
    let mut k: Vec<usize> = (0..4 * topk)
        .map(|ii| 4 * sel[ii >> 2] as usize + (ii & 3))
        .collect();
    k.extend(4 * qc..=pos);
    k
}

/// Distinct pseudo-selected blocks `< qc` of position `pos` (per-token indexer output, the same at every width).
fn sel_of(pos: usize, topk: usize) -> Vec<u32> {
    let qc = ((pos + 1) / 4).max(1);
    (0..topk)
        .map(|j| ((j * qc / topk + pos) % qc) as u32)
        .collect()
}

/// Inputs of one decode step mirror: K / V rows, per-position queries of the G heads, and the gate.
struct StepIn<'a> {
    kv: Kv<'a>,
    q: &'a dyn Fn(usize) -> Vec<[f32; HD]>,
    gate: f32,
}

/// `w3_decode_attn` mirror for the `m` tokens at `p0 .. p0 + m`: grid `y = qsa_decode_grid_splits`; TG `(sp, t)` runs
/// iff `sp < S(t) = choose_qsa_decode_splits(cap, nk(t))`; `k_qsa_gsk_comb` merges token t's `S(t)` partials and
/// gates. `force_s` replaces the per-token S (to show the pre-R1 width-dependent planner diverges). Returns per
/// token, per head the gated output.
fn decode_step(
    cap: usize,
    topk: usize,
    p0: usize,
    m: usize,
    inp: &StepIn,
    force_s: Option<usize>,
) -> Vec<Vec<[f32; HD]>> {
    let grid = qsa_decode_grid_splits(cap, topk, p0..p0 + m);
    let sig = 1.0 / (1.0 + (-inp.gate).exp());
    (0..m)
        .map(|t| {
            let pos = p0 + t;
            let keys = kernel_keys(pos, topk, &sel_of(pos, topk));
            assert_eq!(keys.len(), qsa_nk(pos, topk));
            let s_t = force_s.unwrap_or_else(|| choose_qsa_decode_splits(cap, keys.len()));
            assert!(force_s.is_some() || s_t <= grid);
            let q = (inp.q)(pos);
            let parts: Vec<_> = (0..s_t)
                .map(|sp| gsk_tg_kv(&keys, &q, sp, s_t, inp.kv))
                .collect();
            (0..q.len())
                .map(|h| {
                    let ph: Vec<_> = parts.iter().map(|tg| tg[h]).collect();
                    comb(&ph).map(|x| x * sig)
                })
                .collect()
        })
        .collect()
}

fn bits(o: &[[f32; HD]]) -> Vec<u32> {
    o.iter()
        .flat_map(|r| r.iter().map(|x| x.to_bits()))
        .collect()
}

/// Every token at position `pos` in `anchor - 5 ..= anchor + 5` gives the same output bits decoded alone (`M = 1`)
/// and at every slot `t` of every `M = 2..6` verify step that contains it.
fn assert_width_parity(cap: usize, topk: usize, anchor: usize, inp: &StepIn, name: &str) {
    let lo = anchor.saturating_sub(5);
    let m1: BTreeMap<usize, Vec<u32>> = (lo..=anchor + 5)
        .map(|p| (p, bits(&decode_step(cap, topk, p, 1, inp, None)[0])))
        .collect();
    for m in 2..=6usize {
        for p0 in anchor.saturating_sub(m - 1)..=anchor {
            for (t, out) in decode_step(cap, topk, p0, m, inp, None).iter().enumerate() {
                assert_eq!(
                    bits(out),
                    m1[&(p0 + t)],
                    "{name}: cap={cap} topk={topk} pos={} M={m} t={t}",
                    p0 + t
                );
            }
        }
    }
}

#[test]
fn wave3_decode_split_is_bit_exact_across_verify_widths() {
    // Numerical cancellation counterexample: zero scores, zero gate, V[0] = 1, 2^-25, -1 at keys 0, 48, 256, pos 2047 (nk 2048).
    let astra_kv = |u: usize| {
        let mut v = [0.0f32; HD];
        v[0] = match u {
            0 => 1.0,
            48 => 2f32.powi(-25),
            256 => -1.0,
            _ => 0.0,
        };
        ([0.0f32; HD], v)
    };
    let zero_q = |_: usize| vec![[0.0f32; HD]; 2];
    let astra = StepIn {
        kv: &astra_kv,
        q: &zero_q,
        gate: 0.0,
    };
    let cap = qsa_decode_split_cap(16, 8, W3_MAX_SPLITS);
    let one = decode_step(cap, 512, 2047, 1, &astra, None);
    assert_eq!(one[0][0][0], 2f32.powi(-37), "M = 1 keeps the 2^-25 term");
    // The pre-R1 planner chose S = 6 for this token at M = 6 (ceil(64 / (2 * 6))): a different FP32 tree.
    let old = decode_step(cap, 512, 2047, 1, &astra, Some(6));
    assert_eq!(
        old[0][0][0], 0.0,
        "pre-R1 M = 6 split count loses the 2^-25 term"
    );
    for m in 1..=6usize {
        for t in 0..m {
            let out = &decode_step(cap, 512, 2047 - t, m, &astra, None)[t];
            assert_eq!(bits(out), bits(&one[0]), "astra M={m} t={t}");
        }
    }
    // Hashed data over dense, dense -> sparse, and sparse anchors for both split caps (35B: 32, qwen3.8: 16).
    let seed = 41u64;
    let hkv = |u: usize| (krow(seed, u), vrow(seed, u));
    let hq = |p: usize| (0..2).map(|h| qrow(seed, p, h)).collect::<Vec<_>>();
    let hashed = StepIn {
        kv: &hkv,
        q: &hq,
        gate: 0.3,
    };
    for cap in [32usize, 16] {
        for (topk, anchor) in [
            (512, 5),
            (512, 40),
            (512, 2047),
            (512, 2051),
            (16, 67),
            (16, 300),
        ] {
            assert_width_parity(cap, topk, anchor, &astra, "astra");
            assert_width_parity(cap, topk, anchor, &hashed, "hashed");
        }
    }
}

/// `k_qsa_pf_tile_union` mirror: keys `(pool << 2) | q` (pad `u32::MAX`), the kernel's bitonic network over
/// `ns` slots, then run compaction with OR-ed query bits. Returns (pools, masks).
fn tile_union(sels: &[Vec<u32>], topk: usize) -> (Vec<u32>, Vec<u8>) {
    let ns = union_sort_len(topk);
    let n_in = sels.len() * topk;
    let mut key: Vec<u32> = (0..ns)
        .map(|e| {
            if e < n_in {
                (sels[e / topk][e % topk] << 2) | (e / topk) as u32
            } else {
                u32::MAX
            }
        })
        .collect();
    let mut k = 2;
    while k <= ns {
        let mut j = k >> 1;
        while j > 0 {
            for p in 0..ns / 2 {
                let lo = 2 * j * (p / j) + (p % j);
                let hi = lo + j;
                let up = lo & k == 0;
                let (a, b) = (key[lo], key[hi]);
                if (up && a > b) || (!up && a < b) {
                    key.swap(lo, hi);
                }
            }
            j >>= 1;
        }
        k <<= 1;
    }
    let (mut pools, mut masks) = (Vec::new(), Vec::new());
    for e in 0..n_in {
        let pl = key[e] >> 2;
        if e != 0 && key[e - 1] >> 2 == pl {
            continue;
        }
        let mut msk = 0u8;
        let mut f = e;
        while f < n_in && key[f] >> 2 == pl {
            msk |= 1 << (key[f] & 3);
            f += 1;
        }
        pools.push(pl);
        masks.push(msk);
    }
    (pools, masks)
}

/// `k_attn_pf_qsa_union` mirror for query `q` at position `pos`: union pools in 2-pool steps (rows with mask bit q),
/// then the query's own tail `[4 ((pos + 1) / 4), pos]`.
fn union_attn(
    pools: &[u32],
    masks: &[u8],
    q: usize,
    pos: usize,
    topk: usize,
    qv: &[f32; HD],
    seed: u64,
) -> [f32; HD] {
    let mut st = Os::new();
    let qc = (pos + 1) / 4;
    let qsp = qc > topk;
    for b0 in (0..pools.len()).step_by(2) {
        for r in 0..8 {
            let b = b0 + r / 4;
            if !qsp || b >= pools.len() || (masks[b] >> q) & 1 == 0 {
                continue;
            }
            let u = 4 * pools[b] as usize + r % 4;
            st.fold(dot(qv, &krow(seed, u)) * scale(), &vrow(seed, u));
        }
    }
    for u in if qsp { 4 * qc } else { 0 }..=pos {
        st.fold(dot(qv, &krow(seed, u)) * scale(), &vrow(seed, u));
    }
    st.o.map(|x| x / st.z)
}

/// Independent per-query reference key set: the selected pools (as a set) x 4 keys, then the tail.
fn per_query_keys(sel: &[u32], pos: usize) -> Vec<usize> {
    let set: BTreeSet<u32> = sel.iter().copied().collect();
    let qc = (pos + 1) / 4;
    let mut keys: Vec<usize> = set
        .iter()
        .flat_map(|&p| (0..4).map(move |r| 4 * p as usize + r))
        .collect();
    keys.extend(4 * qc..=pos);
    keys
}

fn check_union_case(name: &str, sels: &[Vec<u32>], pos0: usize, topk: usize, seed: u64) -> f64 {
    let (pools, masks) = tile_union(sels, topk);
    assert!(
        pools.windows(2).all(|w| w[0] < w[1]),
        "{name}: ascending unique pools"
    );
    let mut want: BTreeMap<u32, u8> = BTreeMap::new();
    for (q, sel) in sels.iter().enumerate() {
        for &p in sel {
            *want.entry(p).or_default() |= 1 << q;
        }
    }
    assert_eq!(
        pools,
        want.keys().copied().collect::<Vec<_>>(),
        "{name}: pool list"
    );
    assert_eq!(
        masks,
        want.values().copied().collect::<Vec<_>>(),
        "{name}: masks"
    );
    assert!(pools.len() <= W3_PF_TILE_Q * topk);
    let mut worst = 0.0f64;
    for (q, sel) in sels.iter().enumerate() {
        let pos = pos0 + q;
        for h in 0..8 {
            let qv = qrow(seed, pos, h);
            let out = union_attn(&pools, &masks, q, pos, topk, &qv, seed);
            let e = max_err(&out, &ref64(&per_query_keys(sel, pos), &qv, seed));
            assert!(e < 1e-5, "{name}: q={q} h={h}: {e:e}");
            worst = worst.max(e);
        }
    }
    worst
}

/// `q_cnt` selections of `topk` distinct pools in `[lo, hi)` with roughly `overlap` shared between queries.
fn sels_with_overlap(
    q_cnt: usize,
    topk: usize,
    lo: u32,
    hi: u32,
    overlap: f64,
    seed: u64,
) -> Vec<Vec<u32>> {
    let shared: Vec<u32> = (0..topk).map(|i| lo + (i as u32 * 7) % (hi - lo)).collect();
    let n_sh = (overlap * topk as f64).round() as usize;
    (0..q_cnt)
        .map(|q| {
            let mut s: BTreeSet<u32> = shared[..n_sh].iter().copied().collect();
            let mut i = 0u64;
            while s.len() < topk {
                let r = (hv(seed, q as u64, i).abs() * (hi - lo) as f32) as u32;
                s.insert(lo + r.min(hi - lo - 1));
                i += 1;
            }
            let mut v: Vec<u32> = s.into_iter().collect();
            v.reverse();
            v
        })
        .collect()
}

#[test]
fn wave3_tile_union_mirror_matches_per_query_sparse_reference() {
    let mut worst = 0.0f64;
    // pos0 = 4 N + 2: query 0 has a 3-key tail, query 1 none, queries 2 / 3 start the next pool (boundary crossing)
    for (topk, n_pool) in [(64usize, 300u32), (24, 97)] {
        let pos0 = 4 * n_pool as usize + 2;
        for q_cnt in 1..=4 {
            for (ov, tag) in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")] {
                let sels = if ov == 0.0 {
                    // disjoint pools per query
                    (0..q_cnt)
                        .map(|q| (0..topk as u32).map(|i| q as u32 + 4 * i).collect())
                        .collect()
                } else {
                    sels_with_overlap(q_cnt, topk, 0, n_pool, ov, 5)
                };
                let name = format!("topk={topk} q_cnt={q_cnt} overlap={tag}");
                worst = worst.max(check_union_case(&name, &sels, pos0, topk, 7));
            }
            let mut dup = sels_with_overlap(q_cnt, topk, 0, n_pool, 0.5, 9);
            for s in dup.iter_mut() {
                s[1] = s[0];
                s[topk - 1] = s[2];
            }
            worst = worst.max(check_union_case(
                &format!("dup topk={topk} q_cnt={q_cnt}"),
                &dup,
                pos0,
                topk,
                3,
            ));
        }
    }
    // full budget (sort length 2048) with pool ids > 8192 (context > 32k keys): no fixed-context cap
    let big = sels_with_overlap(4, 512, 8193, 20_000, 0.7, 13);
    worst = worst.max(check_union_case(
        "topk=512 pools>8192",
        &big,
        4 * 20_000 + 2,
        512,
        17,
    ));
    eprintln!("wave3 tile-union mirror: max |err| vs FP64 per-query reference = {worst:e}");
}

#[test]
fn wave3_msl_emits_each_kernel_once_with_kb_copies() {
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    let plain = super::super::wave3_msl::wave3_library_src(&cfg, 512, false);
    let kb = super::super::wave3_msl::wave3_library_src(&cfg, 512, true);
    for n in super::super::wave3_msl::WAVE3_KERNELS {
        assert_eq!(
            plain.matches(&format!("kernel void {n}(")).count(),
            1,
            "{n}"
        );
        let kbc = kb.matches(&format!("kernel void {n}_kb(")).count();
        let want = usize::from(super::super::wave3_msl::WAVE3_KV_KERNELS.contains(&n));
        assert_eq!(kbc, want, "{n}_kb");
    }
    assert!(plain.contains("constexpr uint G = 8, W3TK = 512, W3SC = 32u, MK = 16u;"));
    assert!(plain.contains("constexpr uint W3TK = 512, W3SC = 32u, MK = 16u;"));
    for n in ["k_attn_step_qsa_gsk", "k_qsa_gsk_comb"] {
        let body = plain.split(&format!("kernel void {n}(")).nth(1).unwrap();
        let body = &body[..body.find("\nkernel void ").unwrap_or(body.len())];
        assert!(
            !body.contains("cfg"),
            "{n}: S never comes from the host (R1-B1)"
        );
        assert!(
            body.contains("const uint S = max(min(nk / MK, W3SC), 1u);"),
            "{n}"
        );
    }
    // R1-m2: `-Wunused-parameter` is silenced around each re-emitted `kv_put` definition and nothing else.
    for (src, n) in [(&plain, 1usize), (&kb, 2)] {
        let push = "#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Wunused-parameter\"\n";
        assert_eq!(src.matches(push).count(), n);
        for blk in src.split(push).skip(1) {
            let body = &blk[..blk.find("#pragma clang diagnostic pop\n").expect("pop")];
            assert!(body.starts_with("inline float kv_put"), "{body}");
            assert_eq!(body.matches("inline ").count(), 1, "{body}");
        }
    }
    assert!(plain.contains("NS = 2048"));
    assert!(
        !plain.contains("kernel void k_attn_step("),
        "no baseline kernel re-emitted"
    );
    // R4-M1: budgets outside 1..=512 omit the union kernels (no `/ 0` or >32 KiB TG smem in offline audit).
    for bad_tk in [0usize, 513, 1025] {
        let s = super::super::wave3_msl::wave3_library_src(&cfg, bad_tk, true);
        assert!(s.contains("kernel void k_attn_step_qsa_gsk("));
        assert!(!s.contains("k_qsa_pf_tile_union"));
        assert!(!s.contains("k_attn_pf_qsa_union"));
    }
}

#[test]
fn wave3_decode_dispatch_width_parity_with_and_without_indexer() {
    // R2-B1: at pos = 2047 (dense/sparse boundary for topk = 512), both indexed (`Q38_QSA=1`) and
    // non-indexed (`Q38_QSA=0`) layers select the exact same attention kernel across M = 1..=6.
    for (has_ix, want) in [(false, false), (true, true)] {
        for pos in [0usize, 15, 2042, 2047, 2048, 2052, 4096] {
            for m in 1..=6 {
                assert_eq!(
                    decode_uses_wave3(true, has_ix, pos, m, 6, 512),
                    want,
                    "has_ix={has_ix} pos={pos} m={m}"
                );
                assert!(!decode_uses_wave3(false, has_ix, pos, m, 6, 512));
            }
        }
    }
    // R2-M1: checked_union_sort_len rejects unrepresentable 4 * topk values without panicking.
    assert_eq!(checked_union_sort_len(512), Some(2048));
    assert_eq!(checked_union_sort_len(4_611_686_018_427_387_904), None);
    assert_eq!(checked_union_sort_len(1usize << 30), None);
    assert_eq!(checked_union_sort_len(usize::MAX), None);
}
#[path = "wave3_w6h_tests.rs"]
mod w6h_gpu;
