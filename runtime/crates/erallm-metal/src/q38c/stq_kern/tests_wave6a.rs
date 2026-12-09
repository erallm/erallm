//! 0-GPU tests for ADR-0003 Metal Wave 6A: strict env parsing + dependency checks, a CPU model of the 2-pass
//! counting-sort MoE planner (checked against an independent stable sort), a CPU model of the TG-staged K6 GEMM,
//! TG memory / scratch budgets, `stq.metal` isolation, and offline `xcrun metal -Werror` compiles for both archs.

use super::msl_prefill_wave6::*;
use super::*;
use crate::wave2::{
    self, Wave2Cfg, Wave6aCfg, ENV_MOE_HALF, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM, ENV_W6_PF_MOE2048,
    WAVE6A_OFF,
};
use std::collections::HashMap;

fn body<'s>(src: &'s str, name: &str) -> &'s str {
    let start = src
        .find(&format!("kernel void {name}("))
        .unwrap_or_else(|| panic!("{name} missing"));
    &src[start..start + src[start..].find("\n}\n").unwrap()]
}

fn lookup(kv: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let m: HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k| m.get(k).cloned()
}

// ---------------------------------------------------------------------------------------------------------------
// Env parsing
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn wave6a_env_strict_parsing() {
    assert_eq!(Wave6aCfg::from_lookup(lookup(&[])).unwrap(), WAVE6A_OFF);
    // Strict raw match (R1-M4): only unset / "" / "0" are off; whitespace variants are rejected below.
    for off in ["", "0"] {
        let c = Wave6aCfg::from_lookup(lookup(&[
            (ENV_W6_PF_MOE2048, off),
            (ENV_W6_DENSE_SMEM, off),
        ]))
        .unwrap();
        assert_eq!(c, WAVE6A_OFF, "{off:?}");
        assert!(!c.any());
    }
    let on = Wave6aCfg::from_lookup(lookup(&[
        (ENV_W6_PF_MOE2048, "1"),
        (ENV_W6_DENSE_SMEM, "1"),
    ]))
    .unwrap();
    assert!(on.pf_moe2048 && on.dense_smem && on.any());
    let ws = [
        " ", "  ", " 1 ", "1 ", " 1", "0 ", " 0 ", " 0", "1\n", "\t0",
    ];
    for bad in ["2", "on", "true", "yes", "01", "-1", "1.0", "0x1"]
        .into_iter()
        .chain(ws)
    {
        for name in [ENV_W6_PF_MOE2048, ENV_W6_DENSE_SMEM] {
            let e = Wave6aCfg::from_lookup(lookup(&[(name, bad)])).unwrap_err();
            assert!(
                e.contains(name) && e.contains("must be 0 or 1"),
                "{name}={bad:?}: {e}"
            );
        }
    }
    let e = Wave6aCfg::from_var_lookup(|k| {
        if k == ENV_W6_DENSE_SMEM {
            Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "x",
            )))
        } else {
            Err(std::env::VarError::NotPresent)
        }
    })
    .unwrap_err();
    assert!(e.contains(ENV_W6_DENSE_SMEM) && e.contains("UTF-8"), "{e}");
}

#[test]
fn wave6a_dependencies_fail_fast() {
    let w2_off = wave2::WAVE2_OFF;
    let w2_on = Wave2Cfg {
        moe_half: true,
        unpack_k6: true,
        ..w2_off
    };
    let moe = Wave6aCfg {
        pf_moe2048: true,
        dense_smem: false,
        ..Default::default()
    };
    let k6 = Wave6aCfg {
        pf_moe2048: false,
        dense_smem: true,
        ..Default::default()
    };
    assert!(WAVE6A_OFF.validate(&w2_off).is_ok());
    let e = moe.validate(&w2_off).unwrap_err();
    assert!(
        e.contains(ENV_W6_PF_MOE2048) && e.contains(ENV_MOE_HALF),
        "{e}"
    );
    let e = k6.validate(&w2_off).unwrap_err();
    assert!(
        e.contains(ENV_W6_DENSE_SMEM) && e.contains(ENV_UNPACK_K6),
        "{e}"
    );
    assert!(moe.validate(&w2_on).is_ok() && k6.validate(&w2_on).is_ok());

    // `wave2::open_cfg` (the Metal open path) rejects malformed values and unmet dependencies with `Err`.
    let open = |kv: &[(&str, &str)]| {
        let f = lookup(kv);
        wave2::open_cfg(
            |k| f(k).ok_or(std::env::VarError::NotPresent),
            2048,
            8192,
            8192,
        )
    };
    assert!(open(&[]).is_ok());
    assert!(open(&[(ENV_W6_PF_MOE2048, "yes")]).is_err());
    assert!(open(&[(ENV_W6_PF_MOE2048, "1")]).is_err());
    assert!(open(&[(ENV_W6_DENSE_SMEM, "1")]).is_err());
    assert!(open(&[(ENV_W6_PF_MOE2048, "1"), (ENV_MOE_HALF, "1")]).is_ok());
    assert!(open(&[(ENV_W6_DENSE_SMEM, "1"), (ENV_UNPACK_K6, "1")]).is_ok());
    // Wave 6A ON keeps the MoE scratch at the whole chunk; OFF keeps the Wave 2 `<= 256` rows.
    assert_eq!(wave2::moe_rows_w6(2048, &moe), 2048);
    assert_eq!(wave2::moe_rows_w6(2048, &WAVE6A_OFF), wave2::moe_rows(2048));
}

// ---------------------------------------------------------------------------------------------------------------
// CPU model of k_stq_moe_count_w6 + k_stq_moe_plan_w6 (mirrors the MSL step by step)
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Plan {
    counts: Vec<u32>,
    offsets: Vec<u32>,
    tile_off: Vec<u32>,
    tiles: Vec<[u32; 4]>,
    sorted: Vec<u32>,
    ia: [u32; 8],
}

const NO_E: u32 = 0xFFFF;

fn gpu_model(
    eid: &[u32],
    m: usize,
    topk: usize,
    ne_cfg: usize,
    ne_rt: usize,
    slot_cap: usize,
) -> Plan {
    let max_slots = W6_MAX_M * topk;
    let nslots = (m.min(W6_MAX_M) * topk).min(max_slots).min(slot_cap);
    let ne = ne_rt.min(ne_cfg);
    let nblk = nslots.div_ceil(W6_BLK);
    let max_tiles = w6_max_tiles(ne_cfg, max_slots);
    let (i_h128, d_h128) = (4u32, 16u32);
    // Pass 1.
    let mut rank = vec![u32::MAX; nslots];
    let mut blk_cnt = vec![u32::MAX; nblk * ne_cfg];
    for b in 0..nblk {
        let s0 = b * W6_BLK;
        let n = W6_BLK.min(nslots - s0);
        let mut s_h = vec![0u32; ne_cfg];
        let s_e: Vec<u32> = (0..W6_BLK)
            .map(|t| {
                if t < n && (eid[s0 + t] as usize) < ne {
                    eid[s0 + t]
                } else {
                    NO_E
                }
            })
            .collect();
        for tid in 0..W6_BLK {
            let e = s_e[tid];
            if e == NO_E {
                continue;
            }
            let (mut r, mut tot) = (0u32, 0u32);
            for (j, &ej) in s_e.iter().enumerate().take(n) {
                let same = (ej == e) as u32;
                tot += same;
                r += if j < tid { same } else { 0 };
            }
            rank[s0 + tid] = r;
            if r + 1 == tot {
                s_h[e as usize] = tot;
            }
        }
        blk_cnt[b * ne_cfg..(b + 1) * ne_cfg].copy_from_slice(&s_h);
    }
    // Pass 2: per-expert exclusive block bases (in place), counts, prefix sums over experts.
    let threads = W6_PLAN_THREADS;
    let mut c = vec![0u32; threads];
    for (tid, ct) in c.iter_mut().enumerate().take(ne) {
        for b in 0..nblk {
            let i = b * ne_cfg + tid;
            let v = blk_cnt[i];
            blk_cnt[i] = *ct;
            *ct += v;
        }
    }
    let nt: Vec<u32> = c.iter().map(|&x| x.div_ceil(W6_MTILE as u32)).collect();
    let excl = |v: &[u32]| -> (Vec<u32>, u32) {
        let mut acc = 0u32;
        let out = v
            .iter()
            .map(|&x| {
                let o = acc;
                acc += x;
                o
            })
            .collect();
        (out, acc)
    };
    let (off, c_all) = excl(&c);
    let (toff, t_all) = excl(&nt);
    let mut p = Plan {
        counts: c[..ne_cfg].to_vec(),
        offsets: off[..ne_cfg].to_vec(),
        tile_off: toff[..ne_cfg].to_vec(),
        tiles: vec![[u32::MAX; 4]; max_tiles],
        sorted: vec![u32::MAX; nslots],
        ia: [0; 8],
    };
    p.offsets.push(c_all);
    p.tile_off.push(t_all);
    for tid in 0..threads {
        for j in 0..nt[tid] {
            let ti = (toff[tid] + j) as usize;
            if ti < max_tiles {
                let mt = W6_MTILE as u32;
                p.tiles[ti] = [tid as u32, off[tid] + j * mt, mt.min(c[tid] - j * mt), 0];
            }
        }
    }
    for s in 0..nslots {
        let e = eid[s] as usize;
        if e < ne {
            let dst = off[e] + blk_cnt[(s / W6_BLK) * ne_cfg + e] + rank[s];
            if (dst as usize) < nslots {
                p.sorted[dst as usize] = s as u32;
            }
        }
    }
    let n = t_all.min(max_tiles as u32);
    let nz = |v: u32| if n == 0 { 0 } else { v };
    p.ia = [nz(i_h128), n, nz(2), 0, nz(d_h128), n, nz(1), 0];
    p.tiles.truncate(n as usize);
    p
}

/// Independent reference: stable sort of in-range slots by expert, 32-slot chunks per expert.
fn check_plan(eid: &[u32], m: usize, topk: usize, ne: usize) {
    let nslots = m * topk;
    let p = gpu_model(eid, m, topk, ne, ne, nslots);
    let mut want: Vec<(u32, u32)> = (0..nslots as u32)
        .filter(|&s| (eid[s as usize] as usize) < ne)
        .map(|s| (eid[s as usize], s))
        .collect();
    want.sort_by_key(|&(e, _)| e); // stable: slot order kept per expert
    let valid = want.len();
    assert_eq!(p.offsets[ne] as usize, valid, "m={m} total");
    assert_eq!(
        &p.sorted[..valid],
        &want.iter().map(|&(_, s)| s).collect::<Vec<_>>()[..],
        "m={m}: sorted slots must be expert-major and slot-stable"
    );
    assert!(
        p.sorted[valid..].iter().all(|&v| v == u32::MAX),
        "OOB slots never scattered"
    );
    let mut tiles_ref = Vec::new();
    for e in 0..ne {
        let cnt = want.iter().filter(|&&(x, _)| x as usize == e).count() as u32;
        assert_eq!(p.counts[e], cnt, "m={m} e={e}");
        assert_eq!(p.offsets[e + 1] - p.offsets[e], cnt);
        let mut j = 0;
        while j < cnt {
            tiles_ref.push([e as u32, p.offsets[e] + j, 32.min(cnt - j), 0]);
            j += 32;
        }
        assert_eq!(p.tile_off[e + 1] - p.tile_off[e], cnt.div_ceil(32));
    }
    assert_eq!(p.tiles, tiles_ref, "m={m}: tile metadata");
    let n = tiles_ref.len() as u32;
    assert!(n as usize <= w6_max_tiles(ne, nslots));
    // Tiles cover [0, valid) exactly once, in order, each 1..=32 long and inside one expert's range.
    let mut cur = 0u32;
    for t in &p.tiles {
        let (e, st, len) = (t[0] as usize, t[1], t[2]);
        assert!((1..=32).contains(&len) && st == cur);
        assert!(st >= p.offsets[e] && st + len <= p.offsets[e + 1]);
        cur += len;
    }
    assert_eq!(cur as usize, valid);
    let ia = if n == 0 {
        [0, 0, 0, 0, 0, 0, 0, 0]
    } else {
        [4, n, 2, 0, 16, n, 1, 0]
    };
    assert_eq!(p.ia, ia);
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

#[test]
fn wave6a_planner_matches_stable_sort_across_shapes() {
    for &(ne, topk) in &[(256usize, 8usize), (512, 10)] {
        for &m in &[1usize, 15, 32, 33, 256, 512, 2048] {
            let n = m * topk;
            let mut r = Lcg(0x5eed ^ (m as u64) ^ ((ne as u64) << 20));
            let uniform: Vec<u32> = (0..n).map(|_| r.next() % ne as u32).collect();
            let hot: Vec<u32> = (0..n)
                .map(|_| {
                    if r.next() % 8 != 0 {
                        7
                    } else {
                        r.next() % ne as u32
                    }
                })
                .collect();
            let single: Vec<u32> = vec![(ne - 1) as u32; n];
            let sparse: Vec<u32> = (0..n).map(|_| (r.next() % 3) * 5).collect(); // most experts empty
            let oob: Vec<u32> = (0..n)
                .map(|i| match i % 7 {
                    0 => ne as u32,
                    3 => u32::MAX,
                    5 => 0xFFFF,
                    _ => r.next() % ne as u32,
                })
                .collect();
            let all_oob: Vec<u32> = vec![ne as u32 + 3; n];
            for (tag, eid) in [
                ("uniform", &uniform),
                ("hot", &hot),
                ("single", &single),
                ("sparse", &sparse),
                ("oob", &oob),
                ("all_oob", &all_oob),
            ] {
                let res = std::panic::catch_unwind(|| check_plan(eid, m, topk, ne));
                assert!(res.is_ok(), "ne={ne} topk={topk} m={m} {tag}");
            }
        }
    }
}

#[test]
fn wave6a_planner_is_deterministic_and_respects_runtime_ne_and_slot_cap() {
    let (ne, topk, m) = (256, 8, 2048);
    let mut r = Lcg(42);
    let eid: Vec<u32> = (0..m * topk).map(|_| r.next() % ne as u32).collect();
    let a = gpu_model(&eid, m, topk, ne, ne, m * topk);
    let b = gpu_model(&eid, m, topk, ne, ne, m * topk);
    assert_eq!((a.sorted, a.tiles, a.ia), (b.sorted, b.tiles, b.ia));
    // A runtime expert count below the compiled NE drops eids >= ne_rt like out-of-range ids.
    let p = gpu_model(&eid, m, topk, ne, 128, m * topk);
    let valid = eid.iter().filter(|&&e| e < 128).count();
    assert_eq!(p.offsets[ne] as usize, valid);
    assert!(p.tiles.iter().all(|t| t[0] < 128));
    // slot_cap clamps the chunk (scratch never overrun even if the host passed a wider M).
    let p = gpu_model(&eid, m, topk, ne, ne, 1000);
    assert_eq!(p.sorted.len(), 1000);
    assert!(p.sorted.iter().all(|&s| s < 1000));
}

#[test]
fn wave6a_tile_bound_is_exact_and_attained() {
    for &(ne, topk) in &[(256usize, 8usize), (512, 10)] {
        let nslots = W6_MAX_M * topk;
        let bound = w6_max_tiles(ne, nslots);
        // Attain: ne - 1 experts with 1 slot each, the rest on one expert.
        let mut eid: Vec<u32> = (0..ne as u32 - 1).collect();
        eid.resize(nslots, (ne - 1) as u32);
        let p = gpu_model(&eid, W6_MAX_M, topk, ne, ne, nslots);
        let got = p.tiles.len();
        assert!(
            got <= bound && bound - got <= 1,
            "ne={ne}: {got} vs bound {bound}"
        );
        assert!(
            bound <= 1776,
            "fits the ia grid y and the tiles buffer (4096 * 10 worst case = 1776)"
        );
    }
    assert_eq!(w6_max_tiles(256, 16384), 256 + (16384 - 256) / 32);
    assert_eq!(w6_max_tiles(512, 20480), 512 + (20480 - 512) / 32);
    assert_eq!(w6_max_tiles(256, 32768), 256 + (32768 - 256) / 32);
    assert_eq!(w6_max_tiles(512, 40960), 512 + (40960 - 512) / 32);
    assert_eq!(w6_max_tiles(512, 10), 10);
}

// ---------------------------------------------------------------------------------------------------------------
// CPU model of k_stq_k6_gemm_f16_smem_w6
// ---------------------------------------------------------------------------------------------------------------

/// Simdgroup 8x8x8 MMA model: `c += a * b`, products summed in k order in FP32.
fn mma8(c: &mut [f32; 64], a: &[f32; 64], b: &[f32; 64]) {
    for i in 0..8 {
        for j in 0..8 {
            let mut acc = c[i * 8 + j];
            for k in 0..8 {
                acc += a[i * 8 + k] * b[k * 8 + j];
            }
            c[i * 8 + j] = acc;
        }
    }
}

/// Baseline `k_stq_k6_gemm_f16` accumulation: A / B straight from "device" rows (xh padded to 64 rows).
fn gemm_direct(xh: &[f32], w: &[f32], k: usize, m: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    for col0 in (0..n).step_by(128) {
        for m0 in (0..m).step_by(64) {
            for sg in 0..8 {
                let (ti, oj) = (sg >> 2, sg & 3);
                let mut c = [[0f32; 64]; 16];
                for k0 in (0..k).step_by(8) {
                    for i in 0..4 {
                        for j in 0..4 {
                            let mut a = [0f32; 64];
                            let mut b = [0f32; 64];
                            for r in 0..8 {
                                for kk in 0..8 {
                                    let row = m0 + ti * 32 + i * 8 + r;
                                    a[r * 8 + kk] = xh[row * k + k0 + kk];
                                    let col = col0 + oj * 32 + j * 8 + r;
                                    b[kk * 8 + r] = w[col * k + k0 + kk];
                                }
                            }
                            mma8(&mut c[i * 4 + j], &a, &b);
                        }
                    }
                }
                store(&mut y, &c, m0 + ti * 32, col0 + oj * 32, m, n);
            }
        }
    }
    y
}

/// Wave 6A staged model: per BK = 32 the TG copies A (64 x 32, rows >= M zero) and B (128 x 32) into padded smem
/// with the exact per-thread (row = tid / 4, 8-half column chunk = tid % 4) load map, then runs 8-wide K MMAs.
fn gemm_staged(xh: &[f32], w: &[f32], k: usize, m: usize, n: usize) -> Vec<f32> {
    let lds = W6_K6_LDS;
    let mut y = vec![0f32; m * n];
    for col0 in (0..n).step_by(128) {
        for m0 in (0..m).step_by(64) {
            let mut c = vec![[[0f32; 64]; 16]; 8];
            let mut sa = vec![f32::NAN; 64 * lds];
            let mut sb = vec![f32::NAN; 128 * lds];
            for k0 in (0..k).step_by(W6_K6_BK) {
                let mut touched = vec![false; 64 * lds + 128 * lds];
                for tid in 0..256 {
                    let (lr, lc) = (tid >> 2, (tid & 3) * 8);
                    for q in 0..8 {
                        let a_ok = m0 + lr < m;
                        sa[lr * lds + lc + q] = if a_ok {
                            xh[(m0 + lr) * k + k0 + lc + q]
                        } else {
                            0.0
                        };
                        sb[lr * lds + lc + q] = w[(col0 + lr) * k + k0 + lc + q];
                        sb[(64 + lr) * lds + lc + q] = w[(col0 + 64 + lr) * k + k0 + lc + q];
                        for idx in [
                            lr * lds + lc + q,
                            64 * lds + lr * lds + lc + q,
                            64 * lds + (64 + lr) * lds + lc + q,
                        ] {
                            assert!(!touched[idx], "two threads store one smem element");
                            touched[idx] = true;
                        }
                    }
                }
                let covered = touched.iter().filter(|&&t| t).count();
                assert_eq!(
                    covered,
                    (64 + 128) * W6_K6_BK,
                    "every staged element written once"
                );
                for (sg, csg) in c.iter_mut().enumerate() {
                    let (ti, oj) = (sg >> 2, sg & 3);
                    for kk in (0..W6_K6_BK).step_by(8) {
                        for i in 0..4 {
                            for j in 0..4 {
                                let mut a = [0f32; 64];
                                let mut b = [0f32; 64];
                                for r in 0..8 {
                                    for x in 0..8 {
                                        a[r * 8 + x] = sa[(ti * 32 + i * 8 + r) * lds + kk + x];
                                        b[x * 8 + r] = sb[(oj * 32 + j * 8 + r) * lds + kk + x];
                                    }
                                }
                                mma8(&mut csg[i * 4 + j], &a, &b);
                            }
                        }
                    }
                }
            }
            for (sg, csg) in c.iter().enumerate() {
                store(&mut y, csg, m0 + (sg >> 2) * 32, col0 + (sg & 3) * 32, m, n);
            }
        }
    }
    y
}

fn store(y: &mut [f32], c: &[[f32; 64]], r0: usize, c0: usize, m: usize, n: usize) {
    for i in 0..4 {
        for j in 0..4 {
            for r in 0..8 {
                for x in 0..8 {
                    let (t, col) = (r0 + i * 8 + r, c0 + j * 8 + x);
                    if t < m {
                        y[t * n + col] = c[i * 4 + j][r * 8 + x];
                    }
                }
            }
        }
    }
}

fn to_half(v: f32) -> f32 {
    // Quantize to an FP16-representable value (inputs to the MMA are halves).
    let s = 1024.0f32;
    (v * s).round() / s
}

#[test]
fn wave6a_k6_staged_model_matches_baseline_and_naive() {
    let mut r = Lcg(7);
    let mut val = || to_half(((r.next() % 2001) as f32 - 1000.0) / 1000.0);
    for &(m, k, n) in &[
        (1usize, 128usize, 128usize),
        (63, 128, 128),
        (64, 256, 128),
        (65, 128, 256),
        (130, 256, 128),
    ] {
        let rows_pad = m.div_ceil(64) * 64;
        let mut xh: Vec<f32> = (0..rows_pad * k).map(|_| val()).collect();
        // Pad rows (>= M) hold garbage in the shared `stq_xp`; the staged kernel must never let them leak.
        for v in &mut xh[m * k..] {
            *v = f32::NAN;
        }
        let w: Vec<f32> = (0..n * k).map(|_| val()).collect();
        let base = gemm_direct(&xh, &w, k, m, n);
        let staged = gemm_staged(&xh, &w, k, m, n);
        assert_eq!(base.len(), staged.len());
        for (i, (a, b)) in base.iter().zip(&staged).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "m={m} k={k} n={n} idx={i}: same K order => bitwise equal"
            );
        }
        for t in 0..m {
            for col in 0..n {
                let exact: f64 = (0..k)
                    .map(|kk| xh[t * k + kk] as f64 * w[col * k + kk] as f64)
                    .sum();
                let got = staged[t * n + col] as f64;
                assert!(
                    (got - exact).abs() <= 1e-4 * (1.0 + exact.abs()),
                    "m={m} t={t} col={col}"
                );
            }
        }
    }
}

#[test]
fn wave6a_k6_tg_memory_and_bank_layout() {
    assert_eq!(w6_k6_stage_bytes(), (64 * 40 + 128 * 40) * 2);
    assert_eq!(w6_k6_stage_bytes(), 15_360);
    assert_eq!(w6_k6_tg_bytes(), 16_384);
    assert!(w6_k6_tg_bytes() <= 28 * 1024 && w6_k6_tg_bytes() <= 32 * 1024);
    // 8 rows of one 8x8 FP16 fragment (4 words each) hit 8 disjoint 4-bank groups with a 40-half (20-word) stride.
    let mut banks = std::collections::HashSet::new();
    for r in 0..8 {
        for wd in 0..4 {
            assert!(
                banks.insert((r * W6_K6_LDS / 2 + wd) % 32),
                "bank conflict at row {r}"
            );
        }
    }
    // uint4 staging stores stay 16-byte aligned: (lr * 40 + lc) halves with lc in {0, 8, 16, 24}.
    for tid in 0..256 {
        assert_eq!(((tid >> 2) * W6_K6_LDS + (tid & 3) * 8) * 2 % 16, 0);
    }
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for b in w6_moe_tg_bytes(cfg.ne) {
            assert!(b <= 16 * 1024, "{b} B");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Scratch budget
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn wave6a_scratch_plan_aliases_fit_and_budget() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for mo in [6usize, 7, 32, 256, 2048] {
            let p = W6MoePlan::new(&cfg, mo);
            assert_eq!(p.slot_cap, mo * cfg.topk);
            assert!(p.pd_floats >= p.xh_rows * cfg.d, "xh_gu fits pd");
            assert!(p.pd_floats >= p.slot_cap * cfg.inter, "act fits pd");
            assert!(2 * p.gu_floats >= p.xh_rows * cfg.inter, "xh_dn fits gu");
            assert!(p.gu_floats >= p.slot_cap * 2 * cfg.inter);
            assert!(p.blocks * W6_BLK >= p.slot_cap);
        }
        let p = W6MoePlan::new(&cfg, 2048);
        assert!(p.slot_cap <= W6_MAX_M * W6_MAX_TOPK);
        assert!(
            p.new_buf_bytes() < 1 << 20,
            "{} B planner buffers",
            p.new_buf_bytes()
        );
    }
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let (w2, w6) = w6_moe_scratch_bytes(&ModelCfg::qwen4_35b(), 2048, crate::eng::MMAX);
    let extra = w6.saturating_sub(w2);
    assert!(
        extra < 300 << 20,
        "35B pp2048 Wave 6A extra {:.1} MiB",
        mib(extra)
    );
    let (w2, w6) = w6_moe_scratch_bytes(&ModelCfg::qwen38_125b(), 2048, crate::eng::MMAX);
    assert!(w6 > w2);
    eprintln!(
        "wave6a extra scratch @2048: 35B {:.1} MiB, 125B {:.1} MiB",
        mib(extra),
        mib(w6 - w2)
    );
    // At <= 256-row chunks Wave 6A allocates no more MoE scratch than Wave 2 (it drops the Wave 2 MoE inputs).
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let (w2, w6) = w6_moe_scratch_bytes(&cfg, 256, crate::eng::MMAX);
        assert!(w6 <= w2 + (2 << 20), "{} vs {}", w6, w2);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MSL structure, isolation, offline compile
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn wave6a_library_structure_and_isolation() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let base = stq_msl_for(&cfg);
        let src = wave6a_library_src(&cfg);
        assert!(src.starts_with(&base), "stq.metal must prefix wave6a.metal");
        assert!(
            !base.contains("_w6") && !base.contains("STQ_W6_"),
            "Wave 6A leaked into stq.metal"
        );
        for n in WAVE6A_KERNELS {
            assert!(src.contains(&format!("kernel void {n}(")), "{n}");
            assert!(!kernel_names().iter().any(|k| k == n));
        }
        let slots = W6_MAX_M * cfg.topk;
        assert!(src.contains(&format!("STQ_W6_MAX_SLOTS = {slots}u;")));
        assert!(src.contains(&format!(
            "STQ_W6_MAX_TILES = {}u;",
            w6_max_tiles(cfg.ne, slots)
        )));
        assert!(src.contains(&format!("STQ_W6_NTILES_IDX = {}u;", 3 * cfg.ne + 2)));
        let c = body(&src, "k_stq_moe_count_w6");
        assert!(c.contains("if (v < ne) e = ushort(v);"), "OOB eid guard");
        assert!(
            c.contains("r += (j < tid) ? same : 0u;"),
            "stable in-block rank"
        );
        let p = body(&src, "k_stq_moe_plan_w6");
        assert!(p.contains("mem_flags::mem_device | mem_flags::mem_threadgroup"));
        assert!(p.contains("if (e < ne)") && p.contains("if (dst < nslots) sorted[dst] = s;"));
        assert!(p.contains("ia[1] = n;") && p.contains("ia[5] = n;"));
        for k in ["k_stq_egu_mma_h_m32_w6", "k_stq_edn_mma_h_m32_w6"] {
            let b = body(&src, k);
            assert!(b.contains("threadgroup float sm[32 * 128];"));
            assert!(b.contains("simdgroup_matrix<float, 8, 8> acc[16];"));
            assert_eq!(b.matches("stq_w6_moe_mma<").count(), STQ_RATES.len());
        }
        assert!(src.contains("tile.count > STQ_W6_MTILE"));
        let g = body(&src, "k_stq_k6_gemm_f16_smem_w6");
        assert!(
            g.contains("const uint4 va = a_ok ?") && g.contains(": uint4(0u);"),
            "tail-M zero fill"
        );
        assert!(g.contains("if (t < M) {"), "tail-M bounded store");
        assert_eq!(
            g.matches("threadgroup float sm[").count(),
            1,
            "one aliased TG buffer"
        );
        // The Wave 2 MTILE = 16 kernels stay byte-identical inside stq.metal.
        for n in ["k_stq_egu_mma_h", "k_stq_edn_mma_h", "k_stq_k6_gemm_f16"] {
            assert_eq!(body(&base, n), body(&src, n));
        }
    }
}

/// Offline `xcrun metal` with the `check_hygiene.sh` flags; `None` when the toolchain is absent.
fn offline_compile(path: &std::path::Path) -> Option<(bool, String)> {
    let probe = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output()
        .ok()?;
    if !probe.status.success() {
        return None;
    }
    let out = std::process::Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.2",
            "-Wall",
            "-Wextra",
            "-Werror",
        ])
        .arg("-fno-fast-math")
        .arg("-c")
        .arg(path)
        .arg("-o")
        .arg(path.with_extension("air"))
        .output()
        .ok()?;
    Some((
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

#[test]
fn wave6a_library_compiles_offline_with_zero_warnings() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6a_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, cfg) in [
        ("wave6a_35b.metal", ModelCfg::qwen4_35b()),
        ("wave6a_125b.metal", ModelCfg::qwen38_125b()),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, wave6a_library_src(&cfg)).unwrap();
        match offline_compile(&path) {
            None => eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}"),
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name}: {stderr}"),
        }
    }
}
