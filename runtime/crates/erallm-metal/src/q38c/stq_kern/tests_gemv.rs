use super::tests_core::{cpu_lane_read, cpu_word_at};
use super::*;
use crate::stq::{trellis_lut, unpack_tile, TENSOR_CORE_PERM};

/// CPU mirror of the `k_stq_k6_gemv_m*` branch-free N=96 window (lane-constant indices).
fn cpu_gemv_bits(words: &[u32], g: usize) -> (u32, u32) {
    let last = (48 * (g + 1) - 1) >> 5;
    let prev = if last == 0 { 47 } else { last - 1 };
    let odd = (g & 1) != 0;
    let wc = if odd {
        prev
    } else if prev == 0 {
        47
    } else {
        prev - 1
    };
    let sa: u32 = if odd { 0 } else { 16 };
    let sb = 16 - sa;
    let (a, b, c) = (words[last], words[prev], words[wc]);
    ((a >> sa) | ((b << 16) << sb), (b >> sa) | ((c << 16) << sb))
}

/// (k_row, n_col) of weight j of group g in the GEMV lane mapping (lane = g).
fn gemv_slot(g: usize, j: usize) -> (usize, usize) {
    let (fm, fn_) = (g >> 2, (g & 3) * 2);
    let k = fn_ + (j & 1) + if (j & 2) != 0 { 8 } else { 0 };
    let n = fm + if (j & 4) != 0 { 8 } else { 0 };
    (k, n)
}

fn cpu_unscaled96(cw: u16) -> f32 {
    let (mult, mask) = crate::stq::trellis_w15_pair(96).unwrap();
    let p = ((cw as u32) & 0x7FFF).wrapping_mul(mult) & mask;
    let s = crate::stq::f32_to_f16(
        crate::stq::f16_to_f32((p & 0xFFFF) as u16) + crate::stq::f16_to_f32((p >> 16) as u16),
    );
    crate::stq::f16_to_f32(s)
}

#[test]
fn stq_kern_k6_gemv_branchless_window_and_slot_mapping() {
    let lut = trellis_lut(96);
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u16 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 16) as u16
    };
    for _trial in 0..64 {
        let tile_hw: Vec<u16> = (0..96).map(|_| next_u16()).collect();
        let words: Vec<u32> = tile_hw
            .chunks_exact(2)
            .map(|c| (c[0] as u32) | ((c[1] as u32) << 16))
            .collect();
        let want = unpack_tile(&tile_hw, 96, &lut);
        for g in 0..32usize {
            assert_eq!(
                cpu_gemv_bits(&words, g),
                cpu_lane_read(&words, 96, g),
                "branch-free window g={g}"
            );
            let bits = cpu_gemv_bits(&words, g);
            for j in 0..8usize {
                let sh = (48 - 6 * (j + 1)) as u32;
                let cw = cpu_word_at(bits, sh);
                let (k, n) = gemv_slot(g, j);
                assert_eq!(
                    lut[cw as usize],
                    want[k * 16 + n],
                    "slot g={g} j={j} -> (k={k}, n={n})"
                );
                // unscaled half decode * 4096 (the epilogue scale) is exact vs the LUT value
                assert_eq!(
                    cpu_unscaled96(cw) * 4096.0,
                    crate::stq::f16_to_f32(lut[cw as usize]),
                    "scale g={g} j={j}"
                );
            }
        }
    }
    // The 32 lanes x 8 slots cover the 16x16 tile exactly once.
    let mut seen = [0u8; 256];
    for g in 0..32 {
        for j in 0..8 {
            let (k, n) = gemv_slot(g, j);
            seen[k * 16 + n] += 1;
        }
    }
    assert!(seen.iter().all(|&c| c == 1));
}

/// CPU emulation of `k_stq_k6_gemv_m*` (same lane mapping, K-split order, quad + fixed-order smem reduction).
fn cpu_gemv(
    tr_words: &[u32],
    xp: &[Vec<u16>],
    svh: &[u16],
    it: usize,
    ot: usize,
    nsg: usize,
    tps: usize,
    tks: usize,
    obs: usize,
    fused: bool,
) -> Vec<Vec<f32>> {
    let (ntb, m) = (8 / tps, xp.len());
    let nks = nsg / ntb;
    let h = |b: u16| crate::stq::f16_to_f32(b);
    let mut out = vec![vec![0f32; ot * 16]; m];
    for tg in 0..ot / 8 {
        // red[t][ks][128]
        let mut red = vec![vec![vec![0f32; 128]; nks]; m];
        for sg in 0..nsg {
            let (tb, ks) = (sg % ntb, sg / ntb);
            // per lane accumulators [lane][t][j][lo/hi]
            let mut acc = vec![vec![vec![[0f32; 2]; tps]; m]; 32];
            let mut tk = ks;
            while tk < it {
                let base = tg * obs + tb * tps * 48 + tk * tks;
                for (lane, al) in acc.iter_mut().enumerate() {
                    let fn_ = (lane & 3) * 2;
                    for j in 0..tps {
                        let w = &tr_words[base + j * 48..base + j * 48 + 48];
                        let bits = cpu_gemv_bits(w, lane);
                        let p: Vec<f32> = (0..8)
                            .map(|jj| cpu_unscaled96(cpu_word_at(bits, (48 - 6 * (jj + 1)) as u32)))
                            .collect();
                        for (t, at) in al.iter_mut().enumerate() {
                            let x = |o: usize| h(xp[t][tk * 16 + fn_ + o]);
                            let lo = &mut at[j][0];
                            *lo = p[0].mul_add(x(0), *lo);
                            *lo = p[1].mul_add(x(1), *lo);
                            *lo = p[2].mul_add(x(8), *lo);
                            *lo = p[3].mul_add(x(9), *lo);
                            let hi = &mut at[j][1];
                            *hi = p[4].mul_add(x(0), *hi);
                            *hi = p[5].mul_add(x(1), *hi);
                            *hi = p[6].mul_add(x(8), *hi);
                            *hi = p[7].mul_add(x(9), *hi);
                        }
                    }
                }
                tk += nks;
            }
            // quad xor-shuffle reduction (xor 1 then xor 2), identical on all 4 lanes
            for t in 0..m {
                for j in 0..tps {
                    for v in 0..2 {
                        let s1: Vec<f32> = (0..32)
                            .map(|l| acc[l][t][j][v] + acc[l ^ 1][t][j][v])
                            .collect();
                        let s2: Vec<f32> = (0..32).map(|l| s1[l] + s1[l ^ 2]).collect();
                        for l in 0..32 {
                            if (l & 3) == (j & 3) {
                                let col = (tb * tps + j) * 16 + (l >> 2) + 8 * v;
                                red[t][ks][col] = s2[l];
                            }
                        }
                    }
                }
            }
        }
        for t in 0..m {
            let mut v: Vec<f32> = red[t][0].clone();
            for r in red[t].iter().skip(1) {
                for c in 0..128 {
                    v[c] += r[c];
                }
            }
            for x in v.iter_mut() {
                *x *= 4096.0;
            }
            if fused {
                crate::stq::h128_inplace_f32(&mut v);
                for c in 0..128 {
                    v[c] *= h(svh[tg * 128 + c]);
                }
            }
            out[t][tg * 128..tg * 128 + 128].copy_from_slice(&v);
        }
    }
    out
}

#[test]
fn stq_kern_k6_gemv_cpu_emulation_matches_kernel_ref_and_tg_major_layout() {
    // IT = 16 divides nks = 16; IT = 40 (125B sh.down, 40 mod 16 = 8) and IT = 8 (< nks) leave idle / partial K-splits.
    for it in [16usize, 40, 8] {
        let ot = 16usize; // N = 256 (2 H128 blocks)
        let mut rng: u64 = 0x2545_F491_4F6C_DD1D ^ (it as u64);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let tr: Vec<u16> = (0..it * ot * 96).map(|_| (next() >> 16) as u16).collect();
        let words: Vec<u32> = tr
            .chunks_exact(2)
            .map(|c| (c[0] as u32) | ((c[1] as u32) << 16))
            .collect();
        let suh: Vec<u16> = (0..it * 16)
            .map(|_| crate::stq::f32_to_f16(0.5 + ((next() % 1000) as f32) / 1000.0))
            .collect();
        let svh: Vec<u16> = (0..ot * 16)
            .map(|_| crate::stq::f32_to_f16(0.5 + ((next() % 1000) as f32) / 1000.0))
            .collect();
        let xs: Vec<Vec<f32>> = (0..6)
            .map(|_| {
                (0..it * 16)
                    .map(|_| ((next() % 20001) as f32 / 10000.0 - 1.0) * 0.5)
                    .collect()
            })
            .collect();
        // x_prep exactly as k_stq_h128_pre: half(H128(x * suh))
        let xp: Vec<Vec<u16>> = xs
            .iter()
            .map(|x| {
                let mut t: Vec<f32> = x
                    .iter()
                    .zip(&suh)
                    .map(|(&a, &s)| a * crate::stq::f16_to_f32(s))
                    .collect();
                crate::stq::h128_inplace_f32(&mut t);
                t.iter().map(|&v| crate::stq::f32_to_f16(v)).collect()
            })
            .collect();
        let refs: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| crate::stq::project_f64_kernel_ref(x, &tr, &suh, &svh, it, ot, 96))
            .collect();
        let rep = k6_repack_tg_major(&words, it, ot);
        // Baseline M = 1..3 plus ADR-0003 Wave 4 M = 4..6 (`wave4_k6_m6.metal`): every token bitwise == M = 1.
        for &(m, nsg, tps) in K6_GEMV_CFGS.iter().chain(&WAVE4_K6_GEMV_CFGS) {
            let got = cpu_gemv(&words, &xp[..m], &svh, it, ot, nsg, tps, ot * 48, 384, true);
            // MTP exactness (emulated): row t of the M-token config == the M = 1 config on token t alone, bitwise.
            let (_, nsg1, tps1) = K6_GEMV_CFGS[0];
            for t in 0..m {
                let one = cpu_gemv(
                    &words,
                    &xp[t..t + 1],
                    &svh,
                    it,
                    ot,
                    nsg1,
                    tps1,
                    ot * 48,
                    384,
                    true,
                );
                assert_eq!(
                    got[t], one[0],
                    "m={m} token {t} differs from the M = 1 config bitwise (it={it})"
                );
            }
            for t in 0..m {
                let num: f64 = got[t]
                    .iter()
                    .zip(&refs[t])
                    .map(|(&g, &r)| (g as f64 - r).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let den: f64 = refs[t].iter().map(|r| r * r).sum::<f64>().sqrt();
                assert!(got[t].iter().all(|v| v.is_finite()));
                assert!(
                    num / den < 1e-5,
                    "gemv m={m} t={t} it={it} rel err {:.3e}",
                    num / den
                );
            }
            // TG-major [OT/8, IT, 8, 48] layout through the stride args is bit-identical to the on-disk layout.
            let got_rep = cpu_gemv(&rep, &xp[..m], &svh, it, ot, nsg, tps, 384, it * 384, true);
            assert_eq!(got, got_rep, "tg-major strides diverged (m={m}, it={it})");
        }
    }
}

/// CPU emulation of `k_stq_k6_sk_m*` + `k_stq_k6_red_h128` (fused H128_pre, contiguous H128-block split-K across S TGs).
fn cpu_k6_sk(
    tr_words: &[u32],
    xp: &[Vec<u16>],
    svh: &[u16],
    it: usize,
    ot: usize,
    nsg: usize,
    tps: usize,
    split_k: usize,
    fused: bool,
) -> Vec<Vec<f32>> {
    let (ntb, m, n, nb) = (8 / tps, xp.len(), ot * 16, it / 8);
    let nks = nsg / ntb;
    let h = |b: u16| crate::stq::f16_to_f32(b);
    let mut part = vec![0f32; split_k * m * n];
    for blk in 0..ot / 8 {
        for s_id in 0..split_k {
            let b_start = (nb * s_id) / split_k;
            let b_end = (nb * (s_id + 1)) / split_k;
            let mut red = vec![vec![vec![0f32; 128]; nks]; m];
            for sg in 0..nsg {
                let (tb, ks) = (sg % ntb, sg / ntb);
                let mut acc = vec![vec![vec![[0f32; 2]; tps]; m]; 32];
                let mut b0 = b_start;
                while b0 < b_end {
                    let bn = (b_end - b0).min(8);
                    let mut tk = ks;
                    while tk < bn * 8 {
                        let tk_g = b0 * 8 + tk;
                        let base = blk * 384 + tb * tps * 48 + tk_g * ot * 48;
                        for (lane, al) in acc.iter_mut().enumerate() {
                            let fn_ = (lane & 3) * 2;
                            for j in 0..tps {
                                let w = &tr_words[base + j * 48..base + j * 48 + 48];
                                let bits = cpu_gemv_bits(w, lane);
                                let p: Vec<f32> = (0..8)
                                    .map(|jj| {
                                        cpu_unscaled96(cpu_word_at(
                                            bits,
                                            (48 - 6 * (jj + 1)) as u32,
                                        ))
                                    })
                                    .collect();
                                for (t, at) in al.iter_mut().enumerate() {
                                    let x = |o: usize| h(xp[t][tk_g * 16 + fn_ + o]);
                                    let lo = &mut at[j][0];
                                    *lo = p[0].mul_add(x(0), *lo);
                                    *lo = p[1].mul_add(x(1), *lo);
                                    *lo = p[2].mul_add(x(8), *lo);
                                    *lo = p[3].mul_add(x(9), *lo);
                                    let hi = &mut at[j][1];
                                    *hi = p[4].mul_add(x(0), *hi);
                                    *hi = p[5].mul_add(x(1), *hi);
                                    *hi = p[6].mul_add(x(8), *hi);
                                    *hi = p[7].mul_add(x(9), *hi);
                                }
                            }
                        }
                        tk += nks;
                    }
                    b0 += 8;
                }
                for t in 0..m {
                    for j in 0..tps {
                        for v in 0..2 {
                            let s1: Vec<f32> = (0..32)
                                .map(|l| acc[l][t][j][v] + acc[l ^ 1][t][j][v])
                                .collect();
                            let s2: Vec<f32> = (0..32).map(|l| s1[l] + s1[l ^ 2]).collect();
                            for l in 0..32 {
                                if (l & 3) == 0 {
                                    let col = (tb * tps + j) * 16 + (l >> 2) + 8 * v;
                                    red[t][ks][col] = s2[l];
                                }
                            }
                        }
                    }
                }
            }
            for t in 0..m {
                for c in 0..128 {
                    let mut sum = red[t][0][c];
                    for k in 1..nks {
                        sum += red[t][k][c];
                    }
                    part[(s_id * m + t) * n + blk * 128 + c] = sum;
                }
            }
        }
    }
    // Stage 2: k_stq_k6_red_h128
    let mut out = vec![vec![0f32; n]; m];
    for blk in 0..ot / 8 {
        for t in 0..m {
            let mut v = vec![0f32; 128];
            for s_id in 0..split_k {
                let pb = (s_id * m + t) * n + blk * 128;
                for c in 0..128 {
                    v[c] += part[pb + c];
                }
            }
            for x in v.iter_mut() {
                *x *= 4096.0;
            }
            if fused {
                crate::stq::h128_inplace_f32(&mut v);
                for c in 0..128 {
                    v[c] *= h(svh[blk * 128 + c]);
                }
            }
            out[t][blk * 128..blk * 128 + 128].copy_from_slice(&v);
        }
    }
    out
}

#[test]
fn stq_kern_k6_sk_cpu_emulation_and_split_k_invariants() {
    // Test Split-K stage1 + stage2 across S in {1, 2, 4, 5, 10}, including non-divisible NB=5, S=2 and NB=20, S=10.
    for &(it, s_k) in &[(16usize, 2usize), (40, 5), (40, 2), (80, 10), (80, 4)] {
        let ot = 16usize;
        let mut rng: u64 = 0x517C_C1B7_2722_0A95 ^ ((it as u64) << 8) ^ (s_k as u64);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let tr: Vec<u16> = (0..it * ot * 96).map(|_| (next() >> 16) as u16).collect();
        let words: Vec<u32> = tr
            .chunks_exact(2)
            .map(|c| (c[0] as u32) | ((c[1] as u32) << 16))
            .collect();
        let suh: Vec<u16> = (0..it * 16)
            .map(|_| crate::stq::f32_to_f16(0.5 + ((next() % 1000) as f32) / 1000.0))
            .collect();
        let svh: Vec<u16> = (0..ot * 16)
            .map(|_| crate::stq::f32_to_f16(0.5 + ((next() % 1000) as f32) / 1000.0))
            .collect();
        let xs: Vec<Vec<f32>> = (0..6)
            .map(|_| {
                (0..it * 16)
                    .map(|_| ((next() % 20001) as f32 / 10000.0 - 1.0) * 0.5)
                    .collect()
            })
            .collect();
        let xp: Vec<Vec<u16>> = xs
            .iter()
            .map(|x| {
                let mut t: Vec<f32> = x
                    .iter()
                    .zip(&suh)
                    .map(|(&a, &s)| a * crate::stq::f16_to_f32(s))
                    .collect();
                crate::stq::h128_inplace_f32(&mut t);
                t.iter().map(|&v| crate::stq::f32_to_f16(v)).collect()
            })
            .collect();
        let refs: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| crate::stq::project_f64_kernel_ref(x, &tr, &suh, &svh, it, ot, 96))
            .collect();
        for &(m, nsg, tps) in K6_SK_CFGS.iter().chain(&WAVE4_K6_SK_CFGS) {
            let got = cpu_k6_sk(&words, &xp[..m], &svh, it, ot, nsg, tps, s_k, true);
            let (_, nsg1, tps1) = K6_SK_CFGS[0];
            for t in 0..m {
                let one = cpu_k6_sk(&words, &xp[t..t + 1], &svh, it, ot, nsg1, tps1, s_k, true);
                assert_eq!(
                    got[t], one[0],
                    "sk m={m} t={t} it={it} S={s_k} differs bitwise from M=1"
                );
                let num: f64 = got[t]
                    .iter()
                    .zip(&refs[t])
                    .map(|(&g, &r)| (g as f64 - r).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let den: f64 = refs[t].iter().map(|r| r * r).sum::<f64>().sqrt();
                assert!(
                    got[t].iter().all(|v| v.is_finite()) && num / den < 1e-5,
                    "sk err {:.3e}",
                    num / den
                );
            }
        }
    }
    // Check k6_split_k bounds across every real 125B and 35B dense shape (max partial buffer <= 256K floats).
    for cfg in [ModelCfg::qwen38_125b(), ModelCfg::qwen4_35b()] {
        let shapes = [
            (cfg.d, cfg.gdn_ch()),
            (cfg.d, cfg.gdn_vd()),
            (cfg.gdn_vd(), cfg.d),
            (cfg.d, cfg.qsa_qrows()),
            (cfg.d, cfg.qsa_kvrows()),
            (cfg.d, cfg.idx_qk_out()),
            (cfg.qsa_out_dim(), cfg.d),
            (cfg.d, cfg.sh_inter),
            (cfg.sh_inter, cfg.d),
            (cfg.d, cfg.vocab),
        ];
        for (k, n) in shapes {
            let sk = k6_split_k(k, n);
            assert!(sk >= 1 && sk <= k / 128, "bad S={sk} for ({k},{n})");
            if sk > 1 {
                // Wave 4 M = 6 reuses the baseline 1 MiB `stq_k6p` (no extra allocation).
                assert!(
                    sk * 6 * n <= 256 * 1024,
                    "S={sk} x 6 x {n} exceeds 256K float scratch"
                );
            }
        }
    }
}

#[test]
fn wave4_k6_split_k_partials_fit_baseline_scratch_at_m6_for_every_shape() {
    // `stq_k6p` is `256 * 1024` floats for every session. Sweep all `K, N <= 32K` multiples of 128: every Split-K branch
    // keeps `S * 6 * N <= 184_320` floats (worst: N = 6144, S = 5), so `m_live = 6` never needs opt-in sizing.
    let mut worst = 0usize;
    for kb in 1..=256usize {
        for nb in 1..=256usize {
            let (k, n) = (kb * 128, nb * 128);
            let sk = k6_split_k(k, n);
            if sk > 1 {
                worst = worst.max(sk * 6 * n);
            }
        }
    }
    assert!(worst <= 256 * 1024, "worst S x 6 x N = {worst}");
    assert_eq!(worst, 5 * 6 * 6144);
}
