use super::*;

#[test]
fn qsa_trap4_valid_group_sizes_and_ix_proj_dims() {
    // Trap #4: Qwen4-35B-A3B has nq=16, nkv=2 -> gqa=8 -> divisors are {1,2,4,8}, NOT {3,6,12}.
    for g in [0, 1, 2, 4, 8] {
        assert!(
            qsa_g_valid_for(g, 16, 2),
            "expected g={g} valid for nq=16, nkv=2"
        );
    }
    for g in [3, 6, 12] {
        assert!(
            !qsa_g_valid_for(g, 16, 2),
            "expected g={g} INVALID for nq=16, nkv=2 (Trap #4)"
        );
    }
    // Qwen3.8-125B has nq=24, nkv=2 -> gqa=12 -> divisors are {1,2,3,4,6,12}, NOT 8.
    for g in [0, 1, 2, 3, 4, 6, 12] {
        assert!(
            qsa_g_valid_for(g, 24, 2),
            "expected g={g} valid for nq=24, nkv=2"
        );
    }
    assert!(
        !qsa_g_valid_for(8, 24, 2),
        "expected g=8 INVALID for nq=24, nkv=2"
    );

    // Verify k_ix_proj input width parameterized to d=2048 while IX_OUT stays 640 ((4+1)*128).
    let src35 = qsa_msl_rope_cfg(
        4096,
        &crate::stq::RopeConfig::default_qwen4(),
        2048,
        4,
        1,
        128,
        4,
    );
    assert!(src35.contains("IX_IN_D = 2048u, IX_IN_W = 512u, IX_IN_G64 = 32u, IX_OUT = 640u"));
    let src125 = qsa_msl_rope_cfg(
        4096,
        &crate::stq::RopeConfig::default_qwen4(),
        2560,
        4,
        1,
        128,
        4,
    );
    assert!(src125.contains("IX_IN_D = 2560u, IX_IN_W = 640u, IX_IN_G64 = 40u, IX_OUT = 640u"));
}

#[test]
fn qsa_1m_context_tiled_topk_no_ixnw_tg_arrays_and_cpu_parity() {
    // Verify 1M context MSL uses tiled 256-word selection + 2048-bin radix (no IXNW-sized TG arrays).
    let src_1m = qsa_msl_rope_cfg(
        1_048_576,
        &crate::stq::RopeConfig::default_qwen4(),
        2048,
        4,
        1,
        128,
        4,
    );
    assert!(
        !src_1m.contains("[IXNW]"),
        "1M context QSA MSL must not allocate threadgroup[IXNW] arrays"
    );
    assert!(src_1m.contains("inline void ix_select_tiled("));
    assert!(src_1m.contains("threadgroup atomic_uint hist[2048]"));

    // Pure-CPU mirror of `ix_key` + `k_ix_topk2` (11/11/10 radix + tiled 256-word extraction) vs exact sort.
    let ix_key = |v: f32| -> u32 {
        let u = v.to_bits();
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    };
    let sim_topk2 = |scores: &[f32], topk: usize| -> Vec<u32> {
        let cnt = scores.len();
        let mut rem = topk as u32;
        let mut pfx = 0u32;
        for &(sh, nb) in &[(21u32, 2048usize), (10u32, 2048usize), (0u32, 1024usize)] {
            let mut hist = vec![0u32; nb];
            let sh_hi = sh + if nb == 2048 { 11 } else { 10 };
            for &v in scores {
                let k = ix_key(v);
                if sh_hi == 32 || (k >> sh_hi) == pfx {
                    hist[((k >> sh) as usize) & (nb - 1)] += 1;
                }
            }
            let mut acc = 0u32;
            let mut chosen = 0u32;
            for b in (0..nb).rev() {
                if acc + hist[b] >= rem {
                    chosen = b as u32;
                    rem -= acc;
                    break;
                }
                acc += hist[b];
            }
            pfx = (pfx << if nb == 2048 { 11 } else { 10 }) | chosen;
        }
        let thresh = pfx;
        let ngt = scores.iter().filter(|&&v| ix_key(v) > thresh).count();
        let mut need_eq = topk - ngt;
        let mut out = Vec::with_capacity(topk);
        for tile in (0..cnt).step_by(256 * 32) {
            let tile_end = (tile + 256 * 32).min(cnt);
            for i in tile..tile_end {
                let k = ix_key(scores[i]);
                if k > thresh {
                    out.push(i as u32);
                } else if k == thresh && need_eq > 0 {
                    out.push(i as u32);
                    need_eq -= 1;
                }
            }
        }
        out
    };

    // Test 1: Random scores across >1 tile (12000 blocks > 8192 tile width) with NaN/negatives/duplicates.
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let mut scores = Vec::with_capacity(12_000);
    for i in 0..12_000usize {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let v = if i % 17 == 0 {
            0.5f32
        } else {
            ((x % 20000) as f32 - 10000.0) * 0.01
        };
        scores.push(v);
    }
    let got = sim_topk2(&scores, 512);
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| ix_key(scores[b]).cmp(&ix_key(scores[a])).then(a.cmp(&b)));
    let mut want: Vec<u32> = idx[..512].iter().map(|&i| i as u32).collect();
    want.sort_unstable();
    assert_eq!(
        got, want,
        "tiled topk2 must match exact sorted top-512 indices (lowest-index tie break)"
    );

    // Test 2: All identical scores (extreme tie storm across multiple tiles).
    let ties = vec![1.25f32; 10_000];
    let got_ties = sim_topk2(&ties, 512);
    let want_ties: Vec<u32> = (0..512u32).collect();
    assert_eq!(got_ties, want_ties);
}

#[test]
fn qsa_ix_post_pf_and_ring_pf_parity_vs_sequential() {
    // Pure-CPU mirror of `k_ix_post_pf` + `k_ix_ring_pf` vs sequential `k_ix_post` across arbitrary chunk splits
    // (including non-multiple-of-4 pos0 and mt < 8).
    let total = 300usize;
    let keys: Vec<f32> = (0..total)
        .map(|p| ((p as f32 * 0.173).sin() * 3.0) + 0.01 * p as f32)
        .collect();

    // Sequential reference (`k_ix_post` pooling order).
    let mut ring_ref = [0.0f32; 8];
    let mut ik_ref = vec![f32::NAN; total / 4];
    for pos in 0..total {
        let kr = keys[pos];
        ring_ref[pos & 7] = kr;
        if (pos & 3) == 3 {
            let mut m = 0.0f32;
            for j in 0..3 {
                m += ring_ref[(pos - 3 + j) & 7];
            }
            m += kr;
            ik_ref[pos >> 2] = m / 4.0;
        }
    }

    // Batched `k_ix_post_pf` + `k_ix_ring_pf` across awkward variable chunk sizes (1, 2, 3, 5, 7, 13, 64, 205).
    let splits = [1usize, 2, 3, 5, 7, 13, 64, total - 95];
    let mut ring_pf = [0.0f32; 8];
    let mut ik_pf = vec![f32::NAN; total / 4];
    let mut pos0 = 0usize;
    for &mt in &splits {
        let b_start = pos0 / 4;
        let n_blocks = (pos0 + mt) / 4 - b_start;
        for b_idx in 0..n_blocks {
            let b = b_start + b_idx;
            let p0_blk = b * 4;
            let mut m = 0.0f32;
            for j in 0..4 {
                let pj = p0_blk + j;
                m += if pj >= pos0 {
                    keys[pj]
                } else {
                    ring_pf[pj & 7]
                };
            }
            ik_pf[b] = m / 4.0;
        }
        let n_copy = mt.min(8);
        let t0 = mt - n_copy;
        for u in 0..n_copy {
            let t = t0 + u;
            ring_pf[(pos0 + t) & 7] = keys[pos0 + t];
        }
        pos0 += mt;
    }
    assert_eq!(pos0, total);
    for b in 0..ik_ref.len() {
        assert_eq!(
            ik_pf[b].to_bits(),
            ik_ref[b].to_bits(),
            "block {b} mismatch"
        );
    }
    for r in 0..8 {
        assert_eq!(
            ring_pf[r].to_bits(),
            ring_ref[r].to_bits(),
            "ring slot {r} mismatch"
        );
    }
}
