//! 0-GPU tests for ADR-0003 Metal Wave 6G-2:
//! - Wave 6A planner `cfg.w` (`tile_rows = 32` default vs `64` for `MOE_SMAT=1`) and `pre_{gu,dn}_w6` `w6.z`
//! - MoE SMAT `k_stq_{egu,edn}_smat_w6d` widened to 2x8 (256 threads = 8 SGs x 16 cols, `W6D_MOE_MTILE = 64`,
//!   `acc[2][MB_R]` <= 32 FP32 regs/lane, 8192 B TG smem) covering `cnt in {1, 7, 8, 9, 32, 33, 63, 64}`
//! - `PREFILL_M_MAX = 4096` across Wave 2 / 6A / 6C / 6D / 6E, dynamic `W6eScr` sizing, checked `Scr` byte math,
//!   zero default delta at `M = 256`, and no-silent-fallback `RuntimeError::Config` open contracts.

use super::msl_prefill_wave6::*;
use super::msl_wave6d_smat::*;
use super::wave6d_cfg::*;
use super::*;
use crate::hc2m16::wave6_hc_cfg::{
    check_capacity as hc_check_capacity, index_bounds as hc_index_bounds,
    open_check_at as hc_open_check_at, HcPfScrBytes,
};
use crate::prefill::{PREFILL_M_DEFAULT, PREFILL_M_MAX};
use crate::qsa::wave6e::{
    index_bounds as w6e_index_bounds, open_check_at as w6e_open_check_at, qmask_bytes_for,
    skip_bytes_for, ENV_W6E_QSA_MASKED, W6E_MAX_M,
};
use crate::wave2::{
    open_cfg_w6_model_at, parse_prefill_m, w2_buf_plan, w6_index_bounds, ENV_MOE_HALF,
    ENV_PREFILL_M, ENV_W6_PF_MOE2048, WAVE2_OFF,
};
use erallm_runtime::RuntimeError;
use std::collections::HashMap;

fn body<'s>(src: &'s str, head: &str) -> &'s str {
    let b = &src[src.find(head).unwrap_or_else(|| panic!("{head}"))..];
    &b[..b.find("\n}\n").unwrap() + 2]
}

fn lk(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let m: HashMap<String, String> = kv
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent)
}

/// CPU mirror of `k_stq_moe_count_w6` + `k_stq_moe_plan_w6` with `cfg.w = raw_tile_rows`.
fn plan_model(
    eid: &[u32],
    m: usize,
    topk: usize,
    ne_cfg: usize,
    slot_cap: usize,
    raw_tile_rows: usize,
) -> (Vec<[u32; 4]>, Vec<u32>, usize) {
    let max_slots = W6_MAX_M * topk;
    let nslots = (m.min(W6_MAX_M) * topk).min(max_slots).min(slot_cap);
    let nblk = w6_blocks(nslots);
    let tile_rows = w6_norm_tile_rows(raw_tile_rows);
    let max_tiles = w6_max_tiles(ne_cfg, max_slots);
    let mut rank = vec![u32::MAX; nslots];
    let mut blk_cnt = vec![0u32; nblk * ne_cfg];
    for b in 0..nblk {
        let s0 = b * W6_BLK;
        let n = W6_BLK.min(nslots - s0);
        let mut s_h = vec![0u32; ne_cfg];
        let s_e: Vec<u32> = (0..n)
            .map(|t| {
                let v = eid[s0 + t];
                if (v as usize) < ne_cfg {
                    v
                } else {
                    0xFFFF
                }
            })
            .collect();
        for tid in 0..n {
            let e = s_e[tid];
            if e == 0xFFFF {
                continue;
            }
            let (mut r, mut tot) = (0u32, 0u32);
            for (j, &ej) in s_e.iter().enumerate() {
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
    let mut c = vec![0u32; ne_cfg];
    for e in 0..ne_cfg {
        for b in 0..nblk {
            let i = b * ne_cfg + e;
            let v = blk_cnt[i];
            blk_cnt[i] = c[e];
            c[e] += v;
        }
    }
    let mut off = vec![0u32; ne_cfg];
    let mut toff = vec![0u32; ne_cfg];
    let (mut c_acc, mut t_acc) = (0u32, 0u32);
    for e in 0..ne_cfg {
        off[e] = c_acc;
        toff[e] = t_acc;
        c_acc += c[e];
        t_acc += c[e].div_ceil(tile_rows as u32);
    }
    let mut tiles = Vec::new();
    for e in 0..ne_cfg {
        let nt = c[e].div_ceil(tile_rows as u32);
        for j in 0..nt {
            let ti = (toff[e] + j) as usize;
            if ti < max_tiles {
                let tr = tile_rows as u32;
                tiles.push([e as u32, off[e] + j * tr, tr.min(c[e] - j * tr), 0]);
            }
        }
    }
    let mut sorted = vec![u32::MAX; nslots];
    for (s, &e_u32) in eid.iter().enumerate().take(nslots) {
        let e = e_u32 as usize;
        if e < ne_cfg {
            let dst = off[e] + blk_cnt[(s / W6_BLK) * ne_cfg + e] + rank[s];
            if (dst as usize) < nslots {
                sorted[dst as usize] = s as u32;
            }
        }
    }
    (tiles, sorted, c_acc as usize)
}

#[test]
fn wave6g2_moe_plan_tile_rows_32_and_64_at_m4096() {
    assert_eq!(W6_MAX_M, 4096);
    assert_eq!(W6_MTILE, 32);
    assert_eq!(W6_MTILE_MAX, 64);
    assert_eq!(W6_XH_PAD_ROWS, 64);
    assert_eq!(w6_norm_tile_rows(0), 32);
    assert_eq!(w6_norm_tile_rows(1), 32);
    assert_eq!(w6_norm_tile_rows(32), 32);
    assert_eq!(w6_norm_tile_rows(48), 48);
    assert_eq!(w6_norm_tile_rows(64), 64);
    assert_eq!(w6_norm_tile_rows(128), 64);
    // 125B max chunk: 4096 * 10 = 40960 slots -> exactly 160 blocks of 256.
    assert_eq!(w6_max_slots(8), 32768);
    assert_eq!(w6_max_slots(10), 40960);
    assert_eq!(w6_blocks(40960), 160);
    for &(ne, topk) in &[(256usize, 8usize), (512, 10)] {
        let nslots = W6_MAX_M * topk;
        let mut st = 0x662u64 ^ ((ne as u64) << 16);
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        // Mix of hot experts, sparse experts, and out-of-range ids at full M = 4096.
        let eid: Vec<u32> = (0..nslots)
            .map(|i| match i % 11 {
                0 => ne as u32 + 2,
                1 | 2 => 3,
                _ => next() % ne as u32,
            })
            .collect();
        let (t0, s0, v0) = plan_model(&eid, W6_MAX_M, topk, ne, nslots, 0);
        let (t32, s32, v32) = plan_model(&eid, W6_MAX_M, topk, ne, nslots, 32);
        let (t64, s64, v64) = plan_model(&eid, W6_MAX_M, topk, ne, nslots, 64);
        assert_eq!((&t0, &s0, v0), (&t32, &s32, v32), "cfg.w=0 must match 32");
        assert_eq!(
            (&s64, v64),
            (&s32, v32),
            "sorted order identical across tile_rows"
        );
        assert!(
            t64.len() < t32.len(),
            "MTILE=64 reduces tile count: {} vs {}",
            t64.len(),
            t32.len()
        );
        assert!(t64.len() <= w6_max_tiles_for(ne, nslots, 64));
        assert!(w6_max_tiles_for(ne, nslots, 64) <= w6_max_tiles(ne, nslots));
        let mut covered = 0u32;
        let mut saw_gt32 = false;
        for &[e, st_off, cnt, _] in &t64 {
            assert!((e as usize) < ne && (1..=64).contains(&cnt));
            assert_eq!(st_off, covered);
            saw_gt32 |= cnt > 32;
            for k in 0..cnt {
                let slot = s64[(st_off + k) as usize] as usize;
                assert_eq!(eid[slot], e);
            }
            covered += cnt;
        }
        assert!(saw_gt32 && covered as usize == v64);
        // Worst-case bound attained for tile_rows = 64.
        let mut worst: Vec<u32> = (0..ne as u32 - 1).collect();
        worst.resize(nslots, (ne - 1) as u32);
        let (tw, _, _) = plan_model(&worst, W6_MAX_M, topk, ne, nslots, 64);
        let b64 = w6_max_tiles_for(ne, nslots, 64);
        assert!(tw.len() <= b64 && b64 - tw.len() <= 1);
    }
    // Pre-rotation TG-x stride covers every row r < cnt for cnt <= 64 on both 35B (D_H128=16) and 125B (20).
    for gx in [16usize, 20] {
        for cnt in [1usize, 7, 8, 9, 32, 33, 63, 64] {
            let mut seen = vec![0u8; cnt];
            for tgx in 0..gx {
                for r in crate::wave2::moe_pre_rows(tgx, gx, cnt) {
                    seen[r] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "gx={gx} cnt={cnt}");
        }
    }
}

#[test]
fn wave6g2_moe_smat_mtile64_coverage_rates_and_dispatch_anchors() {
    assert_eq!(
        (
            W6D_MOE_MTILE,
            W6D_MOE_THREADS,
            W6D_TG_BYTES,
            W6D_MOE_TG_BYTES
        ),
        (64, 256, 4096, 8192)
    );
    assert_eq!(
        (w6d_moe_tile_rows(false), w6d_moe_tile_rows(true)),
        (32, 64)
    );
    assert_eq!(
        (
            w6d_moe_dispatch_threads(false),
            w6d_moe_dispatch_threads(true)
        ),
        (128, 256)
    );
    for (cnt, want_mb) in [
        (1, 1),
        (7, 1),
        (8, 1),
        (9, 2),
        (32, 4),
        (33, 5),
        (63, 8),
        (64, 8),
    ] {
        let mb_r = w6d_mb_r(cnt);
        assert_eq!(mb_r, want_mb, "cnt={cnt}");
        assert!(
            2 * mb_r <= 16,
            "max 16 simdgroup_matrix = 32 FP32 regs/lane"
        );
    }
    // 8 SGs x 2 8-col blocks cover 128 cols; 8 SGs x 1 row cover 8 epilogue rows.
    let mut cols = [0u8; 128];
    for sg in 0..8 {
        for nb in 0..2 {
            for fm in 0..8 {
                cols[sg * 16 + nb * 8 + fm] += 1;
            }
        }
    }
    assert!(cols.iter().all(|&c| c == 1));
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    let rate = body(&src, "static inline void stq_w6d_moe_rate(");
    for mb in 1..=7 {
        assert!(rate.contains(&format!(
            "case {}u: stq_w6d_moe_run<N, OT, K, {mb}u, GU>(",
            mb - 1
        )));
    }
    assert!(rate.contains("default: stq_w6d_moe_run<N, OT, K, 8u, GU>("));
    let mrun = body(&src, "static inline void stq_w6d_moe_run(");
    assert!(mrun.contains("simdgroup_matrix<float, 8, 8> acc[2][MB_R];"));
    assert!(mrun.contains("simdgroup_matrix<half, 8, 8> a[2][2];"));
    assert!(mrun.contains("stq_w6d_a_frags<N, 1u>(wp, g, a);"));
    assert!(mrun.contains("stq_w6d_mma_step<2u, MB_R>("));
    assert!(mrun.contains("stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 1.0f);"));
    assert!(mrun.contains("const uint r = sg;") && !mrun.contains("sg * 2u"));
    assert_eq!(mrun.matches("threadgroup_barrier").count(), 2);
    // All 9 STQ_RATES wired in both MoE kernels; Wave 6A planner / pre kernels support cfg.w / w6.z.
    for n in STQ_RATES {
        assert!(src.contains(&format!(
            "case {n}u: stq_w6d_moe_rate<{n}u, STQ_OT_I, STQ_D, true>"
        )));
        assert!(src.contains(&format!(
            "case {n}u: stq_w6d_moe_rate<{n}u, STQ_IT_D, STQ_I, false>"
        )));
    }
    let w6a_msl = wave6a_library_src(&ModelCfg::qwen4_35b());
    assert!(w6a_msl.contains("const uint tile_rows = stq_w6_tile_rows(cfg.w);"));
    assert_eq!(
        w6a_msl
            .matches("max_tile = stq_w6_tile_rows(w6.z);")
            .count(),
        2
    );
    assert_eq!(
        w6a_msl
            .matches("stq_w6_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, max_tile, tile)")
            .count(),
        2
    );
    // Host dispatch wiring in enc_wave6a.rs: w6_moe_abi -> plan_cfg / w6c, 128 thr for pre, abi.mma_threads for mma.
    let enc = include_str!("../eng/enc_wave6a.rs");
    for needle in [
        "crate::stq_kern::wave6d_cfg::w6_moe_abi(",
        "abi.plan_cfg.as_ptr()",
        "abi.w6c.as_ptr()",
        "run_ia(name, &b, ia_edn, 128);",
        "abi.mma_threads,",
    ] {
        assert!(enc.contains(needle), "enc_wave6a.rs missing {needle}");
    }
}

#[test]
fn wave6g2_moe_abi_and_bounds_at_m4096() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let p = W6MoePlan::try_new(&cfg, PREFILL_M_MAX).unwrap();
        assert_eq!(p.slot_cap, PREFILL_M_MAX * cfg.topk);
        assert_eq!(p.xh_rows, p.slot_cap + 64);
        assert!(p.pd_floats >= p.xh_rows * cfg.d && p.pd_floats >= p.slot_cap * cfg.inter);
        assert!(
            2 * p.gu_floats >= p.xh_rows * cfg.inter && p.gu_floats >= p.slot_cap * 2 * cfg.inter
        );
        let a32 = w6_moe_abi(PREFILL_M_MAX, cfg.ne, p.slot_cap, p.xh_rows, false).unwrap();
        let a64 = w6_moe_abi(PREFILL_M_MAX, cfg.ne, p.slot_cap, p.xh_rows, true).unwrap();
        assert_eq!(a32.plan_cfg, [4096, cfg.ne as u32, p.slot_cap as u32, 32]);
        assert_eq!(a32.w6c, [p.xh_rows as u32, p.slot_cap as u32, 32, 0]);
        assert_eq!(a32.mma_threads, 128);
        assert_eq!(a64.plan_cfg, [4096, cfg.ne as u32, p.slot_cap as u32, 64]);
        assert_eq!(a64.w6c, [p.xh_rows as u32, p.slot_cap as u32, 64, 0]);
        assert_eq!(a64.mma_threads, 256);
        assert!(w6_index_bounds(&cfg, PREFILL_M_MAX).is_ok());
        assert!(w6d_k6_bounds(&cfg, PREFILL_M_MAX).is_ok());
        assert!(W6MoePlan::try_new(&cfg, usize::MAX).is_err());
        let open_all = open_cfg_w6_model_at(
            lk(&[
                (ENV_PREFILL_M, "4096"),
                (ENV_MOE_HALF, "1"),
                (ENV_W6_PF_MOE2048, "1"),
                (ENV_W6D_K6_SMAT, "1"),
                (ENV_W6D_MOE_SMAT, "1"),
            ]),
            256,
            8192,
            8192,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(open_all.2, 4096);
        assert!(open_all.1.pf_moe2048 && open_all.1.w6d.k6_smat && open_all.1.w6d.moe_smat);
    }
    // Reject invalid ABI ranges and overflows.
    assert!(w6_moe_abi(0, 256, 8, 72, true).is_err());
    assert!(w6_moe_abi(4097, 256, 4097 * 8, 4097 * 8 + 64, true).is_err());
    assert!(w6_moe_abi(16, 0, 128, 192, true).is_err());
    assert!(w6_moe_abi(16, 513, 128, 192, true).is_err());
    assert!(w6_moe_abi(16, 256, 128, 128 + 32, true).is_err());
    assert!(w6_moe_abi(16, 256, u32::MAX as usize, usize::MAX, true).is_err());
    // u32 wrap at M = 4096 rejected by w6_index_bounds (2 * 40960 * 65536 > 2^32).
    let mut wide = ModelCfg::qwen38_125b();
    wide.inter = 65536;
    assert!(w6_index_bounds(&wide, 4096)
        .unwrap_err()
        .contains("u32::MAX"));
}

#[test]
fn wave6g2_m4096_qsa_hc_scratch_and_no_silent_fallback() {
    assert_eq!(
        (PREFILL_M_DEFAULT, PREFILL_M_MAX, W6E_MAX_M),
        (256, 4096, 4096)
    );
    assert_eq!(parse_prefill_m(Some("4096")), Ok(Some(4096)));
    for bad in ["0", "4097", "abc", "-1"] {
        let e = parse_prefill_m(Some(bad)).unwrap_err();
        assert!(matches!(
            Err::<(), _>(e).map_err(RuntimeError::Config),
            Err(RuntimeError::Config(_))
        ));
    }
    // Dynamic W6eScr sizing: 256 -> 64 KiB / 1 KiB; 4096 -> 1 MiB / 16 KiB.
    assert_eq!(
        (qmask_bytes_for(256), skip_bytes_for(256)),
        (Some(65_536), Some(1024))
    );
    assert_eq!(
        (qmask_bytes_for(4096), skip_bytes_for(4096)),
        (Some(1 << 20), Some(16 << 10))
    );
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        // Default M = 256: zero extra Wave 2 scratch buffers.
        assert!(
            w2_buf_plan(&cfg, &WAVE2_OFF, true, PREFILL_M_DEFAULT, crate::eng::MMAX)
                .unwrap()
                .is_empty()
        );
        // QSA Wave 6E + HC Wave 6C at M = 4096 pass every index bound & open check.
        assert!(w6e_index_bounds((cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd), 32768, 512, 4096).is_ok());
        assert!(w6e_open_check_at(
            true,
            &cfg,
            (4096, 0),
            (32768, 512),
            lk(&[(ENV_W6E_QSA_MASKED, "1")]),
            None,
            None
        )
        .is_ok());
        assert!(w6e_open_check_at(
            true,
            &cfg,
            (4097, 0),
            (32768, 512),
            lk(&[(ENV_W6E_QSA_MASKED, "1")]),
            None,
            None
        )
        .is_err());
        assert!(hc_index_bounds(cfg.d, cfg.hc_lr, 4096).is_ok());
        assert!(
            hc_open_check_at(true, (cfg.d, cfg.hc_lr, cfg.hc), (4096, 0), lk(&[]), None).is_ok()
        );
        let m = 4096u64;
        let scr_b = HcPfScrBytes {
            h: 4 * m * 4 * cfg.d as u64,
            n: 4 * m * 4 * cfg.d as u64,
            part: 4 * m * 16 * cfg.hc_lr as u64,
            blk: 4 * m * cfg.hc_blk_elems() as u64,
            mixed: 4 * m * cfg.d as u64,
            inj: 4 * m * 4,
            br: 4 * m * cfg.d as u64,
        };
        assert!(hc_check_capacity(cfg.d, cfg.hc_lr, 4096, &scr_b).is_ok());
        // Checked Scr byte math succeeds at M = 4096 and rejects usize overflow cleanly.
        let part_elems = crate::eng::checked_scr_elems("part", &[cfg.mix_out_nsl_max(), cfg.d])
            .unwrap()
            .max(cfg.hc_part_elems());
        for (lbl, f) in [
            ("h", &[4096, cfg.h()][..]),
            ("part", &[4096, part_elems]),
            ("proj", &[4096, cfg.mix_proj_max()]),
            ("gu", &[4096, cfg.topk, 2, cfg.inter]),
            ("pd", &[4096, cfg.pd_slots(), cfg.d]),
        ] {
            let elems = crate::eng::checked_scr_elems(lbl, f).unwrap();
            assert!(crate::eng::checked_scr_f32_bytes(lbl, elems).is_ok());
        }
        assert!(crate::eng::checked_scr_elems("ovf", &[usize::MAX, 2]).is_err());
        assert!(crate::eng::checked_scr_f32_bytes("ovf", usize::MAX).is_err());
    }
}
