//! CPU-only tests for ADR-0003 Wave 2 toggles, per-open config binding, chunk planning, and scratch sizing.

use super::*;
use crate::model_cfg::ModelCfg;
use std::collections::HashMap;

fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let m: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k| m.get(k).cloned()
}

#[test]
fn wave2_toggle_defaults_and_parsing() {
    let d = Wave2Cfg::from_lookup(lookup(&[])).unwrap();
    assert_eq!(d, Wave2Cfg::default());
    assert_eq!(
        (d.prefill_m, d.moe_half, d.unpack_k6, d.tail_merge_max),
        (None, false, false, 0)
    );
    assert_eq!(crate::prefill::PREFILL_M_DEFAULT, 256);
    assert_eq!(crate::prefill::PREFILL_M_MAX, 4096);
    assert_eq!(
        crate::prefill::resolve_prefill_m(None, true).unwrap(),
        256,
        "default chunk must stay 256 until M4 ABBA qualifies more"
    );
    let on = Wave2Cfg::from_lookup(lookup(&[
        (ENV_PREFILL_M, " 2048 "),
        (ENV_MOE_HALF, "1"),
        (ENV_UNPACK_K6, "1"),
        (ENV_TAIL_MERGE_MAX, "512"),
    ]))
    .unwrap();
    assert_eq!(
        on,
        Wave2Cfg {
            prefill_m: Some(2048),
            moe_half: true,
            unpack_k6: true,
            tail_merge_max: 512
        }
    );
    for m in ["1", "256", "512", "1024", "2048", "4096"] {
        assert!(parse_prefill_m(Some(m)).unwrap().is_some());
    }
    for bad in ["0", "4097", "-1", "abc", "1e3"] {
        assert!(parse_prefill_m(Some(bad)).is_err(), "{bad}");
    }
    assert_eq!(parse_prefill_m(Some("  ")).unwrap(), None);
    for bad in ["2", "true", "on", "01"] {
        assert!(parse_flag(ENV_MOE_HALF, Some(bad)).is_err(), "{bad}");
    }
    assert!(!parse_flag(ENV_UNPACK_K6, Some("0")).unwrap());
    assert_eq!(parse_tail_merge(None).unwrap(), 0);
    assert_eq!(parse_tail_merge(Some("512")).unwrap(), 512);
    assert!(parse_tail_merge(Some("513")).is_err());
    assert!(Wave2Cfg::from_lookup(lookup(&[(ENV_MOE_HALF, "yes")])).is_err());
}

#[test]
fn wave2_chunk_and_tail_merge_planning_256_to_2048() {
    for chunk_m in [256usize, 512, 1024, 2048, 4096] {
        for tail in [0usize, 64, 512] {
            let cap = alloc_rows(chunk_m, tail);
            assert!(cap <= crate::prefill::PREFILL_M_MAX && cap >= chunk_m);
            for p in [
                1usize, 255, 256, 257, 511, 2048, 2049, 2100, 2560, 4096, 4097, 8191,
            ] {
                for start in [0usize, 1, 7] {
                    if start >= p {
                        continue;
                    }
                    let chunks = plan_chunks_tail(start, p, chunk_m, tail, cap);
                    let mut pos = start;
                    for &(c0, mc) in &chunks {
                        assert_eq!(c0, pos, "contiguous");
                        assert!((1..=cap).contains(&mc), "mc={mc} cap={cap}");
                        pos += mc;
                    }
                    assert_eq!(pos, p, "coverage p={p} chunk_m={chunk_m} tail={tail}");
                    let base = crate::prefill::plan_chunks(start, p, chunk_m);
                    let merged = base.len() - chunks.len();
                    assert!(merged <= 1);
                    if tail == 0 {
                        assert_eq!(chunks, base);
                    }
                    let (sched, sync) = conv_schedule_for(&chunks, start, p);
                    assert_eq!(sched.len(), chunks.len());
                    let last = sync.map(|(_, d)| d).unwrap_or(sched.last().unwrap().1);
                    assert_eq!(last, 2 * ((p - 1) % 2) + 1);
                    if tail == 0 {
                        let (s0, y0) = crate::prefill::gdn_conv_parity_schedule(start, p, chunk_m);
                        assert_eq!((s0, y0), (sched, sync));
                    }
                }
            }
        }
    }
    // 256 + 255 tail merges (511 <= 768 rows); 2048 + 52 merges (2100 <= 2560); 4096 + 52 cannot exceed 4096.
    assert_eq!(
        plan_chunks_tail(0, 511, 256, 512, alloc_rows(256, 512)),
        vec![(0, 511)]
    );
    assert_eq!(
        plan_chunks_tail(0, 2100, 2048, 512, alloc_rows(2048, 512)),
        vec![(0, 2100)]
    );
    assert_eq!(
        plan_chunks_tail(0, 4148, 4096, 512, alloc_rows(4096, 512)),
        vec![(0, 4096), (4096, 52)]
    );
    assert_eq!(alloc_rows(2048, 512), 2560);
    assert_eq!(alloc_rows(4096, 512), 4096);
    assert_eq!(alloc_rows(256, 0), 256);
}

#[test]
fn wave2_gdn_sub_batches_chain_conv_windows() {
    for mt in [1usize, 255, 256, 257, 512, 1000, 2048, 4096] {
        let subs = sub_batches(mt, PF_SUB_M);
        assert_eq!(subs.iter().map(|&(_, m)| m).sum::<usize>(), mt);
        assert!(subs.iter().all(|&(_, m)| (1..=PF_SUB_M).contains(&m)));
        for (in_cs, out_cs) in [(1usize, 3usize), (3, 1)] {
            let plan = gdn_sub_plan(subs.len(), in_cs, out_cs);
            assert_eq!(plan.first().unwrap().0, CsRef::Layer(in_cs));
            assert_eq!(plan.last().unwrap().1, CsRef::Layer(out_cs));
            for w in plan.windows(2) {
                assert_eq!(
                    w[0].1, w[1].0,
                    "sub-batch j+1 must read sub-batch j's window"
                );
            }
            assert!(plan.iter().all(|&(i, o)| i != o), "no in-place window");
            if subs.len() == 1 {
                assert_eq!(plan, vec![(CsRef::Layer(in_cs), CsRef::Layer(out_cs))]);
            }
        }
    }
    // CPU conv4 window chaining: sub-batched windows equal one pass over the whole chunk.
    let seq: Vec<f32> = (0..700).map(|t| ((t * 13) as f32 * 0.03).sin()).collect();
    let roll = |win: [f32; 3], rows: &[f32]| -> [f32; 3] {
        let mut v: Vec<f32> = win.to_vec();
        v.extend_from_slice(rows);
        let n = v.len();
        [v[n - 3], v[n - 2], v[n - 1]]
    };
    let full = roll([0.1, 0.2, 0.3], &seq);
    let mut win = [0.1, 0.2, 0.3];
    for (r0, m) in sub_batches(seq.len(), PF_SUB_M) {
        win = roll(win, &seq[r0..r0 + m]);
    }
    assert_eq!(full, win);
}

#[test]
fn wave2_scratch_bytes_and_stage_capacity_at_2048() {
    // K6 unpack scratch: <= 33 MiB, 128-col chunks, checked overflow.
    const MIB: usize = 1 << 20;
    assert!(K6_UNPACK_SCRATCH_BYTES <= 33 * MIB);
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for (k, n) in [
            (cfg.d, cfg.gdn_ch()),
            (cfg.d, cfg.mix_proj_max()),
            (cfg.mix_out_max(), cfg.d),
            (cfg.d, cfg.sh_inter),
            (cfg.sh_inter, cfg.d),
        ] {
            if k % 128 != 0 || n % 128 != 0 {
                continue;
            }
            let nc = k6_unpack_cols(k, n, K6_UNPACK_SCRATCH_BYTES).expect("fits");
            assert!(nc % 128 == 0 && nc <= n && nc * k * 2 <= K6_UNPACK_SCRATCH_BYTES);
            assert!(k6_unpack_eligible(
                true,
                true,
                256,
                k,
                n,
                K6_UNPACK_SCRATCH_BYTES
            ));
            assert!(!k6_unpack_eligible(
                true,
                true,
                255,
                k,
                n,
                K6_UNPACK_SCRATCH_BYTES
            ));
            assert!(!k6_unpack_eligible(
                false,
                true,
                2048,
                k,
                n,
                K6_UNPACK_SCRATCH_BYTES
            ));
            assert!(!k6_unpack_eligible(
                true,
                false,
                2048,
                k,
                n,
                K6_UNPACK_SCRATCH_BYTES
            ));
        }
        assert!(moe_xh_bytes(cfg.d, cfg.inter, cfg.topk).unwrap() < 64 * MIB);
        assert!(moe_sc_bytes(cfg.topk).unwrap() < MIB);
        let base = prefill_scratch_bytes(&cfg, 256, &Wave2Cfg::default());
        let all = Wave2Cfg {
            prefill_m: Some(2048),
            moe_half: true,
            unpack_k6: true,
            tail_merge_max: 0,
        };
        let wide = prefill_scratch_bytes(&cfg, 2048, &all);
        let delta = wide - base;
        eprintln!(
            "wave2 scratch arch={}: M=256 default {:.1} MiB, M=2048 all toggles {:.1} MiB (delta {:.1} MiB)",
            cfg.model_type,
            base as f64 / MIB as f64,
            wide as f64 / MIB as f64,
            delta as f64 / MIB as f64
        );
        assert!(
            delta < 3 * (1u64 << 29),
            "scratch delta must stay < 1.5 GiB"
        );
        // MoE-only scratch must not grow past 256 rows.
        assert_eq!(moe_rows(2048), 256);
        assert_eq!(moe_rows(100), 100);
    }
    assert_eq!(k6_unpack_cols(128, 128, 1024), None);
    assert_eq!(k6_unpack_cols(130, 128, K6_UNPACK_SCRATCH_BYTES), None);
    assert_eq!(
        k6_unpack_cols(usize::MAX, 128, K6_UNPACK_SCRATCH_BYTES),
        None
    );
    assert_eq!(moe_xh_bytes(usize::MAX, 1, 10), None);
    assert_eq!(xp_rows(2048), 2048);
    assert_eq!(xp_rows(300), 320);
    assert_eq!(xp_rows(1), 64);
    // Chunk rows vs context capacity and PLE stage ring.
    for tmax in [4096usize, 32768] {
        let nslot = tmax + 64;
        for m in [256usize, 512, 1024, 2048, 4096] {
            assert!(validate_chunk_rows(m, tmax, nslot).is_ok());
            assert!(
                crate::backend::open_guards::validate_stage_capacity(nslot * 64, nslot, 64).is_ok()
            );
        }
        assert!(validate_chunk_rows(4097, tmax, nslot).is_err());
        assert!(validate_chunk_rows(0, tmax, nslot).is_err());
    }
    assert!(validate_chunk_rows(2048, 1024, 4096).is_err());
    assert!(validate_chunk_rows(2048, 4096, 1024).is_err());
}

#[test]
fn wave2_msl_kernels_emitted_and_barrier_free_k_loops() {
    let src = crate::stq_kern::stq_msl_for(&ModelCfg::qwen4_35b());
    for n in crate::stq_kern::WAVE2_KERNELS {
        assert!(src.contains(&format!("kernel void {n}(")), "missing {n}");
        assert!(crate::stq_kern::kernel_names().iter().any(|k| k == n));
    }
    let body = |start: &str, end: &str| -> String {
        let a = src.find(start).unwrap_or_else(|| panic!("{start}"));
        let b = a + src[a..].find(end).unwrap_or_else(|| panic!("{end}"));
        src[a..b].to_string()
    };
    let moe_loop = body(
        "static inline void stq_w2_moe_mma(",
        "// Spill the 8 accumulators",
    );
    assert_eq!(moe_loop.matches("threadgroup_barrier").count(), 0);
    let gemm_k = body(
        "kernel void k_stq_k6_gemm_f16(",
        "threadgroup float sm[32 * 128];",
    );
    assert_eq!(gemm_k.matches("threadgroup_barrier").count(), 0);
    assert!(src.contains("clamp(v, -STQ_W2_HALF_MAX, STQ_W2_HALF_MAX)"));
}

/// Pre-Wave 2 (`29b6a06`) M-proportional scratch bytes: `mm` rows everywhere, `stq_xp` = `max(mm, 32)` rows.
fn baseline_scratch_bytes(cfg: &ModelCfg, m: usize) -> u64 {
    let w = |x: usize| x as u64;
    let mm = w(m.max(crate::eng::MMAX));
    let dense = 3 * w(cfg.h())
        + w((cfg.mix_out_nsl_max() * cfg.d).max(cfg.hc_part_elems()))
        + w(cfg.hc_lr)
        + w(cfg.hc_blk_elems())
        + w(cfg.d)
        + w(cfg.hc)
        + w(cfg.mix_proj_max())
        + 2 * w(cfg.mix_out_max())
        + w(cfg.ple_dim)
        + w(cfg.idx_qk_out())
        + w(cfg.idx_q_dim())
        + w(cfg.d);
    let moe = w(cfg.rsh())
        + 2 * w(cfg.topk)
        + w(cfg.topk * 2 * cfg.inter)
        + w(cfg.topk * cfg.inter)
        + w(cfg.sh_inter)
        + w(cfg.pd_slots() * cfg.d);
    4 * mm * (dense + moe) + mm.max(32) * w(cfg.mix_out_max()) * 2
}

#[test]
fn wave2_default_scratch_identical_to_baseline_at_m32_and_m256() {
    // Gate 5: with every toggle unset the session allocates ZERO extra Wave 2 buffers and every M-proportional
    // buffer keeps its pre-Wave 2 size (no 64-row `stq_xp` padding, MoE rows = chunk rows) at --prefill-m 32 / 256.
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        for m in [32usize, 256] {
            let mm = m.max(crate::eng::MMAX);
            for stq in [false, true] {
                let plan = w2_buf_plan(&cfg, &WAVE2_OFF, stq, m, crate::eng::MMAX).unwrap();
                assert!(plan.is_empty(), "m={m} stq={stq}: extra buffers {plan:?}");
            }
            assert_eq!(Wave2Cfg::default(), WAVE2_OFF);
            assert!(!WAVE2_OFF.any());
            assert_eq!(alloc_rows(m, WAVE2_OFF.tail_merge_max), m);
            assert_eq!(moe_rows(m), m);
            assert_eq!(stq_xp_rows(mm, false), mm.max(32));
            assert_eq!(w2_scratch_bytes(&cfg, m, &WAVE2_OFF), 0);
            assert_eq!(
                prefill_scratch_bytes(&cfg, m, &WAVE2_OFF),
                baseline_scratch_bytes(&cfg, m),
                "m={m}: default scratch bytes drifted from the baseline"
            );
        }
        // Each toggle adds only its own buffers (and the 64-row `stq_xp` padding only with UNPACK_K6).
        let k6 = Wave2Cfg {
            unpack_k6: true,
            ..WAVE2_OFF
        };
        let kinds = |w: &Wave2Cfg, m: usize| -> Vec<W2Buf> {
            let p = w2_buf_plan(&cfg, w, true, m, crate::eng::MMAX).unwrap();
            p.iter().map(|&(b, _)| b).collect()
        };
        assert_eq!(kinds(&k6, 32), vec![W2Buf::K6W, W2Buf::K6Sc]);
        assert_eq!(stq_xp_rows(32, true), 64);
        assert!(w2_buf_plan(&cfg, &k6, false, 32, crate::eng::MMAX)
            .unwrap()
            .is_empty());
        let moe = Wave2Cfg {
            moe_half: true,
            ..WAVE2_OFF
        };
        assert_eq!(kinds(&moe, 256), vec![W2Buf::MoeXh, W2Buf::MoeSc]);
        assert_eq!(kinds(&WAVE2_OFF, 257), vec![W2Buf::GdnCs0, W2Buf::GdnCs1]);
    }
}

#[test]
fn wave2_non_utf8_toggle_is_a_config_error() {
    use std::env::VarError;
    let unset = Wave2Cfg::from_var_lookup(|_| Err(VarError::NotPresent)).unwrap();
    assert_eq!(unset, WAVE2_OFF);
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        for name in [
            ENV_PREFILL_M,
            ENV_MOE_HALF,
            ENV_UNPACK_K6,
            ENV_TAIL_MERGE_MAX,
        ] {
            let bad = std::ffi::OsString::from_vec(vec![b'1', 0xff, 0xfe]);
            let r = Wave2Cfg::from_var_lookup(|k| {
                if k == name {
                    Err(VarError::NotUnicode(bad.clone()))
                } else {
                    Err(VarError::NotPresent)
                }
            });
            let e = r.expect_err("non-UTF-8 value must be rejected");
            assert!(e.contains(name) && e.contains("UTF-8"), "{e}");
        }
    }
    assert_eq!(
        env_value("X", Err(VarError::NotPresent)).unwrap(),
        None::<String>
    );
    assert_eq!(env_value("X", Ok("1".into())).unwrap(), Some("1".into()));
}

#[test]
fn wave2_from_env_is_fresh_across_reopen_cycles() {
    // Pure injected lookup sequence (no process-wide env mutation in parallel test runs, R2-m2).
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
                .ok_or(std::env::VarError::NotPresent)
        }
    };
    // Open #1 with MOE_HALF=1 -> open #2 unset (fresh, no cached state) -> open #3 malformed rejected.
    let (w1, m1) = open_cfg(env(&[(ENV_MOE_HALF, "1")]), 256, 4096, 4096 + 64).unwrap();
    assert!(w1.moe_half && m1 == 256);
    let (w2, m2) = open_cfg(env(&[]), 256, 4096, 4096 + 64).unwrap();
    assert!(!w2.moe_half && m2 == 256);
    assert!(open_cfg(env(&[(ENV_MOE_HALF, "2")]), 256, 4096, 4096 + 64).is_err());
    // ERALLM_METAL_PREFILL_M overrides --prefill-m; oversized chunks fail per open.
    assert_eq!(open_cfg(env(&[]), 32, 4096, 4160).unwrap(), (WAVE2_OFF, 32));
    let (w, m) = open_cfg(env(&[(ENV_PREFILL_M, "1024")]), 256, 4096, 4160).unwrap();
    assert_eq!((w.prefill_m, m), (Some(1024), 1024));
    assert!(open_cfg(env(&[(ENV_PREFILL_M, "2048")]), 256, 1024, 4160).is_err());
}
