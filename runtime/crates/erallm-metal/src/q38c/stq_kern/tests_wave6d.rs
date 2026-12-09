//! 0-GPU tests for ADR-0003 Metal Wave 6D: the branchless K6 lane reader (exhaustive vs `stq_lane_read<96>`),
//! strict toggles + exclusion / dependency / batched-prefill / STQ open rules, diagnostic-load OFF, `wave6d_smat.metal`
//! structure (4096 B dense / 8192 B MoE TG memory, zero-barrier L1 K loops), baseline `stq.metal` / `wave6a.metal` unchanged,
//! and an offline `xcrun metal -Werror` compile for both archs. Lane-level GEMM models live in `tests_wave6d_mma.rs`.

use super::msl_wave6d_smat::*;
use super::tests_core::{cpu_lane_read, cpu_word_at};
use super::wave6d_cfg::*;
use super::*;
use crate::stq::{trellis_lut, unpack_tile, TENSOR_CORE_PERM};
use crate::wave2::{
    open_cfg_w6, w6_preflight_stq, w6_require_batch, Wave6aCfg, DIAG_WAVES, ENV_FUSE, ENV_MOE_HALF,
    ENV_PREFILL_PF, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM, ENV_W6_PF_MOE2048, WAVE6A_OFF,
};
use std::collections::HashMap;

/// CPU mirror of MSL `stq_lane_read_k6_bl` (line for line).
fn cpu_lane_read_k6_bl(words: &[u32], g: u32) -> (u32, u32) {
    let end = 48 * (g + 1);
    let last = (end - 1) >> 5;
    let prev = if last == 0 { 47 } else { last - 1 };
    let third = if prev == 0 { 47 } else { prev - 1 };
    let (a, b, c) = (
        words[last as usize],
        words[prev as usize],
        words[third as usize],
    );
    let s = ((g & 1) ^ 1) << 4;
    let lo = if s != 0 { (a >> 16) | (b << 16) } else { a };
    let hi = if s != 0 { (b >> 16) | (c << 16) } else { b };
    (lo, hi)
}

fn body<'s>(src: &'s str, head: &str) -> &'s str {
    let b = &src[src.find(head).unwrap_or_else(|| panic!("{head}"))..];
    &b[..b.find("\n}\n").unwrap() + 2]
}

#[test]
fn wave6d_branchless_k6_reader_is_bit_identical_for_every_lane() {
    let mut st: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st as u32
    };
    let mut tiles: Vec<Vec<u32>> = (0..4096)
        .map(|_| (0..48).map(|_| next()).collect())
        .collect();
    tiles.push(vec![0; 48]);
    tiles.push(vec![u32::MAX; 48]);
    tiles.push((0..48).map(|i| 0xAAAA_5555u32.rotate_left(i)).collect());
    tiles.push((0..48u32).map(|i| i.wrapping_mul(0x0101_0101)).collect());
    let mut diff_bits = 0u32;
    for words in &tiles {
        for g in 0..32u32 {
            let (a, b) = cpu_lane_read_k6_bl(words, g);
            let (x, y) = cpu_lane_read(words, 96, g as usize);
            diff_bits += (a ^ x).count_ones() + (b ^ y).count_ones();
        }
    }
    assert_eq!(
        diff_bits, 0,
        "branchless K6 reader differs from stq_lane_read<96>"
    );
    // Every word index stays inside the 48-word tile.
    for g in 0..32u32 {
        let last = (48 * (g + 1) - 1) >> 5;
        assert!((1..48).contains(&last), "g={g}");
    }
    // Full-tile decode through the branchless reader == `stq::unpack_tile`.
    let lut = trellis_lut(96);
    for words in tiles.iter().take(64) {
        let hw: Vec<u16> = words
            .iter()
            .flat_map(|w| [*w as u16, (*w >> 16) as u16])
            .collect();
        let want = unpack_tile(&hw, 96, &lut);
        let mut got = [0u16; 256];
        for g in 0..32usize {
            let bits = cpu_lane_read_k6_bl(words, g as u32);
            for j in 0..8usize {
                let sh = (48 - (((j + 1) * 96) >> 4)) as u32;
                got[TENSOR_CORE_PERM[g * 8 + j] as usize] = lut[cpu_word_at(bits, sh) as usize];
            }
        }
        assert_eq!(got, want);
    }
    // The MSL is the mirrored code and branch-free.
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    let f = body(&src, "static inline uint2 stq_lane_read_k6_bl(");
    for frag in [
        "const uint end = 48u * (g + 1u);",
        "const uint last = (end - 1u) >> 5u;",
        "const uint prev = (last == 0u) ? 47u : (last - 1u);",
        "const uint third = (prev == 0u) ? 47u : (prev - 1u);",
        "const uint a = words[last], b = words[prev], c = words[third];",
        "const uint s = ((g & 1u) ^ 1u) << 4u;",
        "const uint lo = (s != 0u) ? ((a >> 16u) | (b << 16u)) : a;",
        "const uint hi = (s != 0u) ? ((b >> 16u) | (c << 16u)) : b;",
    ] {
        assert!(f.contains(frag), "{frag}");
    }
    assert!(
        !f.contains("if (") && !f.contains("if("),
        "reader must be branch-free"
    );
    // Wave 6E-2: the K6 tile decodes through `stq_w6e_tile<96>` (window checked in `tests_wave6e.rs`).
    let k6 = body(&src, "static inline void stq_w6e_tile(");
    assert!(k6.contains("stq_lane_read_k6_bl(words, g)") && !k6.contains("stq_lane_read<"));
}

fn env(kv: &[(&str, &str)]) -> HashMap<String, String> {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn open(kv: &[(&str, &str)], latched: Option<bool>) -> Result<Wave6aCfg, String> {
    let m = env(kv);
    open_cfg_w6(
        |k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent),
        2048,
        8192,
        8192,
        latched,
    )
    .map(|(_, w6, _)| w6)
}

const K6: (&str, &str) = (ENV_W6D_K6_SMAT, "1");
const MOE: [(&str, &str); 3] = [
    (ENV_W6D_MOE_SMAT, "1"),
    (ENV_W6_PF_MOE2048, "1"),
    (ENV_MOE_HALF, "1"),
];

#[test]
fn wave6d_env_strict_parsing() {
    let p = |v: Option<&str>| {
        let m = env(&v.map(|v| vec![(ENV_W6D_K6_SMAT, v)]).unwrap_or_default());
        Wave6dCfg::from_var_lookup(|k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent))
    };
    assert_eq!(p(None).unwrap(), WAVE6D_OFF);
    assert_eq!(p(Some("")).unwrap(), WAVE6D_OFF);
    assert_eq!(p(Some("0")).unwrap(), WAVE6D_OFF);
    assert!(p(Some("1")).unwrap().k6_smat);
    for bad in [" 1", "1 ", " 0", "0 ", "true", "01", "2", "on", "\t1"] {
        assert!(p(Some(bad)).is_err(), "{bad:?} must be rejected (no trim)");
        assert!(open(&[(ENV_W6D_K6_SMAT, bad)], None).is_err());
        assert!(open(&[(ENV_W6D_MOE_SMAT, bad)], None).is_err());
    }
    let nu = Wave6dCfg::from_var_lookup(|k| {
        if k == ENV_W6D_MOE_SMAT {
            Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "1",
            )))
        } else {
            Err(std::env::VarError::NotPresent)
        }
    });
    assert!(nu.unwrap_err().contains("UTF-8"));
    // Both default OFF and ride inside `Wave6aCfg`; the diagnostic load is OFF.
    assert_eq!(WAVE6A_OFF.w6d, WAVE6D_OFF);
    assert_eq!(DIAG_WAVES.1.w6d, WAVE6D_OFF);
    assert!(!WAVE6A_OFF.any());
    let w6 = open(&[K6], None).unwrap();
    assert!(w6.w6d.k6_smat && !w6.w6d.moe_smat && w6.any() && !w6.pf_moe2048);
    let w6 = open(&MOE, None).unwrap();
    assert!(w6.w6d.moe_smat && w6.pf_moe2048);
}

#[test]
fn wave6d_exclusion_and_dependency_rules_fail_open_with_config() {
    for kv in [
        vec![K6, (ENV_UNPACK_K6, "1")],
        vec![K6, (ENV_UNPACK_K6, "1"), (ENV_W6_DENSE_SMEM, "1")],
    ] {
        let e = open(&kv, None).unwrap_err();
        assert!(
            e.contains(ENV_W6D_K6_SMAT) && e.contains(ENV_UNPACK_K6),
            "{e}"
        );
    }
    // `DENSE_SMEM=1` alone already needs `UNPACK_K6=1`; with K6_SMAT the conflict is still an `Err`.
    assert!(open(&[K6, (ENV_W6_DENSE_SMEM, "1")], None).is_err());
    for kv in [
        vec![(ENV_W6D_MOE_SMAT, "1")],
        vec![(ENV_W6D_MOE_SMAT, "1"), (ENV_MOE_HALF, "1")],
    ] {
        let e = open(&kv, None).unwrap_err();
        assert!(
            e.contains(ENV_W6D_MOE_SMAT) && e.contains(ENV_W6_PF_MOE2048),
            "{e}"
        );
    }
    assert!(
        open(&[MOE[0], MOE[1]], None).is_err(),
        "PF_MOE2048 needs MOE_HALF"
    );
    assert!(open(&[K6, MOE[0], MOE[1], MOE[2]], None).is_ok());
    // Batched prefill prerequisites (env half): Q38_FUSE=0, Q38_PREFILL_PF=0 (env or latched).
    let e = open(&[K6, (ENV_FUSE, "0")], None).unwrap_err();
    assert!(
        e.contains(ENV_W6D_K6_SMAT) && e.contains("Q38_FUSE=0"),
        "{e}"
    );
    let e = open(&[K6, (ENV_PREFILL_PF, "0")], None).unwrap_err();
    assert!(
        e.contains(ENV_W6D_K6_SMAT) && e.contains("Q38_PREFILL_PF=0"),
        "{e}"
    );
    let e = open(&[K6], Some(false)).unwrap_err();
    assert!(e.contains(ENV_W6D_K6_SMAT) && e.contains("latched"), "{e}");
    assert!(open(&[K6], Some(true)).is_ok());
    let e = open(&[MOE[0], MOE[1], MOE[2], (ENV_PREFILL_PF, "0")], None).unwrap_err();
    assert!(e.contains(ENV_PREFILL_PF), "{e}");
    // Loaded-model half (`spec_exec::w6_batch_gate`): any unmet prerequisite is `Err` naming the Wave 6D flag.
    let k6 = open(&[K6], None).unwrap();
    let e = w6_require_batch(&k6, 2048, Some("a layer without STQ prefill")).unwrap_err();
    assert!(
        e.contains(ENV_W6D_K6_SMAT) && e.contains("token by token"),
        "{e}"
    );
    assert!(w6_require_batch(&k6, 2048, None).is_ok());
    assert!(w6_require_batch(&WAVE6A_OFF, 2048, Some("x")).is_ok());
    // Non-STQ checkpoint: `Config` from store metadata before any load.
    let m = env(&[K6]);
    let get = |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent);
    let e = w6_preflight_stq(get, false).unwrap_err();
    assert!(
        e.contains(".trellis") && e.contains("WAVE6_{K6,MOE}_SMAT"),
        "{e}"
    );
    assert!(w6_preflight_stq(get, true).is_ok());
    let m = env(&[(ENV_W6D_MOE_SMAT, "1")]);
    assert!(w6_preflight_stq(
        |k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent),
        false
    )
    .is_err());
}

#[test]
fn wave6d_preflight_runs_before_lock_and_reap() {
    let pre = |kv: &[(&str, &str)], latched| {
        let m = env(kv);
        w6d_preflight(
            |k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent),
            2048,
            latched,
        )
    };
    assert!(pre(&[], None).is_ok());
    // Wave 6D unset: Wave 6A values are left to the locked `open_cfg_w6` (unchanged Wave 6A error timing).
    assert!(pre(&[(ENV_W6_PF_MOE2048, " 1")], None).is_ok());
    assert!(pre(&[(ENV_W6D_K6_SMAT, " 1")], None).is_err());
    assert!(pre(&[K6, (ENV_UNPACK_K6, "1")], None).is_err());
    assert!(pre(&[(ENV_W6D_MOE_SMAT, "1")], None).is_err());
    assert!(pre(&[K6, (ENV_FUSE, "0")], None).is_err());
    assert!(pre(&[K6], Some(false)).unwrap_err().contains("latched"));
    assert!(pre(&[K6], None).is_ok() && pre(&MOE, None).is_ok());
    let step = include_str!("../../backend/step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (w6d, reap, lock) = (
        lb.find("crate::stq_kern::wave6d_cfg::w6d_preflight_metal(spec.prefill_m)?;")
            .unwrap(),
        lb.find("reap_quarantined_devices();").unwrap(),
        lb.find("load_model_under_lock(").unwrap(),
    );
    assert!(w6d < reap && reap < lock);
    let cfg = include_str!("wave6d_cfg.rs");
    assert!(cfg.contains("crate::prefill::prefill_pf_latched()"));
}

#[test]
fn wave6d_cfg_reaches_scr_and_dispatch_without_env_reread() {
    let scr = include_str!("../eng/scratch.rs");
    assert!(scr.contains("w6d: W6dScr::new(dev, &w6cfg.w6d),"));
    let w2 = include_str!("../wave2.rs");
    assert!(w2.contains("w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg::from_var_lookup(&get)?,"));
    assert!(w2.contains("self.w6d.validate(w2, self)"));
    assert!(w2.contains("w6.w6d.validate_pf(pf_on, latched.is_some())?;"));
    for src in [
        include_str!("../eng/enc_wave6d.rs"),
        include_str!("../eng/enc_wave6a.rs"),
        include_str!("../eng/enc_ops.rs"),
        include_str!("../eng/scratch.rs"),
    ] {
        assert!(!src.contains("Wave6dCfg::from_"), "late Wave 6D env reread");
    }
    assert!(!include_str!("../eng/enc_wave6d.rs").contains("std::env"));
    // K6: the SMAT route is taken inside the M2 `*_pf` branch before the unpack-once / mma_pf routes.
    let ops = include_str!("../eng/enc_ops.rs");
    let (pf, smat, route) = (
        ops.find("if self.use_pf(mt) {").unwrap(),
        ops.find("if s.w6d.k6_smat {").unwrap(),
        ops.find("crate::wave2::k6_pf_route(").unwrap(),
    );
    assert!(pf < smat && smat < route);
    assert!(ops.contains("return self.w6d_k6_smat(s, a, m, x, xs, y, ys, mt);"));
    // MoE: kernel names come from `W6dScr`; `*_w6d` pipelines resolve through `W6dScr::pipe` (panics if missing).
    let w6a = include_str!("../eng/enc_wave6a.rs");
    assert!(w6a.contains("let (egu_mma, edn_mma) = s.w6d.moe_mma_names();"));
    assert!(w6a.contains("super::enc_wave6d::w6_moe_pipe(s, name)"));
    assert!(!w6a.contains("\"k_stq_egu_mma_h_m32_w6\""));
    let w6d = include_str!("../eng/enc_wave6d.rs");
    assert!(w6d.contains("panic!(\"Wave 6D pipeline {name} not compiled for this session\")"));
    assert!(w6d.contains("let (ntg, gy) = w6d_k6_grid(m.n, mt);"));
    assert!(w6d.contains("MTLSize::new(ntg as u64, gy as u64, 1),"));
    assert!(w6d.contains("MTLSize::new(W6D_K6_THREADS, 1, 1),"));
    assert!(w6d.contains("let need = w6d_threads(n);"));
    assert_eq!((W6D_K6_THREADS, W6D_MOE_THREADS), (256, 256));
}

const W6D_SECTION: &str = "// ---- ADR-0003 Wave 6D";

#[test]
fn wave6d_library_structure_tg_memory_and_zero_barrier_k_loops() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let src = wave6d_smat_library_src(&cfg);
        let base = stq_msl_for(&cfg);
        assert!(
            src.starts_with(&base),
            "wave6d_smat.metal = stq.metal prefix + Wave 6D"
        );
        let w6d = &src[src.find(W6D_SECTION).unwrap()..];
        for k in WAVE6D_KERNELS {
            assert_eq!(src.matches(&format!("kernel void {k}(")).count(), 1, "{k}");
            assert!(!base.contains(k) && !wave6a_library_src(&cfg).contains(k));
            let kb = body(w6d, &format!("kernel void {k}("));
            let expect_sm = if k == "k_stq_k6_smat_w6d" {
                "threadgroup float sm[8 * 128];"
            } else {
                "alignas(16) threadgroup float sm[16 * 128];"
            };
            assert_eq!(kb.matches(expect_sm).count(), 1, "{k}");
            assert_eq!(kb.matches("threadgroup ").count(), 1, "{k}");
            assert!(!kb.contains("threadgroup_barrier"), "{k}: barrier");
        }
        assert!(W6D_TG_BYTES == 4096 && W6D_MOE_TG_BYTES == 8192 && W6D_TG_BYTES * 4 == 16384);
        assert_eq!(w6d.matches("threadgroup float sm[").count(), 3);
        assert!(!w6d.contains("simdgroup_load"));
        // Zero-barrier L1 K loops (dense K6 + MoE small-M) and TGSM K loop (MoE MB_R >= 4).
        let loops: Vec<&str> = w6d
            .match_indices("for (uint tk = 0u;")
            .filter(|&(i, _)| !w6d[i..].lines().next().unwrap().contains("tk += 2u"))
            .map(|(i, _)| &w6d[i..i + w6d[i..].find("} // end K loop").unwrap()])
            .collect();
        assert_eq!(loops.len(), 2, "dense + MoE L1 K loops");
        assert!(w6d.contains("stq_w6d_moe_tgsm_kloop") && w6d.contains("XSTR = 40u;"));
        let step = body(w6d, "static inline void stq_w6d_mma_step(");
        let frags = body(w6d, "static inline void stq_w6d_a_frags(");
        for l in loops.iter().chain([&step, &frags]) {
            assert!(
                !l.contains("threadgroup")
                    && !l.contains("barrier")
                    && !l.contains("simdgroup_load")
            );
        }
        for l in loops.iter().chain([&step]) {
            assert!(!l.contains("if ("), "branch in K loop: {l}");
        }
        // SMAT_RUN(1..8) by `(rows - 1) >> 3`; 2 x MB_R accumulators (<= 32 FP32 regs/lane).
        assert_eq!(w6d.matches("stq_w6d_k6_run<").count(), 8);
        assert_eq!(w6d.matches("stq_w6d_moe_run<N, OT, K, ").count(), 8);
        assert!(w6d.contains("simdgroup_matrix<float, 8, 8> acc[2][MB_R];"));
        assert!(!w6d.contains("acc[4][MB_R]") && !w6d.contains("acc[16]"));
        assert!(step.contains("simdgroup_matrix<half, 8, 8> b0, b1;"));
        assert!(!w6d.contains("b[2][MB_R]") && !w6d.contains("b[8]"));
        // Rates 48 / 56 / 64 / 80 / 96 use `stq_w6e_tile<N>`; K6 and MoE both decode 1 tile per SG (8 SGs = 256 thr).
        assert!(frags.contains("if (N == 48u || N == 56u || N == 64u || N == 80u || N == 96u) {"));
        assert!(frags.contains("stq_w6e_tile<N>("));
        assert!(w6d.contains("stq_w6d_a_frags<96u, 1u>(wp, g, a);"));
        assert!(w6d.contains("stq_w6d_a_frags<N, 1u>(wp, g, a);"));
        // The MoE tile header is the Wave 6A one renamed; W6D uses MTILE = 64 (= STQ_W6_MTILE_MAX).
        let w6a = wave6a_library_src(&cfg);
        let hdr = |s: &str, f: &str| body(s, &format!("static inline uint {f}(")).to_string();
        assert_eq!(
            hdr(&w6a, "stq_w6_tile_cnt")
                .replace("stq_w6_tile_cnt", "stq_w6d_tile_cnt")
                .replace("STQ_W6_", "STQ_W6D_"),
            hdr(&src, "stq_w6d_tile_cnt")
        );
        for c in ["MAX_SLOTS", "MAX_TILES"] {
            let v = |s: &str, p: &str| {
                let l = &s[s
                    .find(&format!("constant constexpr uint {p}{c} = "))
                    .unwrap()..];
                l[..l.find(';').unwrap()]
                    .split(" = ")
                    .nth(1)
                    .unwrap()
                    .to_string()
            };
            assert_eq!(v(&src, "STQ_W6D_"), v(&w6a, "STQ_W6_"), "{c}");
        }
        assert!(src.contains("STQ_W6D_MTILE = 64u;") && w6a.contains("STQ_W6_MTILE_MAX = 64u;"));
    }
    for rows in 1..=64 {
        assert_eq!(w6d_mb_r(rows), rows.div_ceil(8));
    }
}

/// FNV-1a 64 of a generated library (baseline identity pin).
fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn wave6d_leaves_baseline_and_wave6a_msl_unchanged() {
    // Pinned at `main = de04f28` (generators untouched by Wave 6D).
    let pins = [
        (
            "stq 35b",
            fnv(&stq_msl_for(&ModelCfg::qwen4_35b())),
            PIN_STQ_35B,
        ),
        (
            "stq 125b",
            fnv(&stq_msl_for(&ModelCfg::qwen38_125b())),
            PIN_STQ_125B,
        ),
        (
            "wave6a 35b",
            fnv(&wave6a_library_src(&ModelCfg::qwen4_35b())),
            PIN_W6A_35B,
        ),
        (
            "wave6a 125b",
            fnv(&wave6a_library_src(&ModelCfg::qwen38_125b())),
            PIN_W6A_125B,
        ),
    ];
    let bad: Vec<String> = pins
        .iter()
        .filter(|p| p.1 != p.2)
        .map(|(what, got, _)| format!("{what}={got:#018x}"))
        .collect();
    assert!(bad.is_empty(), "baseline MSL changed: {bad:?}");
    assert!(!kernel_names().iter().any(|n| n.contains("w6d")));
    assert!(!WAVE6A_KERNELS.iter().any(|n| n.contains("w6d")));
    let audit = include_str!("../../backend/audit.rs");
    assert!(
        audit.contains("\"wave6d_smat.metal\",")
            && audit.contains("wave6d_smat_library_src(&mcfg)")
    );
}

const PIN_STQ_35B: u64 = 0x88a6_e54c_ec33_7e4a;
const PIN_STQ_125B: u64 = 0x0e09_210e_2b69_69db;
// Wave 6K-1: re-pinned for k_moe_write_w6 (vectorized combine, original scalar sgw*x) + act_pre_dn + rtr_h16 + sact.
const PIN_W6A_35B: u64 = 0xc3bb_316a_5bee_1745;
const PIN_W6A_125B: u64 = 0xddf1_a025_f500_95e3;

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
fn wave6d_library_compiles_offline_with_zero_warnings() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6d_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, cfg) in [
        ("wave6d_35b.metal", ModelCfg::qwen4_35b()),
        ("wave6d_125b.metal", ModelCfg::qwen38_125b()),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, wave6d_smat_library_src(&cfg)).unwrap();
        match offline_compile(&path) {
            None => eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}"),
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name}: {stderr}"),
        }
    }
}

// ---- Astra R1 fixes (B1, M1-M4) ----

fn lk(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let m = env(kv);
    move |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent)
}

fn open_model(kv: &[(&str, &str)], base_m: usize, cfg: &ModelCfg) -> Result<Wave6aCfg, String> {
    crate::wave2::open_cfg_w6_model_at(lk(kv), base_m, 8192, 8192, cfg, None).map(|(_, w6, _)| w6)
}

#[test]
fn wave6d_r1_stq_xp_covers_shared_down_input() {
    // B1 repro: `sh_inter > mix_out_max()` used to overrun `stq_xp` (sized `rows x mix_out_max`) on the shared down.
    let mut cfg = ModelCfg::qwen4_35b();
    cfg.sh_inter = cfg.mix_out_max() + 128;
    assert_eq!(cfg.stq_dense_k_max(), cfg.sh_inter);
    let (d, sh, mt) = (cfg.d, cfg.sh_inter, 2048);
    let rows = crate::wave2::stq_xp_rows(mt, false);
    let (pd, off) = (cfg.pd_slots() * d, cfg.topk * d);
    let down = |len: u64| w6d_k6_abi((sh, d, mt), (sh, false), (pd, off), len);
    let old = (rows * cfg.mix_out_max() * 2) as u64;
    assert!(down(old).unwrap_err().contains("stq_xp capacity"));
    assert!(down((2 * mt * sh - 1) as u64).is_err());
    let abi = down(stq_xp_bytes(&cfg, rows) as u64).unwrap();
    let u = |v: usize| v as u32;
    assert_eq!(abi.pre, [u(sh), u(mt), u(sh), 0]);
    assert_eq!(abi.dims, [u(sh / 16), u(d / 16), u(mt), u(pd)]);
    assert_eq!(abi.opts, [u(off), 1, 0, 0]);
    // Every dense projection fits the allocation; the scratch estimate uses the same width.
    for (what, k, n, xs, ys, yo) in w6d_dense_projs_u128(&cfg).unwrap().0 {
        let len = stq_xp_bytes(&cfg, rows) as u64;
        assert!(
            w6d_k6_abi(
                (k as usize, n as usize, mt),
                (xs as usize, false),
                (ys as usize, yo as usize),
                len
            )
            .is_ok(),
            "{what}"
        );
    }
    let scr = include_str!("../eng/scratch.rs");
    assert!(scr.contains("zbuf(dev, crate::stq_kern::wave6d_cfg::stq_xp_bytes(cfg, rows))"));
    let w2 = include_str!("../wave2.rs");
    assert!(w2.contains("stq_xp_rows(mm as usize, w2.unpack_k6) * cfg.stq_dense_k_max() * 2"));
    // The dispatch checks capacity + ABI before both kernels; no `as u32` remains on the host side.
    let enc = include_str!("../eng/enc_wave6d.rs");
    let (chk, pre) = (
        enc.find("crate::stq_kern::wave6d_cfg::w6d_k6_abi(")
            .unwrap(),
        enc.find("self.b(\"k_stq_h128_pre_pf\")").unwrap(),
    );
    assert!(chk < pre && enc.contains("s.stq_xp.length(),"));
    assert!(!enc.contains("as u32"));
}

#[test]
fn wave6d_r1_k6_bounds_reject_32bit_index_wraps_at_open() {
    let k6 = [K6];
    // M1 repro (a): K = 2^22, M = 1025 -> `m0 * K` / `t * K` wrap (1024 * 2^22 == 2^32 already wraps).
    let mut c = ModelCfg::qwen4_35b();
    c.d = 1 << 22;
    assert!(w6d_k6_bounds(&c, 1023).is_ok());
    for m in [1024, 1025] {
        let e = w6d_k6_bounds(&c, m).unwrap_err();
        assert!(e.contains(ENV_W6D_K6_SMAT) && e.contains("M * K"), "{e}");
    }
    let e = open_model(&k6, 1025, &c).unwrap_err();
    assert!(e.contains("M * K") && e.contains("1025"), "{e}");
    assert!(open_model(&k6, 1023, &c).is_ok());
    assert!(
        open_model(&[], 1025, &c).is_ok(),
        "K6_SMAT=0: bounds not applied"
    );
    // M1 repro (b): OT = 89_478_488 -> `row_stride_w = OT * 48` wraps (indexer N = OT * 16).
    let mut c = ModelCfg::qwen4_35b();
    let ixd = |c: &mut ModelCfg, ot: usize| (c.idx_hd, c.idx_kvh, c.idx_nh) = (16, 1, ot - 1);
    ixd(&mut c, 89_478_488);
    assert_eq!(c.idx_qk_out() / 16, 89_478_488);
    let e = open_model(&k6, 2048, &c).unwrap_err();
    assert!(e.contains("indexer OT * 48"), "{e}");
    ixd(&mut c, 89_478_485); // largest OT with OT * 48 <= u32::MAX
    assert!(w6d_k6_bounds(&c, 2048).is_ok());
    ixd(&mut c, 89_478_486);
    assert!(w6d_k6_bounds(&c, 2048).unwrap_err().contains("OT * 48"));
    // Host ABI: no silent `as u32` truncation of any scalar.
    let big = u32::MAX as usize + 1;
    for (args, what) in [
        (((128, 128, 7), (128, false), (big, 0)), "y_stride"),
        (((128, 128, 7), (128, false), (128, big)), "y_col_off"),
        (((1 << 22, 128, 1025), (1 << 22, false), (128, 0)), "M * K"),
        (((128, 128, 7), (big, false), (128, 0)), "M * x_stride"),
    ] {
        let e = w6d_k6_abi(args.0, args.1, args.2, u64::MAX).unwrap_err();
        assert!(e.contains(what), "{what}: {e}");
    }
    // MSL: 64-bit x_prep base and weight row stride.
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    assert!(src.contains("const device uint* wp, ulong row_stride_w, const device half* xr,"));
    assert!(src.contains("const ulong row_stride_w = ulong(OT) * 48ul;"));
    assert!(!src.contains("x_prep + m0 * K"));
}

#[test]
fn wave6d_r1_k6_smat_bounds_q38_bmax_without_pf_moe2048() {
    // M2 repro: `K6_SMAT=1, PF_MOE2048=0, Q38_BMAX=u64::MAX` skipped every bound (only Wave 6A checked `mscr()`).
    let cfg = ModelCfg::qwen4_35b();
    let max = u64::MAX.to_string();
    let kv = [K6, (crate::wave2::ENV_BMAX, max.as_str())];
    let e = open_model(&kv, 2048, &cfg).unwrap_err();
    assert!(
        e.contains(ENV_W6D_K6_SMAT) && e.contains("ABI scalar M"),
        "{e}"
    );
    assert!(matches!(
        Err::<(), _>(e).map_err(erallm_runtime::RuntimeError::Config),
        Err(erallm_runtime::RuntimeError::Config(_))
    ));
    assert!(open_model(&[K6, (crate::wave2::ENV_BMAX, "4096")], 2048, &cfg).is_ok());
    assert!(open_model(&[K6], 2048, &cfg).is_ok());
    // m_cap = `w6_moe_alloc_rows(alloc_m, mscr)`: the same rows `Scr` sizes `stq_xp` / `h` / `proj` with.
    let w = include_str!("wave6d_cfg.rs");
    assert!(w.contains("w6d_k6_bounds(cfg, crate::wave2::w6_moe_alloc_rows(alloc_m, bmax))"));
    let w2 = include_str!("../wave2.rs");
    assert!(
        w2.contains("crate::stq_kern::wave6d_cfg::w6d_open_bounds(cfg, &w2, &w6, chunk_m, bmax)?;")
    );
}

#[test]
fn wave6d_r1_smat_needs_prefill_chunk_rows_ge_7() {
    // M3 repro: chunk 2..6 without tail merge never reaches `use_pf` (`M > 6`): SMAT would be silently inert.
    let cfg = ModelCfg::qwen4_35b();
    let tail = (crate::wave2::ENV_TAIL_MERGE_MAX, "1");
    for base in [&[K6][..], &MOE[..]] {
        for chunk in [2, 6] {
            let e = open_model(base, chunk, &cfg).unwrap_err();
            assert!(
                e.contains("chunk rows >= 7") && e.contains("silently"),
                "{e}"
            );
            assert!(w6d_preflight(lk(base), chunk, None).is_err());
        }
        assert!(
            open_model(&[base, &[tail]].concat(), 6, &cfg).is_ok(),
            "alloc_m = 7"
        );
        assert!(open_model(base, 7, &cfg).is_ok());
        assert!(w6d_preflight(lk(base), 7, None).is_ok());
    }
    assert!(
        open_model(&[], 2, &cfg).is_ok(),
        "Wave 6D off: small chunks unchanged"
    );
    assert_eq!(W6D_MIN_ROWS, 7);
    let sp = include_str!("../eng/sync_prof.rs");
    assert!(sp.contains("in_prefill && pf_env_on && logical_mt > 6"));
}

#[test]
fn wave6d_r1_one_env_read_per_open_no_toctou() {
    use std::cell::{Cell, RefCell};
    let cfg = ModelCfg::qwen4_35b();
    for (first, later) in [("0", "1"), ("1", "0")] {
        let reads = RefCell::new(HashMap::<String, usize>::new());
        let k6 = Cell::new(first);
        let get = |k: &str| {
            *reads.borrow_mut().entry(k.to_string()).or_default() += 1;
            match k {
                ENV_W6D_K6_SMAT => Ok(k6.get().to_string()),
                _ => Err(std::env::VarError::NotPresent),
            }
        };
        let w6d = w6d_preflight(&get, 2048, None).unwrap();
        assert_eq!(w6d.k6_smat, first == "1");
        k6.set(later); // the env flips after the preflight
                       // Non-STQ check and the locked open both see the preflight value, never the flipped env.
        let stq = w6_preflight_stq(pin_w6d(w6d, &get), false);
        assert_eq!(stq.is_err(), first == "1", "{stq:?}");
        let pinned = pin_w6d(w6d, &get);
        let w6 = crate::wave2::open_cfg_w6_model_at(pinned, 2048, 8192, 8192, &cfg, None).unwrap();
        assert_eq!(w6.1.w6d, w6d);
        let r = reads.borrow();
        assert_eq!((r[ENV_W6D_K6_SMAT], r[ENV_W6D_MOE_SMAT]), (1, 1));
    }
    // Wiring: one preflight before reap / lock; the STQ check and the locked open take the pinned value.
    let step = include_str!("../../backend/step_support.rs");
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (pre, reap, stq, lock) = (
        lb.find("let w6d = crate::stq_kern::wave6d_cfg::w6d_preflight_metal(spec.prefill_m)?;")
            .unwrap(),
        lb.find("reap_quarantined_devices();").unwrap(),
        lb.find("super::spec_exec::w6_preflight_store(&store, w6d, w6b.hc_pf)?;")
            .unwrap(),
        lb.find("load_model_under_lock(").unwrap(),
    );
    assert!(pre < reap && reap < stq && stq < lock);
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()..];
    let call = &lu[lu.find("crate::wave2::open_cfg_w6_model(").unwrap()..];
    let call = &call[..call.find(".map_err(RuntimeError::Config)?;").unwrap()];
    assert!(
        call.contains("crate::stq_kern::wave6d_cfg::pinned_env(w6d),")
            && !call.contains("std::env")
    );
    assert!(!step.contains("WAVE6_K6_SMAT") && !step.contains("ENV_W6D_"));
    let ex = include_str!("../../backend/spec_exec.rs");
    let ps = &ex[ex.find("pub(crate) fn w6_preflight_store(").unwrap()..];
    let ps = &ps[..ps.find("\n}\n").unwrap()];
    assert!(ps.contains("pinned_env(w6d)") && !ps.contains("std::env"));
    let w = include_str!("wave6d_cfg.rs");
    let pf = &w[w.find("pub fn w6d_preflight(").unwrap()..];
    let pf = &pf[..pf.find("\n}\n").unwrap()];
    assert_eq!(pf.matches("Wave6dCfg::from_var_lookup(").count(), 1);
    assert!(pf.contains("pin_w6d(w6d, get)"));
}

#[test]
fn wave6d_r2_u128_proj_dims_bmax_propagation_and_reachable_chunk() {
    // R2-M1: gdn_kh * gdn_kd = 2^64 overflows/wraps usize; pure checked u128 rejects with Config.
    let mut c = ModelCfg::qwen4_35b();
    (c.gdn_kh, c.gdn_kd) = (16, 1usize << 60);
    assert!(open_model(&[K6], 2048, &c).unwrap_err().contains("GDN qkv"));
    (c.gdn_kh, c.gdn_kd) = (usize::MAX, usize::MAX);
    assert!(open_model(&[K6], 2048, &c).unwrap_err().contains("u128"));
    let mut c2 = ModelCfg::qwen4_35b();
    (c2.qsa_qh, c2.qsa_hd) = (16, 1usize << 60);
    assert!(open_model(&[K6], 2048, &c2).is_err());

    // R2-M2 / R3-M2: validated Q38_BMAX rides in bmax_raw and is RAII-pinned before load.
    let cfg = ModelCfg::qwen4_35b();
    let w6 = open_model(&[K6, (crate::wave2::ENV_BMAX, "32")], 2048, &cfg).unwrap();
    assert_eq!((w6.bmax_raw, w6.bmax_rows()), (Some(32), Some(32)));
    assert_eq!(crate::eng::scr_bmax_rows(&w6, || panic!("no mscr")), 32);
    let slot = crate::eng::BmaxSlot::new();
    {
        let _p = crate::eng::BmaxPinGuard::pin_in(&slot, w6.bmax_raw);
        assert_eq!(crate::eng::bmax_with(slot.get(), || panic!("no env")), 32);
    }
    assert_eq!(slot.get(), None);
    crate::eng::BmaxPinGuard::pin_in(&slot, Some(32)).disarm();
    assert_eq!((slot.get(), slot.replace(None)), (Some(32), Some(32)));
    let w6d = open_model(&[K6], 2048, &cfg).unwrap();
    assert_eq!((w6d.bmax_raw, w6d.bmax_rows()), (Some(0), Some(6)));
    assert_eq!(open_model(&[], 2048, &cfg).unwrap().bmax_raw, None);
    let scr = include_str!("../eng/scratch.rs");
    let bw = &scr[scr.find("pub fn with_wave2_w6(").unwrap()..];
    let bw = &bw[..bw.find("\n    }\n").unwrap()];
    assert!(bw.contains("scr_bmax_rows(&w6cfg, mscr)") && !bw.contains("mscr()"));
    let step = include_str!("../../backend/step_support.rs");
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()..];
    let p = |s: &str| lu.find(s).unwrap();
    assert!(p("BmaxPinGuard::pin(w6.bmax_raw)") < p("load_model_with_lm_argmax("));
    assert!(p("locked.acquire_device_lease();") < p("bmax_pin.disarm();"));
    assert!(step.contains("crate::eng::set_bmax_override(None);"));

    // R2-M3: plan_chunks_tail merges only tail < chunk_m; (2,5) reaches at most 3 (< 7).
    let cases = [
        (2, "5", false),
        (3, "4", false),
        (4, "2", false),
        (4, "3", true),
        (6, "1", true),
        (7, "0", true),
    ];
    for (chunk, tail, ok) in cases {
        let tm: usize = tail.parse().unwrap();
        let cap = crate::wave2::alloc_rows(chunk, tm);
        let max_real = (1..=32)
            .flat_map(|p| crate::wave2::plan_chunks_tail(0, p, chunk, tm, cap))
            .map(|(_, mc)| mc)
            .max()
            .unwrap();
        assert_eq!(w6d_max_chunk_rows(chunk, tm, cap), max_real);
        for base in [&[K6][..], &MOE[..]] {
            let kv = [base, &[(crate::wave2::ENV_TAIL_MERGE_MAX, tail)]].concat();
            assert_eq!(open_model(&kv, chunk, &cfg).is_ok(), ok, "({chunk},{tail})");
            assert_eq!(w6d_preflight(lk(&kv), chunk, None).is_ok(), ok);
        }
    }
}
