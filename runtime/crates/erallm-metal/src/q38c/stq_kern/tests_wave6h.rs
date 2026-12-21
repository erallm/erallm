//! 0-GPU unit tests for ADR-0003 Metal Wave 6H (`ERALLM_METAL_WAVE6_DECODE=1`):
//! strict env parsing, conflict checks, shape/scratch gates, exhaustive `stq_w6e_tile<N>`
//! (including `N=32`) vs `stq_lane_read<N>` equivalence, and MSL/wiring invariants.
use super::wave6h_cfg::{
    kernel_specs, library, ple_kv_bounds, preflight, resolve_bind_outcome, resolve_recipe_b,
    resolve_store_gate, validate_shape, validate_shape_cfg, Wave6hCfg, ENV_W6H_DECODE,
    ENV_W6H_DECODE_MMA, WAVE6H_AUTO, WAVE6H_OFF,
};
use crate::backend::spec_runtime::Tri;
use crate::model_cfg::ModelCfg;
use crate::stq_kern::STQ_RATES;
use std::collections::HashMap;
use std::env::VarError;

fn map_get(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, VarError> {
    let m: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    move |k: &str| m.get(k).cloned().ok_or(VarError::NotPresent)
}

fn stq_lane_sh(n: u32, j: u32) -> u32 {
    (n >> 1) - (((j + 1) * n) >> 4)
}

fn stq_funnel32(late: u32, early: u32, s: u32) -> u32 {
    if s == 0 {
        late
    } else {
        (late >> s) | (early << (32 - s))
    }
}

fn stq_w6e_funnel(late: u32, early: u32, s: u32) -> u32 {
    (late >> s) | ((early << 1) << (31 - s))
}

fn ref_lane_read(n: u32, words: &[u32], g: u32) -> (u32, u32) {
    let w = n >> 1;
    let sh0 = stq_lane_sh(n, 0);
    if n == 64 {
        (words[g as usize], words[((g + 31) & 31) as usize])
    } else if n == 96 {
        let end = 48 * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { 47 } else { last - 1 };
        if (g & 1) != 0 {
            (words[last as usize], words[prev as usize])
        } else {
            let third = if prev == 0 { 47 } else { prev - 1 };
            let (a, b, c) = (
                words[last as usize],
                words[prev as usize],
                words[third as usize],
            );
            ((a >> 16) | (b << 16), (b >> 16) | (c << 16))
        }
    } else if sh0 + 16 <= 32 {
        let end = w * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { w - 1 } else { last - 1 };
        let s = 0u32.wrapping_sub(end) & 31;
        (
            stq_funnel32(words[last as usize], words[prev as usize], s),
            0,
        )
    } else {
        let low = w & 0u32.wrapping_sub(w);
        let need_third = (sh0 + 16) > (32 + low.min(32));
        let end = w * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { w - 1 } else { last - 1 };
        let s = 0u32.wrapping_sub(end) & 31;
        let (a, b) = (words[last as usize], words[prev as usize]);
        let w0 = stq_funnel32(a, b, s);
        if need_third {
            let third = if prev == 0 { w - 1 } else { prev - 1 };
            (w0, stq_funnel32(b, words[third as usize], s))
        } else {
            (w0, b >> s)
        }
    }
}

fn ref_word_at(sh: u32, bits: (u32, u32)) -> u32 {
    if sh == 0 {
        bits.0
    } else if sh <= 16 {
        bits.0 >> (sh & 31)
    } else if sh < 32 {
        (bits.0 >> (sh & 31)) | (bits.1 << ((32 - sh) & 31))
    } else {
        bits.1 >> ((sh - 32) & 31)
    }
}

fn w6h_fast_cw8(n: u32, words: &[u32], g: u32) -> [u32; 8] {
    let (x, y) = if n == 32 {
        let last = g >> 1;
        let shift = ((g & 1) ^ 1) << 4;
        (
            stq_w6e_funnel(
                words[last as usize],
                words[((last + 15) & 15) as usize],
                shift,
            ),
            0,
        )
    } else if n == 64 {
        (words[g as usize], words[((g + 31) & 31) as usize])
    } else if n == 96 {
        ref_lane_read(96, words, g)
    } else {
        let w = n >> 1;
        let end = w * (g + 1);
        let last = (end - 1) >> 5;
        let prev = if last == 0 { w - 1 } else { last - 1 };
        let third = if prev == 0 { w - 1 } else { prev - 1 };
        let s = 0u32.wrapping_sub(end) & 31;
        let b = words[prev as usize];
        let x = stq_w6e_funnel(words[last as usize], b, s);
        let y = if n == 48 {
            b >> s
        } else {
            stq_w6e_funnel(b, words[third as usize], s)
        };
        (x, y)
    };
    let hi = (x >> 16) | (y << 16);
    let mut out = [0u32; 8];
    for j in 0..8u32 {
        let sh = stq_lane_sh(n, j);
        let raw = if sh <= 17 {
            x >> (sh & 31)
        } else if sh >= 32 {
            y >> ((sh - 32) & 31)
        } else {
            hi >> ((sh - 16) & 31)
        };
        out[j as usize] = raw & 0x7FFF;
    }
    out
}

#[test]
fn wave6h_preflight_is_strict_raw_and_checks_conflicts() {
    assert_eq!(preflight(map_get(&[])).unwrap(), WAVE6H_AUTO);
    assert_eq!(
        preflight(map_get(&[(ENV_W6H_DECODE, "")])).unwrap(),
        WAVE6H_AUTO
    );
    assert_eq!(
        preflight(map_get(&[(ENV_W6H_DECODE, "0")])).unwrap(),
        WAVE6H_OFF
    );
    assert_eq!(
        preflight(map_get(&[(ENV_W6H_DECODE, "1")])).unwrap().decode,
        Tri::On
    );

    for bad in ["2", "true", " 1", "1 ", "yes"] {
        assert!(
            preflight(map_get(&[(ENV_W6H_DECODE, bad)])).is_err(),
            "must reject {bad:?}"
        );
    }
    let non_utf8 = |k: &str| {
        if k == ENV_W6H_DECODE {
            Err(VarError::NotUnicode("bad".into()))
        } else {
            Err(VarError::NotPresent)
        }
    };
    assert!(preflight(non_utf8).is_err());

    // Under `Tri::Auto`, incompatible legacy overrides demote cleanly to `WAVE6H_OFF`.
    // Under explicit `=1`, they fail closed with `RuntimeError::Config`.
    for (k, v) in [
        ("Q38_FUSE", "0"),
        ("Q38_MEGA", "1"),
        ("Q38_HC2", "0"),
        ("Q38_HC2MMA", "0"),
        ("Q38_HC2MMA", "2"),
        ("Q38_K6_GEMV", "0"),
        ("Q38_K6_SPLITK", "0"),
        ("Q38_EGU_SPLIT", "0"),
    ] {
        assert_eq!(
            preflight(map_get(&[(k, v)])).unwrap(),
            WAVE6H_OFF,
            "Auto must demote on {k}={v}"
        );
        assert_eq!(
            preflight(map_get(&[(ENV_W6H_DECODE, "0"), (k, v)])).unwrap(),
            WAVE6H_OFF
        );
        assert!(
            preflight(map_get(&[(ENV_W6H_DECODE, "1"), (k, v)])).is_err(),
            "must reject {k}={v} when {ENV_W6H_DECODE}=1"
        );
    }
    // `mega_flag` treats any non-"0" value (including `"false"` / `""`) as megakernel on: Auto must demote.
    for mega_on in ["false", ""] {
        assert_eq!(
            preflight(map_get(&[("Q38_MEGA", mega_on)])).unwrap(),
            WAVE6H_OFF
        );
    }
    assert_eq!(
        preflight(map_get(&[("Q38_MEGA", "0")])).unwrap(),
        WAVE6H_AUTO
    );

    // Pure store & Recipe B resolution gates.
    assert_eq!(resolve_store_gate(Tri::Off, false).unwrap(), Tri::Off);
    assert_eq!(resolve_store_gate(Tri::Auto, false).unwrap(), Tri::Off);
    assert_eq!(resolve_store_gate(Tri::Auto, true).unwrap(), Tri::Auto);
    assert_eq!(resolve_store_gate(Tri::On, true).unwrap(), Tri::On);
    assert!(resolve_store_gate(Tri::On, false).is_err());

    assert_eq!(resolve_recipe_b(Tri::Auto, true, false), Tri::Off);
    assert_eq!(resolve_recipe_b(Tri::Auto, false, true), Tri::Off);
    assert_eq!(resolve_recipe_b(Tri::Auto, false, false), Tri::Auto);
    assert_eq!(resolve_recipe_b(Tri::On, true, true), Tri::On);
    assert_eq!(resolve_recipe_b(Tri::Off, false, false), Tri::Off);

    // Pure ModelCfg shape pre-check accepts canonical 35B / 125B and rejects non-conforming geometry.
    assert!(validate_shape_cfg(&ModelCfg::qwen4_35b()).is_ok());
    assert!(validate_shape_cfg(&ModelCfg::qwen38_125b()).is_ok());
    let mut bad_cfg = ModelCfg::qwen4_35b();
    bad_cfg.d = 128;
    assert!(validate_shape_cfg(&bad_cfg).is_err());
}

#[test]
fn wave6h_preflight_is_pure_and_never_leaks_across_opens() {
    use crate::qsa::wave3::{w3_buf_plan, w6h_qsa_split_bytes, W3Buf, WAVE3_OFF};
    let (on, mma) = ((ENV_W6H_DECODE, "1"), (ENV_W6H_DECODE_MMA, "1"));
    let both = Wave6hCfg {
        decode: Tri::On,
        mma: true,
    };
    // Interleaved opens, including failed ones, each see only their own env.
    for _ in 0..2 {
        assert_eq!(preflight(map_get(&[on, mma])).unwrap(), both);
        assert_eq!(preflight(map_get(&[])).unwrap(), WAVE6H_AUTO);
        assert_eq!(
            preflight(map_get(&[(ENV_W6H_DECODE, "0")])).unwrap(),
            WAVE6H_OFF
        );
        assert!(
            preflight(map_get(&[mma])).is_err(),
            "MMA=1 without explicit DECODE=1"
        );
        assert_eq!(preflight(map_get(&[on])).unwrap().mma, false);
        assert!(preflight(map_get(&[on, mma, ("Q38_FUSE", "0")])).is_err());
        assert_eq!(preflight(map_get(&[])).unwrap(), WAVE6H_AUTO);
        assert!(preflight(map_get(&[on, (ENV_W6H_DECODE_MMA, "2")])).is_err());
        assert_eq!(preflight(map_get(&[on, mma])).unwrap(), both);
    }
    // No process-global latch exists anywhere on the open path.
    let srcs = [
        include_str!("wave6h_cfg.rs"),
        include_str!("../eng/enc_qsa_wave3.rs"),
        include_str!("../eng/enc_wave6h.rs"),
        include_str!("../../backend/step_support.rs"),
    ];
    for src in srcs {
        for pat in ["decode_latched", "mma_latched", "static W6H_", "AtomicBool"] {
            assert!(!src.contains(pat), "process-global W6H latch `{pat}`");
        }
    }
    // The Wave 3 QSA W6H plumbing follows the per-open `Wave6hCfg::decode` only.
    let ds = crate::qsa::wave3::Wave3QsaCfg {
        decode_split: true,
        ..WAVE3_OFF
    };
    assert!(ds.with_w6h(true).w6h && !ds.with_w6h(false).w6h && !WAVE3_OFF.with_w6h(true).w6h);
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let (nq, hd) = (cfg.qsa_qh, cfg.qsa_hd);
        let split = |w3| w3_buf_plan(&w3, nq, hd, 512, 6, 64)[0];
        assert_eq!(split(ds), (W3Buf::Split, 4 * 6 * nq * 32 * (hd + 2)));
        assert_eq!(
            split(ds.with_w6h(true)),
            (W3Buf::Split, w6h_qsa_split_bytes(nq, hd, 6))
        );
    }
}

#[test]
fn wave6h_ple_kv_bounds_accept_any_64_aligned_k() {
    let len = |n: usize, k: usize| (n * k + 4 * n * (k / 64)) as u64;
    for (n, k) in [(64usize, 64usize), (1280, 576), (2560, 512), (5120, 1088)] {
        assert_eq!(ple_kv_bounds(n, k, (0, (n * k) as u64), len(n, k)), Ok(()));
        assert!(ple_kv_bounds(n, k, (0, (n * k) as u64), len(n, k) - 1).is_err());
    }
    for (n, k, q, sb) in [
        (0, 64, 0, 0),
        (64, 0, 0, 0),
        (96, 64, 0, 0),
        (64, 96, 0, 0),
        (64, 64, 8, 0),
    ] {
        assert!(
            ple_kv_bounds(n, k, (q, sb), 1 << 30).is_err(),
            "n={n} k={k} q={q}"
        );
    }
    assert!(ple_kv_bounds(64, 64, (0, 2), 1 << 30).is_err());
    assert!(ple_kv_bounds(64, 64, (u64::MAX - 15, 0), u64::MAX).is_err());
}

#[test]
fn wave6h_shape_and_k6p_bounds_accept_35b_and_125b_and_reject_invalid() {
    let k6p_bytes = 256 * 1024 * 4;
    let c35 = ModelCfg::qwen4_35b();
    let c125 = ModelCfg::qwen38_125b();
    assert!(validate_shape(&c35, k6p_bytes).is_ok());
    assert!(validate_shape(&c125, k6p_bytes).is_ok());
    assert!(validate_shape(&c35, 1024).is_err());

    let mut bad_ne = ModelCfg::qwen4_35b();
    bad_ne.ne = 128;
    assert!(validate_shape(&bad_ne, k6p_bytes).is_err());

    let mut bad_d = ModelCfg::qwen4_35b();
    bad_d.d = 128;
    assert!(validate_shape(&bad_d, k6p_bytes).is_err());

    let mut bad_hc = ModelCfg::qwen4_35b();
    bad_hc.hc = 2;
    assert!(validate_shape(&bad_hc, k6p_bytes).is_err());

    let mut bad_sh = ModelCfg::qwen4_35b();
    bad_sh.sh_inter = 1152;
    assert!(validate_shape(&bad_sh, k6p_bytes).is_err());

    // 8-simdgroup parallel top-K supports any 1 <= topk <= 10 on both ne=256 and ne=512.
    let mut cfg_ne512 = ModelCfg::qwen38_125b();
    for tk in [1usize, 4, 7, 8, 10] {
        cfg_ne512.topk = tk;
        assert!(validate_shape(&cfg_ne512, k6p_bytes).is_ok());
    }
    cfg_ne512.topk = 0;
    assert!(validate_shape(&cfg_ne512, k6p_bytes).is_err());
    cfg_ne512.topk = 11;
    assert!(validate_shape(&cfg_ne512, k6p_bytes).is_err());
}

#[test]
fn wave6h_fast_tile_reader_matches_reference_all_rates_incl_n32() {
    let mut words = [0u32; 48];
    let mut st = 0x1234_5678u32;
    for w in &mut words {
        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *w = st;
    }
    for &rate in &STQ_RATES {
        let n = rate as u32;
        let slice = &words[..(rate / 2)];
        for g in 0..32u32 {
            let bits = ref_lane_read(n, slice, g);
            let fast = w6h_fast_cw8(n, slice, g);
            for j in 0..8u32 {
                let want = ref_word_at(stq_lane_sh(n, j), bits) & 0x7FFF;
                assert_eq!(fast[j as usize], want, "mismatch at N={n} lane={g} j={j}");
            }
        }
    }
}

#[test]
fn wave6h_library_emits_all_kernels_and_keeps_hc2_smem_under_16kib() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let src = library(&cfg);
        for (name, _) in kernel_specs() {
            assert!(
                src.contains(&format!("kernel void {name}(")),
                "missing {name} in wave6h_decode.metal for {}",
                cfg.model_type
            );
        }
        assert!(
            !src.contains("STQ_PREFILL_MAX_SLOTS") && !src.contains("STQ_MOE_PREFILL_MAX_TASKS"),
            "decode library must not use prefill slot/task caps"
        );
        assert!(
            src.contains("for (uint k = 0u; k < NG; ++k) z += rz[k];")
                && src.contains("if (win >= STQ_NUM_EXPERTS)"),
            "k_rtr_topk_w6h must preserve baseline z order and NaN-safe in-bounds fallback"
        );
        assert!(
            src.contains("kernel void k_moe_write_w6h(")
                && src.contains("if (t >= w6h_live(cfg.z, cfg.y, ctl) || col0 >= STQ_D) return;")
                && src.contains("if (eid[k] < ne) a += part[k * STQ_D + i] * ew[k];"),
            "k_moe_write_w6h must guard inactive rows via w6h_live and invalid eid >= ne"
        );
        assert!(
            src.contains("kernel void k_hc2_nd_a8_w6h_m1(")
                && !src.contains("kernel void k_hc2_norm_w6h(")
                && src.contains("kernel void k_stq_k6_red_hc_write_w6h(")
                && src.contains("kernel void k_stq_hc_write_w6h(")
                && src.contains("kernel void k_stq_k6_shdn_sk4_w6h_m1(")
                && src.contains("kernel void k_stq_moe_plan_w6h(")
                && src.contains("kernel void k_stq_egu_gu_w6h_rag(")
                && src.contains("kernel void k_stq_edn_rag_w6h_rag(")
                && !src.contains("kernel void k_stq_egu_act_w6h_m1(")
                && !src.contains("kernel void k_stq_k6_shgu_sact_w6h("),
            "wave6j2 fused kernels must be emitted and replaced stages removed"
        );
        // Verify actual per-specialization HC2 & fused shdn TG smem strictly <= 16 KiB at M = 1..6.
        let kernel_body = |name: &str| -> &str {
            let sig = format!("kernel void {name}(");
            let start = src.find(&sig).unwrap_or_else(|| panic!("missing {sig}"));
            let rest = &src[start + sig.len()..];
            let end = rest.find("\nkernel void ").unwrap_or(rest.len());
            &rest[..end]
        };
        for m in 1..=6usize {
            let nd_body = kernel_body(&format!("k_hc2_nd_a8_w6h_m{m}"));
            let mo_body = kernel_body(&format!("k_hc2_mo_a8_w6h_m{m}"));
            assert!(
                nd_body.contains("threadgroup float rms[M][8], ia[M][8];"),
                "ND M={m} missing rms/ia declaration"
            );
            let slice = cfg.d / 4;
            let ng_sl = slice / 64;
            let ng_low = cfg.hc_lr / 64;
            let sep = m * (slice + 128 + ng_sl + 16) * 4;
            let alias = sep > 16 * 1024;
            let nd_expect = if alias {
                "threadgroup float sm[M * SLICE];\n  threadgroup float* xs = sm;\n  threadgroup float* red = sm;"
            } else {
                "threadgroup float xs[M * SLICE];\n  threadgroup float red[M * 128u];"
            };
            assert!(
                nd_body.contains(nd_expect)
                    && nd_body.contains("threadgroup float xg[M * NG_SL];")
                    && nd_body.contains("w6h_hc_dot_mma_nd<"),
                "ND M={m} FP32 MMA8 TGSM layout drifted"
            );
            assert!(
                mo_body.contains(
                    "threadgroup float xs[M * FLOW];\n  threadgroup float xg[M * NG_LOW];\n  threadgroup float red[M * 64u];"
                ) && mo_body.contains("w6h_hc_dot_mma_mo("),
                "MO M={m} FP32 MMA8 TGSM layout drifted"
            );
            let nd_smem = if alias {
                m * (slice + ng_sl + 16) * 4
            } else {
                sep
            };
            let mo_smem = m * (cfg.hc_lr + ng_low + 64) * 4;
            let shdn_smem = (m * cfg.sh_inter / 2) * 4;
            assert!(nd_smem <= 16 * 1024, "ND M={m} smem {nd_smem} > 16 KiB");
            assert!(mo_smem <= 16 * 1024, "MO M={m} smem {mo_smem} > 16 KiB");
            assert!(
                shdn_smem <= 16 * 1024,
                "SHDN M={m} smem {shdn_smem} > 16 KiB"
            );
            if m == 6 {
                let (want_nd, want_mo) = if cfg.d == 2048 {
                    (15_936, 7_776)
                } else {
                    (15_984, 9_336)
                };
                assert_eq!(nd_smem, want_nd);
                assert_eq!(mo_smem, want_mo);
            }
        }
    }
}

#[test]
fn wave6l2_w6h_qsa_shape_gate_runs_only_with_w3_w6h_before_library_assembly() {
    use crate::qsa::wave3::{Wave3QsaCfg, ENV_QSA_DECODE_SPLIT, WAVE3_OFF};
    use erallm_runtime::RuntimeError;
    let k6p_bytes = 256 * 1024 * 4;
    // NQ = 8, NKV = 4, HD = 256: GQA group G = 2, outside the W6H QSA kernel set {4, 6, 8}.
    let mut g2 = ModelCfg::qwen4_35b();
    (g2.qsa_qh, g2.qsa_kvh, g2.qsa_hd) = (8, 4, 256);
    assert!(crate::qsa::wave3_msl::w6h_qsa_validate(&g2).is_err());
    let decode_tri = preflight(map_get(&[(ENV_W6H_DECODE, "1")])).unwrap().decode;
    assert_eq!(decode_tri, Tri::On);
    let decode = decode_tri == Tri::On;
    // (a) DECODE=1, DECODE_SPLIT=0: the W6H QSA kernels are unused, so G = 2 passes every W6H shape gate.
    assert!(validate_shape(&g2, k6p_bytes).is_ok());
    let w3 = WAVE3_OFF.w6h_open(decode, &g2).unwrap();
    assert!(!w3.w6h && !w3.decode_split);
    // (b) DECODE=1, DECODE_SPLIT=1: `w3.w6h` is on, so G = 2 is a clean config error (no `w6h_gsk_shape` assert).
    let ds = Wave3QsaCfg {
        decode_split: true,
        ..WAVE3_OFF
    };
    assert!(ds.with_w6h(decode).w6h);
    let r = ds.w6h_open(decode, &g2).map_err(RuntimeError::Config);
    assert!(
        matches!(&r, Err(RuntimeError::Config(m))
            if m.contains("G=2") && m.contains(ENV_W6H_DECODE) && m.contains(ENV_QSA_DECODE_SPLIT)),
        "{r:?}"
    );
    // (c) DECODE=Auto, DECODE_SPLIT=1: G = 2 demotes decode cleanly to Off while genuine Wave 3 errors still surface.
    let (w3_auto, dec_auto) = crate::qsa::wave3::open_w6h_tri(
        map_get(&[(ENV_QSA_DECODE_SPLIT, "1")]),
        512,
        &g2,
        Tri::Auto,
    )
    .unwrap();
    assert!(!w3_auto.w6h && w3_auto.decode_split && dec_auto == Tri::Off);
    assert!(crate::qsa::wave3::open_w6h_tri(
        map_get(&[(ENV_QSA_DECODE_SPLIT, "1"), ("Q38_QSA_G", "0")]),
        512,
        &g2,
        Tri::Auto,
    )
    .is_err());
    assert!(
        !ds.w6h_open(false, &g2).unwrap().w6h,
        "DECODE=0 skips the gate"
    );
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        assert!(ds.w6h_open(true, &cfg).unwrap().w6h);
        let (w3_ok, dec_ok) = crate::qsa::wave3::open_w6h_tri(
            map_get(&[(ENV_QSA_DECODE_SPLIT, "1")]),
            512,
            &cfg,
            Tri::Auto,
        )
        .unwrap();
        assert!(w3_ok.w6h && dec_ok == Tri::Auto);
    }
    // `load_model_under_lock` gates `w3` before `load_model_with_lm_argmax` (library assembly / `Kern::bind_wave3`).
    let src = include_str!("../../backend/step_support.rs");
    let gate =
        src.find("wave3::open_w6h_tri(|k| std::env::var(k), topk, &incoming_mcfg, w6b.decode)");
    let gate = gate.unwrap();
    let err = gate + src[gate..].find("map_err(RuntimeError::Config)?").unwrap();
    let lib = src.find("load_model_with_lm_argmax(").unwrap();
    let open = src.find("fn load_model_under_lock(").unwrap();
    assert!(open < gate && gate < err && err < lib && !src.contains(".with_w6h("));
    assert!(
        !src[open..lib].contains("wave3::open_cfg("),
        "ungated Wave 3 open at load"
    );
}

#[test]
fn wave6h_late_bind_fallback_clears_w3_w6h_and_keeps_baseline_priors_under_auto() {
    use crate::backend::spec_runtime::{resolve_metal_dyn_c_csv, METAL_DYN_C_35B_W6H_CSV};
    use crate::qsa::wave3::{Wave3QsaCfg, WAVE3_OFF};
    use erallm_runtime::RuntimeError;
    let base_dyn_c = "10.10,12.10,14.20,17.20,19.10,20.40";
    let miss = || Err(VarError::NotPresent);

    // (1) Auto + eligibility failure -> Ok(None), w3.w6h cleared, build skipped, baseline priors kept.
    let mut w3 = Wave3QsaCfg {
        decode_split: true,
        w6h: true,
        ..WAVE3_OFF
    };
    let mut built_called = false;
    let r = resolve_bind_outcome::<u32>(
        Tri::Auto,
        Err("layer 0 non-K6".into()),
        || {
            built_called = true;
            Ok(1)
        },
        || w3.w6h = false,
    )
    .unwrap();
    assert!(r.is_none() && !built_called && !w3.w6h);
    assert_eq!(
        resolve_metal_dyn_c_csv(true, r.is_some(), base_dyn_c, miss()).unwrap(),
        base_dyn_c
    );

    // (2) Auto + hardware / TG-limit failure in W6hScr::try_new -> Ok(None), w3.w6h cleared, baseline priors kept.
    w3.w6h = true;
    let r = resolve_bind_outcome::<u32>(
        Tri::Auto,
        Ok(()),
        || Err("max_total_threads_per_threadgroup (256) < 512".into()),
        || w3.w6h = false,
    )
    .unwrap();
    assert!(r.is_none() && !w3.w6h);
    assert_eq!(
        resolve_metal_dyn_c_csv(true, r.is_some(), base_dyn_c, miss()).unwrap(),
        base_dyn_c
    );

    // (3) Auto + eligible + build ok -> Ok(Some), w3.w6h stays true, W6H priors selected.
    w3.w6h = true;
    let r = resolve_bind_outcome::<u32>(Tri::Auto, Ok(()), || Ok(7), || w3.w6h = false).unwrap();
    assert_eq!(r, Some(7));
    assert!(w3.w6h);
    assert_eq!(
        resolve_metal_dyn_c_csv(true, r.is_some(), base_dyn_c, miss()).unwrap(),
        METAL_DYN_C_35B_W6H_CSV
    );

    // (4) Explicit On fails closed: eligibility -> Config, hardware build -> Runtime.
    assert!(matches!(
        resolve_bind_outcome::<u32>(Tri::On, Err("bad layer".into()), || Ok(1), || {}),
        Err(RuntimeError::Config(_))
    ));
    assert!(matches!(
        resolve_bind_outcome::<u32>(Tri::On, Ok(()), || Err("tg limit".into()), || {}),
        Err(RuntimeError::Runtime(_))
    ));
}

#[test]
fn wave6h_wave3_qsa_bind_retries_baseline_under_auto_and_fails_closed_under_on() {
    use crate::qsa::wave3::{bind_wave3_with_auto_fallback, Wave3QsaCfg, WAVE3_OFF};

    // Auto: W6H QSA compile/PSO failure clears w3.w6h and retries baseline Wave 3 QSA.
    let mut w3 = Wave3QsaCfg {
        decode_split: true,
        w6h: true,
        ..WAVE3_OFF
    };
    let mut attempts = Vec::new();
    bind_wave3_with_auto_fallback(&mut w3, Tri::Auto, |cfg| {
        attempts.push(cfg.w6h);
        if cfg.w6h {
            Err("k_attn_step_qsa_gsk_w6h compile failed".into())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(attempts, vec![true, false]);
    assert!(w3.decode_split && !w3.w6h);

    // Explicit On: fails closed on W6H QSA failure without retrying baseline QSA.
    let mut w3_on = Wave3QsaCfg {
        decode_split: true,
        w6h: true,
        ..WAVE3_OFF
    };
    let mut on_attempts = 0;
    let err = bind_wave3_with_auto_fallback(&mut w3_on, Tri::On, |_| {
        on_attempts += 1;
        Err("k_attn_step_qsa_gsk_w6h compile failed".into())
    })
    .unwrap_err();
    assert_eq!(on_attempts, 1);
    assert!(err.contains("k_attn_step_qsa_gsk_w6h"), "{err}");
    assert!(w3_on.w6h);
}
