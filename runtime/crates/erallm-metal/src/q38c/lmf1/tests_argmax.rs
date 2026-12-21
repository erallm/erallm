//! 0-GPU tests of Metal Wave 6B fused `lm_head` argmax: strict toggle, MSL structure / isolation, offline
//! `xcrun metal -Werror` of both presets, and a lane-exact CPU model of `k_stq_k6_lm_argmax_m{1..6}` +
//! `k_stq_lm_argmax_reduce` checked against the `k_stq_argmax_m` contract.
use super::msl_argmax::*;
use crate::model_cfg::ModelCfg;

const NSG: usize = LM_ARGMAX_NSG;
const TPS: usize = LM_ARGMAX_TPS;
const NKS: usize = NSG / (8 / TPS);
const MAXU: u32 = 0xFFFF_FFFF;

fn h(b: u16) -> f32 {
    crate::stq::f16_to_f32(b)
}

/// Branch-free N = 96 lane window of the `k6_gemv` inner loop.
fn cpu_bits(w: &[u32], g: usize) -> (u32, u32) {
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
    let (a, b, c) = (w[last], w[prev], w[wc]);
    ((a >> sa) | ((b << 16) << sb), (b >> sa) | ((c << 16) << sb))
}

fn cpu_word_at(bits: (u32, u32), sh: u32) -> u16 {
    let w = if sh == 0 {
        bits.0
    } else if sh <= 16 {
        bits.0 >> sh
    } else if sh < 32 {
        (bits.0 >> sh) | (bits.1 << (32 - sh))
    } else {
        bits.1 >> (sh - 32)
    };
    (w & 0xFFFF) as u16
}

fn cpu_unscaled96(cw: u16) -> f32 {
    let (mult, mask) = crate::stq::trellis_w15_pair(96).unwrap();
    let p = ((cw as u32) & 0x7FFF).wrapping_mul(mult) & mask;
    let s = crate::stq::f32_to_f16(h((p & 0xFFFF) as u16) + h((p >> 16) as u16));
    h(s)
}

/// `half(H128(x * suh))`, the fused `xp` build (0-ULP vs `stq_h128_simd`, as `k_stq_h128_pre`).
fn cpu_xp(x: &[f32], suh: &[u16]) -> Vec<u16> {
    let mut t: Vec<f32> = x.iter().zip(suh).map(|(&a, &s)| a * h(s)).collect();
    crate::stq::h128_inplace_f32(&mut t);
    t.iter().map(|&v| crate::stq::f32_to_f16(v)).collect()
}

/// Simdgroup-0 epilogue `lm_argmax_tg_store`: lane-local ascending scan + simd_any / simd_max / simd_min.
fn cpu_tg_store(v: &[f32; 128], col0: u32) -> (u32, u32) {
    let (mut bv, mut bi, mut bad) = ([f32::NEG_INFINITY; 32], [MAXU; 32], false);
    for l in 0..32 {
        for c in 0..4 {
            let q = v[l + 32 * c];
            if q.is_nan() || q.is_infinite() {
                bad |= q.is_nan() || q > 0.0;
            } else if bi[l] == MAXU || q > bv[l] {
                bv[l] = q;
                bi[l] = col0 + (l + 32 * c) as u32;
            }
        }
    }
    let ok = !bad && bi.iter().any(|&i| i != MAXU);
    let sm = if ok {
        bv.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    } else {
        f32::NEG_INFINITY
    };
    let si = if ok {
        (0..32)
            .filter(|&l| bi[l] != MAXU && bv[l] == sm)
            .map(|l| bi[l])
            .min()
            .unwrap_or(MAXU)
    } else {
        MAXU
    };
    (sm.to_bits(), if bad { PART_BAD } else { si })
}

/// `k_stq_lm_argmax_reduce` (256 threads = 8 simdgroups, thread-strided scan, then simdgroup 0 over 8 lanes).
fn cpu_reduce(part: &[(u32, u32)], v: u32) -> u32 {
    let (mut sv, mut si, mut sbad) = ([f32::NEG_INFINITY; 8], [MAXU; 8], [false; 8]);
    for sg in 0..8 {
        let (mut tm, mut ti, mut tbad) = ([f32::NEG_INFINITY; 32], [MAXU; 32], false);
        for l in 0..32 {
            let mut b = sg * 32 + l;
            while b < part.len() {
                let (vb, i) = part[b];
                if i == PART_BAD {
                    tbad = true;
                } else if i != MAXU {
                    let x = f32::from_bits(vb);
                    if ti[l] == MAXU || x > tm[l] {
                        tm[l] = x;
                        ti[l] = i;
                    }
                }
                b += 256;
            }
        }
        let ok = !tbad && ti.iter().any(|&i| i != MAXU);
        let m = if ok {
            tm.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        } else {
            f32::NEG_INFINITY
        };
        sv[sg] = m;
        si[sg] = if ok {
            (0..32)
                .filter(|&l| ti[l] != MAXU && tm[l] == m)
                .map(|l| ti[l])
                .min()
                .unwrap_or(MAXU)
        } else {
            MAXU
        };
        sbad[sg] = tbad;
    }
    let g_ok = !sbad.iter().any(|&b| b) && si.iter().any(|&i| i != MAXU);
    if !g_ok {
        return MAXU;
    }
    let fm = sv.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let fi = (0..8)
        .filter(|&s| si[s] != MAXU && sv[s] == fm)
        .map(|s| si[s])
        .min()
        .unwrap_or(MAXU);
    if fi < v {
        fi
    } else {
        MAXU
    }
}

/// Baseline `k_stq_argmax_m` over one token's logits (1024 threads = 32 simdgroups).
fn cpu_argmax_m(y: &[f32]) -> u32 {
    let (mut m, mut mi, mut bad) = (
        vec![f32::NEG_INFINITY; 1024],
        vec![MAXU; 1024],
        vec![false; 1024],
    );
    for tid in 0..1024 {
        let mut i = tid;
        while i < y.len() {
            let v = y[i];
            if v.is_nan() || v.is_infinite() {
                bad[tid] |= v.is_nan() || v > 0.0;
            } else if mi[tid] == MAXU || v > m[tid] {
                m[tid] = v;
                mi[tid] = i as u32;
            }
            i += 1024;
        }
    }
    let (mut bv, mut bi, mut bb) = ([f32::NEG_INFINITY; 32], [MAXU; 32], [false; 32]);
    for sg in 0..32 {
        let r = sg * 32..sg * 32 + 32;
        let sbad = bad[r.clone()].iter().any(|&b| b);
        let ok = !sbad && mi[r.clone()].iter().any(|&i| i != MAXU);
        let sm = if ok {
            m[r.clone()]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        } else {
            f32::NEG_INFINITY
        };
        bv[sg] = sm;
        bi[sg] = if ok {
            r.filter(|&t| mi[t] != MAXU && m[t] == sm)
                .map(|t| mi[t])
                .min()
                .unwrap_or(MAXU)
        } else {
            MAXU
        };
        bb[sg] = sbad;
    }
    let g_ok = !bb.iter().any(|&b| b) && bi.iter().any(|&i| i != MAXU);
    if !g_ok {
        return MAXU;
    }
    let fm = bv.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let fi = (0..32)
        .filter(|&s| bi[s] != MAXU && bv[s] == fm)
        .map(|s| bi[s])
        .min()
        .unwrap_or(MAXU);
    if (fi as usize) < y.len() {
        fi
    } else {
        MAXU
    }
}

/// Semantic contract of `k_stq_argmax_m` (independent of any lane structure).
fn spec_argmax(y: &[f32]) -> u32 {
    if y.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return MAXU;
    }
    let mut best: Option<(f32, usize)> = None;
    for (i, &v) in y.iter().enumerate() {
        if v.is_finite() && best.is_none_or(|(b, _)| v > b) {
            best = Some((v, i));
        }
    }
    best.map_or(MAXU, |(_, i)| i as u32)
}

/// Fused two-level argmax over given logits (`V / 128` TG epilogues + reduce).
fn fused_argmax(y: &[f32]) -> u32 {
    let part: Vec<(u32, u32)> = y
        .chunks_exact(128)
        .enumerate()
        .map(|(b, c)| cpu_tg_store(c.try_into().unwrap(), (b * 128) as u32))
        .collect();
    cpu_reduce(&part, y.len() as u32)
}

/// Lane-exact CPU model of `k_stq_k6_lm_argmax_m{m_cap}` with `m_live` live tokens (`x` rows `0..m_live`):
/// returns the per-token 128-logit blocks (the values handed to `lm_argmax_tg_store`) and fills
/// `part[t * stride + base + tg]`.
#[allow(clippy::too_many_arguments)]
fn cpu_fused_kernel(
    words: &[u32],
    xs: &[Vec<f32>],
    suh: &[u16],
    svh: &[u16],
    it: usize,
    ot: usize,
    m_cap: usize,
    stride: usize,
    base: usize,
    part: &mut [(u32, u32)],
) -> Vec<Vec<f32>> {
    let m_live = xs.len().min(m_cap);
    assert!(m_live >= 1);
    let ntb = 8 / TPS;
    let tks = ot * 48;
    // xp[t] for t in 0..m_cap: rows past m_live replicate tc = min(t, m_live - 1), as the kernel.
    let xp: Vec<Vec<u16>> = (0..m_cap)
        .map(|t| cpu_xp(&xs[t.min(m_live - 1)], suh))
        .collect();
    let mut logits = vec![vec![0f32; ot * 16]; m_live];
    for tg in 0..ot / 8 {
        let mut red = vec![vec![vec![0f32; 128]; NKS]; m_cap];
        for sg in 0..NSG {
            let (tb, ks) = (sg % ntb, sg / ntb);
            let mut acc = vec![vec![vec![[0f32; 2]; TPS]; m_cap]; 32];
            // K chunks of 8 H128 blocks, tk = ks .. bn * 8 step nks inside each chunk.
            let nb = it / 8;
            let mut b0 = 0;
            while b0 < nb {
                let bn = (nb - b0).min(8);
                let mut tk = ks;
                while tk < bn * 8 {
                    let atk = b0 * 8 + tk;
                    let wbase = tg * 384 + tb * TPS * 48 + atk * tks;
                    for (lane, al) in acc.iter_mut().enumerate() {
                        let fn_ = (lane & 3) * 2;
                        for j in 0..TPS {
                            let w = &words[wbase + j * 48..wbase + j * 48 + 48];
                            let bits = cpu_bits(w, lane);
                            let p: Vec<f32> = (0..8)
                                .map(|q| {
                                    cpu_unscaled96(cpu_word_at(bits, (48 - 6 * (q + 1)) as u32))
                                })
                                .collect();
                            for (t, at) in al.iter_mut().enumerate() {
                                let x = |o: usize| h(xp[t][atk * 16 + fn_ + o]);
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
                    tk += NKS;
                }
                b0 += 8;
            }
            for t in 0..m_cap {
                for j in 0..TPS {
                    for v in 0..2 {
                        let s1: Vec<f32> = (0..32)
                            .map(|l| acc[l][t][j][v] + acc[l ^ 1][t][j][v])
                            .collect();
                        let s2: Vec<f32> = (0..32).map(|l| s1[l] + s1[l ^ 2]).collect();
                        for l in 0..32 {
                            if (l & 3) == (j & 3) {
                                red[t][ks][(tb * TPS + j) * 16 + (l >> 2) + 8 * v] = s2[l];
                            }
                        }
                    }
                }
            }
        }
        for t in 0..m_live {
            let mut v = red[t][0].clone();
            for r in red[t].iter().skip(1) {
                for c in 0..128 {
                    v[c] += r[c];
                }
            }
            v.iter_mut().for_each(|x| *x *= 4096.0);
            crate::stq::h128_inplace_f32(&mut v);
            for c in 0..128 {
                v[c] *= h(svh[tg * 128 + c]);
            }
            logits[t][tg * 128..tg * 128 + 128].copy_from_slice(&v);
            part[t * stride + base + tg] =
                cpu_tg_store(v.as_slice().try_into().unwrap(), (tg * 128) as u32);
        }
    }
    logits
}

struct Case {
    it: usize,
    ot: usize,
    words: Vec<u32>,
    tr: Vec<u16>,
    suh: Vec<u16>,
    svh: Vec<u16>,
    xs: Vec<Vec<f32>>,
}

fn make_case(it: usize, ot: usize, seed: u64) -> Case {
    let mut rng = seed;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let tr: Vec<u16> = (0..it * ot * 96).map(|_| (next() >> 16) as u16).collect();
    let words = tr
        .chunks_exact(2)
        .map(|c| (c[0] as u32) | ((c[1] as u32) << 16))
        .collect();
    let mut f16r = |lo: f32| crate::stq::f32_to_f16(lo + ((next() % 1000) as f32) / 1000.0);
    let suh: Vec<u16> = (0..it * 16).map(|_| f16r(0.5)).collect();
    let svh: Vec<u16> = (0..ot * 16).map(|_| f16r(0.5)).collect();
    let xs = (0..LM_ARGMAX_M_MAX)
        .map(|_| {
            (0..it * 16)
                .map(|_| ((next() % 20001) as f32 / 10000.0 - 1.0) * 0.5)
                .collect()
        })
        .collect();
    Case {
        it,
        ot,
        words,
        tr,
        suh,
        svh,
        xs,
    }
}

#[test]
fn wave6b_lm_argmax_toggle_is_strict() {
    use crate::backend::spec_runtime::Tri;
    let env = |v: Option<&'static str>| {
        move |k: &str| match (k, v) {
            (ENV_WAVE6_LM_ARGMAX, Some(s)) => Ok(s.to_string()),
            _ => Err(std::env::VarError::NotPresent),
        }
    };
    assert_eq!(lm_argmax_from_env(&env(None)), Ok(Tri::Auto));
    assert_eq!(lm_argmax_from_env(&env(Some(""))), Ok(Tri::Auto));
    assert_eq!(lm_argmax_from_env(&env(Some("0"))), Ok(Tri::Off));
    assert_eq!(lm_argmax_from_env(&env(Some("1"))), Ok(Tri::On));
    for bad in ["2", "true", "on", "01", " 1", "1 ", "-1"] {
        let e = lm_argmax_from_env(&env(Some(bad))).unwrap_err();
        assert!(e.contains(ENV_WAVE6_LM_ARGMAX), "{bad}: {e}");
    }
}

#[test]
fn wave6b_shape_contract_and_partial_scratch() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        assert!(validate_lm_argmax_shape(cfg.d, cfg.vocab, 96).is_ok());
        // 6 tokens x 1940 blocks x 8 B = 93,120 B (vs 6 x 248,320 x 4 B = 5.96 MB of logits).
        assert_eq!(lm_argmax_partial_bytes(cfg.vocab), 93_120);
    }
    for (d, v, r) in [
        (2560, 248_336, 96),
        (2600, 248_320, 96),
        (2560, 248_320, 64),
        (0, 128, 96),
        (128, 0, 96),
    ] {
        assert!(validate_lm_argmax_shape(d, v, r).is_err(), "{d} {v} {r}");
    }
}

#[test]
fn wave6b_msl_structure_and_baseline_isolation() {
    let cfg = ModelCfg::qwen4_35b();
    let lib = lmh_argmax_msl_for(&cfg);
    let base = crate::stq_kern::stq_msl_for(&cfg);
    assert!(
        lib.starts_with(&base),
        "baseline stq source must be a verbatim prefix"
    );
    for n in lm_argmax_kernel_names() {
        assert_eq!(lib.matches(&format!("kernel void {n}(")).count(), 1, "{n}");
        assert!(!base.contains(&n), "{n} leaked into stq.metal");
        assert!(!super::lmh_frt1_msl_for(cfg.d, cfg.vocab).contains(&n));
        assert!(!crate::stq_kern::kernel_names().contains(&n));
    }
    for m in 1..=LM_ARGMAX_M_MAX {
        let k = k6_lm_argmax_msl(m);
        let gemv = crate::stq_kern::k6_gemv_msl(&lm_argmax_kernel_name(m), m, NSG, TPS);
        let cut = gemv.find("  threadgroup float* red = smem;\n").unwrap();
        // Hot loop is the production k6_gemv text verbatim; the epilogue never stores logits.
        assert!(k.contains(&gemv[..cut]), "m={m}");
        let epi = &k[k.find("  threadgroup float* red = smem;\n").unwrap()..];
        assert!(!epi.contains("y[ob"), "m={m} stores logits");
        assert_eq!(epi.matches("lm_argmax_tg_store(").count(), m);
        assert!(epi.contains(&format!("for (uint k = 1u; k < {NKS}u; k++)")));
    }
}

#[test]
fn wave6b_library_compiles_offline_for_both_presets() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6b_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, cfg) in [
        ("lmh_argmax_35b.metal", ModelCfg::qwen4_35b()),
        ("lmh_argmax_125b.metal", ModelCfg::qwen38_125b()),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, lmh_argmax_msl_for(&cfg)).unwrap();
        let frt_src = super::lmh_frt1_msl_for(cfg.d, cfg.vocab);
        for k in ["k_frt1_scan_obc", "k_frt1_scan_obc_keys", "k_top32_blocks"] {
            assert!(
                frt_src.contains(&format!("kernel void {k}(")),
                "missing {k}"
            );
        }
        let frt_path = dir.join(format!("frt1_{name}"));
        std::fs::write(&frt_path, frt_src).unwrap();
        const MSL32_FLAGS: &[&str] = &[
            "-std=metal3.2",
            "-Wall",
            "-Werror",
            "-Wextra",
            "-fno-fast-math",
        ];
        const MSL31_FLAGS: &[&str] = &["-std=metal3.1", "-Wall", "-Werror", "-ferror-limit=0"];
        // check_hygiene.sh flags: zero warnings / errors.
        match crate::tests_offline_metal::compile_with(
            &path,
            MSL32_FLAGS,
            &path.with_extension("metal3.2.air"),
        ) {
            None => {
                eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}");
                continue;
            }
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name} metal3.2: {stderr}"),
        }
        let (fok, ferr) = crate::tests_offline_metal::compile_with(
            &frt_path,
            MSL32_FLAGS,
            &frt_path.with_extension("metal3.2.air"),
        )
        .unwrap();
        assert!(fok && ferr.is_empty(), "frt1_{name} metal3.2: {ferr}");
        // metal3.1 -Wall -Werror: the baseline stq.metal prefix needs MSL 3.2 (seq_cst `atomic_thread_fence`), so
        // only require that no diagnostic points into the appended Wave 6B text.
        let base_lines = crate::stq_kern::stq_msl_for(&cfg).lines().count();
        let (_, stderr) = crate::tests_offline_metal::compile_with(
            &path,
            MSL31_FLAGS,
            &path.with_extension("metal3.1.air"),
        )
        .unwrap();
        for l in stderr
            .lines()
            .filter(|l| l.contains(name) && (l.contains(": error:") || l.contains(": warning:")))
        {
            let line: usize = l.split(':').nth(1).and_then(|n| n.parse().ok()).expect(l);
            assert!(
                line <= base_lines,
                "{name} metal3.1 diagnostic in Wave 6B text: {l}"
            );
        }
    }
}

#[test]
fn wave6b_fused_m_invariance_and_parity_vs_full_logits_argmax() {
    // IT = 16 (one partial K chunk), 40 (5 blocks, nks idle tail), 72 (2 K chunks); 3..6 vocab blocks.
    for (it, ot, seed) in [
        (16usize, 48usize, 0x9E37u64),
        (40, 24, 0x51ED),
        (72, 32, 0xC0FE),
    ] {
        let c = make_case(it, ot, seed ^ 0x2545_F491_4F6C_DD1D);
        let nb = ot / 8;
        let v = (ot * 16) as u32;
        // M = 1 per token alone (partials at base t * nb, as the non-uniform-stride dispatch).
        let mut p1 = vec![(0u32, 0u32); LM_ARGMAX_M_MAX * nb];
        let mut l1 = Vec::new();
        for t in 0..LM_ARGMAX_M_MAX {
            l1.push(
                cpu_fused_kernel(
                    &c.words,
                    &c.xs[t..t + 1],
                    &c.suh,
                    &c.svh,
                    it,
                    ot,
                    1,
                    nb,
                    t * nb,
                    &mut p1,
                )
                .remove(0),
            );
        }
        for m in 1..=LM_ARGMAX_M_MAX {
            let mut pm = vec![(0u32, 0u32); LM_ARGMAX_M_MAX * nb];
            let lm = cpu_fused_kernel(
                &c.words,
                &c.xs[..m],
                &c.suh,
                &c.svh,
                it,
                ot,
                m,
                nb,
                0,
                &mut pm,
            );
            for t in 0..m {
                let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&lm[t]), bits(&l1[t]), "logits m={m} t={t} it={it}");
                assert_eq!(
                    &pm[t * nb..(t + 1) * nb],
                    &p1[t * nb..(t + 1) * nb],
                    "partials m={m} t={t}"
                );
                let tok = cpu_reduce(&pm[t * nb..(t + 1) * nb], v);
                // Parity: two-level fused argmax == k_stq_argmax_m on the full logits == the semantic contract.
                assert_eq!(tok, cpu_argmax_m(&lm[t]), "m={m} t={t}");
                assert_eq!(tok, spec_argmax(&lm[t]));
                // Reference K6 matvec (f64): chosen row is the f64 maximum up to the FP32 model error.
                let r =
                    crate::stq::project_f64_kernel_ref(&c.xs[t], &c.tr, &c.suh, &c.svh, it, ot, 96);
                let rmax = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let scale = r.iter().map(|x| x.abs()).fold(0.0, f64::max);
                assert!(
                    rmax - r[tok as usize] <= 1e-5 * scale,
                    "m={m} t={t}: {} vs {rmax}",
                    r[tok as usize]
                );
            }
            // A kernel launched with m_cap = 6 but fewer live tokens matches too (replicated rows never stored).
            if m < LM_ARGMAX_M_MAX {
                let mut pc = vec![(MAXU, MAXU); LM_ARGMAX_M_MAX * nb];
                cpu_fused_kernel(
                    &c.words,
                    &c.xs[..m],
                    &c.suh,
                    &c.svh,
                    it,
                    ot,
                    LM_ARGMAX_M_MAX,
                    nb,
                    0,
                    &mut pc,
                );
                assert_eq!(&pc[..m * nb], &pm[..m * nb]);
                assert!(pc[m * nb..].iter().all(|&p| p == (MAXU, MAXU)));
            }
        }
    }
}

#[test]
fn wave6b_two_level_argmax_matches_k_stq_argmax_m_on_ties_and_non_finite() {
    let mut rng = 0x0123_4567_89AB_CDEFu64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let pool = [-2.0f32, -1.0, -0.0, 0.0, 0.5, 1.0, 1.0, 3.0];
    for trial in 0..600 {
        let nb = [1usize, 2, 3, 9, 17, 40, 300][trial % 7];
        let mut y: Vec<f32> = (0..nb * 128)
            .map(|_| match next() % 1000 {
                0 => f32::NEG_INFINITY,
                1 if trial % 3 == 0 => f32::NAN,
                2 if trial % 5 == 0 => f32::INFINITY,
                r => pool[(r % 8) as usize] * if trial % 2 == 0 { 1.0 } else { 1e-30 },
            })
            .collect();
        if trial % 11 == 0 {
            y.iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
        }
        let want = spec_argmax(&y);
        assert_eq!(cpu_argmax_m(&y), want, "baseline model, trial {trial}");
        assert_eq!(fused_argmax(&y), want, "fused, trial {trial}");
    }
}

#[test]
fn wave6b_tie_break_and_non_finite_cases() {
    let blk = |n: usize| vec![-1.0f32; n * 128];
    // Intra-TG, same lane (cols 5, 37) and across lanes (cols 3 vs 70): lowest column wins.
    let mut y = blk(1);
    y[37] = 2.0;
    y[5] = 2.0;
    assert_eq!(fused_argmax(&y), 5);
    let mut y = blk(1);
    y[70] = 2.0;
    y[3] = 2.0;
    assert_eq!(fused_argmax(&y), 3);
    // Across TGs: equal maxima in blocks 0 and 2 -> block 0; strictly larger later block wins.
    let mut y = blk(4);
    y[300] = 7.0;
    y[100] = 7.0;
    assert_eq!(fused_argmax(&y), 100);
    y[511] = 7.5;
    assert_eq!(fused_argmax(&y), 511);
    // +0.0 == -0.0: lowest index.
    let mut y = blk(2);
    y[200] = 0.0;
    y[10] = -0.0;
    assert_eq!(fused_argmax(&y), 10);
    // -inf ignored; a lone finite value wins even if tiny.
    let mut y = vec![f32::NEG_INFINITY; 3 * 128];
    y[250] = -1e30;
    assert_eq!(fused_argmax(&y), 250);
    // k_stq_argmax_m contract: NaN or +inf anywhere, or no finite value -> 0xFFFFFFFF sentinel.
    for (pos, bad) in [(0usize, f32::NAN), (383, f32::NAN), (130, f32::INFINITY)] {
        let mut y = blk(3);
        y[pos] = bad;
        assert_eq!(fused_argmax(&y), MAXU);
        assert_eq!(cpu_argmax_m(&y), MAXU);
    }
    assert_eq!(fused_argmax(&vec![f32::NEG_INFINITY; 256]), MAXU);
    assert_eq!(cpu_argmax_m(&vec![f32::NEG_INFINITY; 256]), MAXU);
}

#[test]
fn wave6b_stride_overflow_trellis_words_and_dup_out_offsets() {
    // M2: reject K6 trellis word counts exceeding 32-bit uint word indexing (`(D/16)*(V/16)*48 > u32::MAX`).
    assert!(validate_lm_argmax_shape(2048, 248_320, 96).is_ok());
    assert!(validate_lm_argmax_shape(4096, 248_320, 96).is_ok());
    assert!(validate_lm_argmax_shape(32_768, 1_048_576, 96).is_err());
    // Exact boundary: D=16384 (1024 tiles), V=139810*16? Check 1024 * 87382 * 48 = 4_295_000_064 > u32::MAX vs 1024 * 87376 * 48 = 4_294_705_152 <= u32::MAX.
    assert!(validate_lm_argmax_shape(16_384, 87_376 * 16, 96).is_ok());
    assert!(validate_lm_argmax_shape(16_384, 87_384 * 16, 96).is_err());

    // M1: uniform x_stride must ensure `(xo[last] - xo[0]) / 4 + D - 1 <= u32::MAX`.
    assert_eq!(
        lm_argmax_uniform_x_stride(&[0, 8192, 16384], 2048),
        Some(2048)
    );
    assert_eq!(
        lm_argmax_uniform_x_stride(&[0, 1u64 << 33, 1u64 << 34], 2048),
        None
    );
    let max_span_ok = (u32::MAX as u64 - 2047) * 4;
    assert_eq!(
        lm_argmax_uniform_x_stride(&[0, max_span_ok], 2048),
        Some(u32::MAX - 2047)
    );
    assert_eq!(
        lm_argmax_uniform_x_stride(&[0, max_span_ok + 4], 2048),
        None
    );
    assert_eq!(lm_argmax_uniform_x_stride(&[0, 8192, 24576], 2048), None);

    // m2: duplicate output offsets force ordered per-token writes; distinct noncontiguous offsets batch cleanly.
    assert_eq!(lm_argmax_batch_out_offs(&[0, 0]), None);
    assert_eq!(lm_argmax_batch_out_offs(&[4, 12, 4]), None);
    assert_eq!(lm_argmax_batch_out_offs(&[0, 1u64 << 35]), None);
    let (ob, offs) = lm_argmax_batch_out_offs(&[12, 4, 24]).expect("distinct aligned offsets");
    assert_eq!(ob, 4);
    assert_eq!(&offs[..3], &[2, 0, 5]);
}

#[test]
fn wave6b_resolve_lm_argmax_build_tri_semantics() {
    use crate::backend::spec_runtime::Tri;
    let mut called = false;
    assert_eq!(
        resolve_lm_argmax_build(Tri::Off, || -> Result<u32, String> {
            called = true;
            Ok(1)
        }),
        Ok(None)
    );
    assert!(!called, "Tri::Off must not compile or probe pipelines");

    assert_eq!(
        resolve_lm_argmax_build(Tri::Auto, || Ok(42u32)),
        Ok(Some(42))
    );
    assert_eq!(
        resolve_lm_argmax_build(Tri::Auto, || -> Result<u32, String> {
            Err("k_stq_k6_lm_argmax_m1: max 256 threads/TG < 512".into())
        }),
        Ok(None),
        "Tri::Auto must fall back cleanly on compile or TG-capacity failure"
    );

    let err = resolve_lm_argmax_build(Tri::On, || -> Result<u32, String> {
        Err("k_stq_k6_lm_argmax_m1: max 256 threads/TG < 512".into())
    })
    .unwrap_err();
    assert!(err.contains("threads/TG"), "{err}");
}
