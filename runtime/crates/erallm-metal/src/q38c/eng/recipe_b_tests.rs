//! Recipe B GPU checks: zero-centred RMSNorm (`NORM_OFF = 1.0f` added in FP32) and the affine-8 g64 `lm_head` GEMV
//! (`k_lm`). Raw BF16 dense GEMV/GEMM parity lives in `bf16d.rs`; Q4PLES1 code_bits=768 in `ple/tests.rs`.

use crate::metalkern::affine::{bodies_source, body_name, AOpts, Aff};
use metal::{Buffer, CompileOptions, Device, MTLResourceOptions, MTLSize};

fn bf16(f: f32) -> u16 {
    let u = f.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
fn f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}
fn buf<T>(dev: &Device, v: &[T]) -> Buffer {
    dev.new_buffer_with_data(
        v.as_ptr() as *const _,
        std::mem::size_of_val(v).max(16) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
fn read_f32(b: &Buffer, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n).to_vec() }
}
fn lib(dev: &Device, src: &str) -> metal::Library {
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    dev.new_library_with_source(src, &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"))
}

// 35B HC geometry: 4 streams x 2048
const HD: usize = 2048;
const NST: usize = 4;
const MT: usize = 2;

/// Runs `k_hc_norm` (grouped HC RMSNorm) with the given `NORM_OFF`; returns token-major `[MT][NST*HD]`.
fn run_hc_norm(dev: &Device, zero_centred: bool, h: &[f32], w: &[u16]) -> Vec<f32> {
    let src = String::from("#include <metal_stdlib>\nusing namespace metal;\n")
        + "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n"
        + &crate::model_cfg::norm_msl_for(
            &crate::hcmoe::hcmoe_msl_tpl(HD, NST, 256, 256, 8, 512, 1e-6),
            zero_centred,
        );
    let l = lib(dev, &src);
    let ps = dev
        .new_compute_pipeline_state_with_function(&l.get_function("k_hc_norm", None).unwrap())
        .unwrap();
    let (hb, wb) = (buf(dev, h), buf(dev, w));
    let nb = buf(dev, &vec![f32::NAN; MT * NST * HD]);
    let q = dev.new_command_queue();
    let cb = q.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    e.set_compute_pipeline_state(&ps);
    e.set_buffer(0, Some(&hb), 0);
    e.set_buffer(1, Some(&wb), 0);
    e.set_buffer(2, Some(&nb), 0);
    e.dispatch_thread_groups(
        MTLSize::new(NST as u64, MT as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    // K-sliced [k/1024][t][1024] -> token-major
    let raw = read_f32(&nb, MT * NST * HD);
    let mut out = vec![0f32; MT * NST * HD];
    for t in 0..MT {
        for k in 0..NST * HD {
            out[t * NST * HD + k] = raw[(k / 1024) * MT * 1024 + t * 1024 + k % 1024];
        }
    }
    out
}

/// FP64 reference: n = h * rsqrt(mean_s(h^2) + eps) * gamma(k)
fn hc_norm_ref(h: &[f32], gamma: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut out = vec![0f64; h.len()];
    for t in 0..MT {
        for s in 0..NST {
            let o = t * NST * HD + s * HD;
            let ms = h[o..o + HD]
                .iter()
                .map(|&v| v as f64 * v as f64)
                .sum::<f64>()
                / HD as f64;
            let r = 1.0 / (ms + 1e-6).sqrt();
            for i in 0..HD {
                out[o + i] = h[o + i] as f64 * r * gamma(s * HD + i);
            }
        }
    }
    out
}

#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn zero_centred_rmsnorm_adds_exact_fp32_one() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let mut r = Lcg(0x5eed_0001);
    let h: Vec<f32> = (0..MT * NST * HD).map(|_| r.next() * 3.0).collect();
    // HF zero-centred gammas: small |w| where bf16(1 + w) would lose most of w's mantissa
    let w: Vec<u16> = (0..NST * HD).map(|_| bf16(r.next() * 0.05)).collect();

    let got = run_hc_norm(&dev, true, &h, &w);
    let exact = hc_norm_ref(&h, |k| 1.0 + f(w[k]) as f64);
    let folded = hc_norm_ref(&h, |k| f(bf16(1.0 + f(w[k]))) as f64);
    let (mut max_rel, mut fold_rel) = (0f64, 0f64);
    for i in 0..got.len() {
        let den = exact[i].abs().max(1e-3);
        max_rel = max_rel.max((got[i] as f64 - exact[i]).abs() / den);
        fold_rel = fold_rel.max((folded[i] - exact[i]).abs() / den);
    }
    // FP32 rsqrt + 2 products: a few ULP; a BF16 fold-back of (1 + w) costs up to 2^-9 relative
    assert!(
        max_rel < 4e-6,
        "zero-centred norm max rel err {max_rel:e} vs FP32 1+w reference"
    );
    assert!(
        fold_rel > 1e-3,
        "test is not discriminating: BF16 fold-back rel err only {fold_rel:e}"
    );

    // Legacy plus-one checkpoints (NORM_OFF = 0) read the stored gamma unchanged: with w chosen so that 1 + w is
    // exactly representable in BF16, zero-centred(w) and legacy(1 + w) must be bit-identical.
    let w2: Vec<u16> = (0..NST * HD)
        .map(|_| bf16(((r.next() * 64.0).round()) / 128.0))
        .collect();
    let w2_plus: Vec<u16> = w2.iter().map(|&b| bf16(1.0 + f(b))).collect();
    for (&a, &b) in w2.iter().zip(&w2_plus) {
        assert_eq!(f(b), 1.0 + f(a), "fixture: 1 + w must be BF16-exact");
    }
    let zc = run_hc_norm(&dev, true, &h, &w2);
    let legacy = run_hc_norm(&dev, false, &h, &w2_plus);
    for i in 0..zc.len() {
        assert_eq!(
            zc[i].to_bits(),
            legacy[i].to_bits(),
            "[{i}] zc {} vs legacy {}",
            zc[i],
            legacy[i]
        );
    }
}

#[test]
fn norm_convention_keeps_legacy_msl_byte_identical() {
    let tpl = crate::hcmoe::hcmoe_msl_tpl(HD, NST, 256, 256, 8, 512, 1e-6);
    assert!(tpl.contains("(bfh(w[s * HD_ + i]) + NORM_OFF)"));
    let zc = crate::model_cfg::norm_msl_for(&tpl, true);
    assert!(zc.contains("NORM_OFF = 1.0f;") && zc.contains("#ifndef ERALLM_NORM_OFF_DEFINED"));
    assert!(
        zc.ends_with(&tpl),
        "zero-centred keeps the template body verbatim"
    );
    // legacy: no prelude, every `(<gamma> + NORM_OFF)` unwrapped to the pre-Recipe-B `<gamma>` text
    let legacy = crate::model_cfg::norm_msl_for(&tpl, false);
    assert!(!legacy.contains("NORM_OFF"));
    assert_eq!(
        legacy,
        tpl.replace("(bfh(w[s * HD_ + i]) + NORM_OFF)", "bfh(w[s * HD_ + i])")
    );
    assert!(legacy.contains("* r * bfh(w[s * HD_ + i]);"));
    // nested parentheses inside / around the wrapper (the PLE gate product)
    let ple = "dt += (kk[u] * rk * (bfp(nk[s * PD + i]) + NORM_OFF)) * (hh[u] * (bfp(nq[(s) * PD + i]) + NORM_OFF));";
    assert_eq!(
        crate::model_cfg::norm_msl_for(ple, false),
        "dt += (kk[u] * rk * bfp(nk[s * PD + i])) * (hh[u] * bfp(nq[(s) * PD + i]));"
    );
}

/// Affine-8 g64 `lm_head` through the production `k_lm` wrapper (`w_plain` over the A8 body, packed `s | b << 16`).
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn affine8_g64_lm_head_k_lm_matches_fp64_reference() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let (d, v, gs) = (2048usize, 1000usize, 64usize);
    let o1 = AOpts {
        rows: super::msl::gemv_r(),
        gs,
        gather: None,
    };
    let src = String::from("#include <metal_stdlib>\nusing namespace metal;\n")
        + &bodies_source(&[Aff::A8], &[d], &[1], &o1)
        + &super::msl::w_plain("k_lm", &body_name(Aff::A8, d, 1, &o1), v);
    let l = lib(&dev, &src);
    let ps = dev
        .new_compute_pipeline_state_with_function(&l.get_function("k_lm", None).unwrap())
        .unwrap();
    let mut r = Lcg(0x5eed_0002);
    let q: Vec<u8> = (0..v * d)
        .map(|_| ((r.next() + 1.0) * 127.9) as u8)
        .collect();
    let ng = d / gs;
    let (sc, bi): (Vec<u16>, Vec<u16>) = (0..v * ng)
        .map(|_| {
            (
                bf16(0.002 + 0.001 * r.next()),
                bf16(-0.25 + 0.05 * r.next()),
            )
        })
        .unzip();
    // same packing as `scratch::load_head`
    let sb: Vec<u32> = sc
        .iter()
        .zip(&bi)
        .map(|(&s, &b)| s as u32 | (b as u32) << 16)
        .collect();
    let x: Vec<f32> = (0..d).map(|_| r.next()).collect();
    let (qb, sbb, xb) = (buf(&dev, &q), buf(&dev, &sb), buf(&dev, &x));
    let yb = buf(&dev, &vec![f32::NAN; v]);
    let cq = dev.new_command_queue();
    let cb = cq.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    e.set_compute_pipeline_state(&ps);
    for (i, b) in [&qb, &sbb, &xb, &yb].into_iter().enumerate() {
        e.set_buffer(i as u64, Some(b), 0);
    }
    // production dispatch: 640 threadgroups x 256 threads
    e.dispatch_thread_groups(MTLSize::new(640, 1, 1), MTLSize::new(256, 1, 1));
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let y = read_f32(&yb, v);
    for row in 0..v {
        let mut acc = 0f64;
        for k in 0..d {
            let g = row * ng + k / gs;
            let wv = q[row * d + k] as f64 * f(sc[g]) as f64 + f(bi[g]) as f64;
            acc += wv * x[k] as f64;
        }
        let tol = 2e-5 * d as f64 * 0.3 + 1e-5 * acc.abs();
        assert!(
            (y[row] as f64 - acc).abs() <= tol,
            "row {row}: gpu {} vs fp64 ref {acc} (tol {tol})",
            y[row]
        );
    }
}

#[test]
fn recipe_b_geometry_selects_the_dense_lm_head() {
    use crate::run::{pick_lm_head, LmPick};
    // Recipe B `[248320, 2048]` affine-8: a greedy head exists (MTP drafts / verify), also under `Q38_LMH=frt1`
    assert_eq!(
        pick_lm_head(2048, 248_320, false, false, None),
        LmPick::Dense
    );
    assert_eq!(
        pick_lm_head(2048, 248_320, false, false, Some("frt1")),
        LmPick::Dense
    );
    // explicit dense-inline and Wave 6B LM argmax without an STQ head keep the inline path
    assert_eq!(
        pick_lm_head(2048, 248_320, false, false, Some("dense")),
        LmPick::Inline
    );
    assert_eq!(
        pick_lm_head(2048, 248_320, false, true, None),
        LmPick::Inline
    );
    // unchanged legacy selection
    assert_eq!(pick_lm_head(2560, 248_320, false, false, None), LmPick::L38);
    assert_eq!(
        pick_lm_head(2560, 248_320, false, false, Some("frt1")),
        LmPick::Frt1
    );
    assert_eq!(pick_lm_head(2048, 248_320, true, true, None), LmPick::Stq);
}

/// Recipe B dense affine-8 g64 `lm_head` through [`crate::lmf1::Lm::Dense`] (production `k_lm` + `k_argmax` text):
/// two MTP draft slots (`encode_draft`) and a 3-token verify (`encode_m`) are non-empty and equal the FP64 argmax.
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn recipe_b_dense_lm_head_mtp_drafts_match_fp64_argmax() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    // d = Recipe B width; vocab not a multiple of the 640 x 8-row grid (ragged tail row is a planted winner)
    let (d, v, gs, mt) = (2048usize, 65_537usize, 64usize, 3usize);
    let o1 = AOpts {
        rows: super::msl::gemv_r(),
        gs,
        gather: None,
    };
    let src = String::from("#include <metal_stdlib>\nusing namespace metal;\n")
        + &bodies_source(&[Aff::A8], &[d], &[1], &o1)
        + &super::msl::w_plain("k_lm", &body_name(Aff::A8, d, 1, &o1), v)
        + crate::ple::K_ARGMAX_MSL;
    let l = lib(&dev, &src);
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&l.get_function(n, None).unwrap())
            .unwrap()
    };
    let mut r = Lcg(0x5eed_0003);
    let x: Vec<f32> = (0..mt * d).map(|_| r.next()).collect();
    let mut q: Vec<u8> = (0..v * d)
        .map(|_| ((r.next() + 1.0) * 127.9) as u8)
        .collect();
    // planted winners (row aligned with the token's activation signs), incl. row 0 and the ragged last row
    let planted = [v - 1, 0, 31_337];
    for (t, &row) in planted.iter().enumerate() {
        for k in 0..d {
            q[row * d + k] = if x[t * d + k] > 0.0 { 255 } else { 0 };
        }
    }
    let ng = d / gs;
    let (sc, bi): (Vec<u16>, Vec<u16>) = (0..v * ng)
        .map(|_| {
            (
                bf16(0.002 + 0.001 * r.next()),
                bf16(-0.25 + 0.05 * r.next()),
            )
        })
        .unzip();
    let sb: Vec<u32> = sc
        .iter()
        .zip(&bi)
        .map(|(&s, &b)| s as u32 | (b as u32) << 16)
        .collect();
    let head = crate::lmf1::DenseLmHead::new(
        &dev,
        pso("k_lm"),
        pso("k_argmax"),
        buf(&dev, &q),
        buf(&dev, &sb),
        d,
        v,
    );
    let lm = crate::lmf1::Lm::Dense(head);
    let (xb, sp) = (buf(&dev, &x), buf(&dev, &[u32::MAX; 16]));
    let row_off = |t: usize| (4 * d * t) as u64;
    let cq = dev.new_command_queue();
    let cb = cq.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    // MTP draft chain slots d1 = sp[8], d2 = sp[9] (M = 1 draft head), then the 3-token verify -> sp[0..3]
    lm.encode_draft(e, &xb, row_off(0), &sp, 4 * 8);
    lm.encode_draft(e, &xb, row_off(1), &sp, 4 * 9);
    lm.encode_m(
        e,
        &xb,
        &[row_off(0), row_off(1), row_off(2)],
        &sp,
        &[0, 4, 8],
    );
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let got: Vec<u32> =
        unsafe { std::slice::from_raw_parts(sp.contents() as *const u32, 16).to_vec() };
    let fp64_argmax = |t: usize| {
        let (mut best, mut bi_) = (f64::NEG_INFINITY, usize::MAX);
        for row in 0..v {
            let mut acc = 0f64;
            for k in 0..d {
                let g = row * ng + k / gs;
                acc += (q[row * d + k] as f64 * f(sc[g]) as f64 + f(bi[g]) as f64)
                    * x[t * d + k] as f64;
            }
            if acc > best {
                (best, bi_) = (acc, row);
            }
        }
        bi_ as u32
    };
    let want: Vec<u32> = (0..mt).map(fp64_argmax).collect();
    assert_eq!(
        want,
        planted.iter().map(|&p| p as u32).collect::<Vec<_>>(),
        "fixture: planted rows must be the FP64 argmax"
    );
    let drafts = [got[8], got[9]];
    assert!(
        drafts.iter().all(|&t| (t as usize) < v),
        "empty / sentinel MTP drafts {drafts:?}"
    );
    assert_eq!(drafts, [want[0], want[1]], "MTP drafts vs FP64 argmax");
    assert_eq!(&got[..3], &want[..], "verify tokens vs FP64 argmax");
}

fn hc_w(hc_lr: usize, h: usize, bits: usize, fr: bool, cm: bool) -> super::HcW {
    let m = |n, k| super::M {
        q: 0,
        sb: 0,
        n,
        k,
        bits,
        gs: 64,
        sg: 0,
        fr,
    };
    super::HcW {
        down: m(hc_lr, h),
        up: m(h, hc_lr),
        norm: 0,
        inj: 0,
        cm,
    }
}

/// Every HC2 kernel multiplies by the stored gamma without `NORM_OFF`; zero-centred checkpoints never select one.
#[test]
fn zero_centred_never_selects_an_unoffset_hc2_kernel() {
    use super::enc_hc::hc2_variant;
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    let (hc_lr, h) = (cfg.hc_lr, cfg.h());
    // the fused HC2 norm reads `bff(wn[..])` with no offset (why the gate exists)
    let hc2 = crate::hc2::msl_for(cfg.d, hc_lr, cfg.eps);
    assert!(hc2.contains("* bff(wn[base + i])") && !hc2.contains("NORM_OFF"));
    // legacy plus-one: FRT f3 / f4 overlays and chunk-major a8 keep HC2
    assert_eq!(
        hc2_variant(&hc_w(hc_lr, h, 3, true, false), hc_lr, h, false),
        Some("f3")
    );
    assert_eq!(
        hc2_variant(&hc_w(hc_lr, h, 4, true, false), hc_lr, h, false),
        Some("f4")
    );
    assert_eq!(
        hc2_variant(&hc_w(hc_lr, h, 8, false, true), hc_lr, h, false),
        Some("a8")
    );
    // zero-centred: FRT overlays, affine-8 (not chunk-major), and raw BF16 HC all take the generic `1 + w` path
    for (bits, fr) in [(3, true), (4, true), (8, false), (16, false)] {
        assert_eq!(
            hc2_variant(&hc_w(hc_lr, h, bits, fr, false), hc_lr, h, true),
            None,
            "bits={bits} fr={fr}"
        );
    }
    // chunk-major HC2 weights under zero-centred norms are a load bug, never silently run
    let cm =
        std::panic::catch_unwind(|| hc2_variant(&hc_w(hc_lr, h, 8, false, true), hc_lr, h, true));
    assert!(cm.is_err());
}

/// Compile the full production `main.metal` library with `norm_zero_centred = true` on Apple Metal GPU
/// so every zero-centred shader path (HC, attn, QSA, MTP, fuse, PLE) is compiler-verified with `-fno-fast-math`.
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn zero_centred_main_library_compiles_on_metal_gpu() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let zc_src = crate::model_cfg::with_test_norm_zero_centred(true, super::library_src);
    assert!(
        zc_src.contains("constant constexpr float NORM_OFF = 1.0f;"),
        "zero-centred main.metal missing NORM_OFF = 1.0f prelude"
    );
    assert!(
        zc_src.matches("+ NORM_OFF)").count() >= 10,
        "expected >= 10 plus-one RMSNorm gamma sites in zero-centred main.metal, found {}",
        zc_src.matches("+ NORM_OFF)").count()
    );
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&zc_src, &opts)
        .unwrap_or_else(|e| panic!("zero-centred main.metal compile failed: {e}"));
    for k in ["k_hc_norm", "k_ple", "k_ix_post", "k_mtp_in"] {
        assert!(
            lib.get_function(k, None).is_ok(),
            "zero-centred main.metal missing kernel {k}"
        );
    }
}

#[test]
fn hc_generic_chunk_caps_k_sliced_widths() {
    use super::enc_hc::hc_generic_chunk;
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    let (hc_lr, h) = (cfg.hc_lr, cfg.h());
    let no_extra = |_: &str| false;

    // Raw BF16 runs any mt in one pass.
    let bf16_hc = hc_w(hc_lr, h, 16, false, false);
    assert_eq!(hc_generic_chunk(&bf16_hc, 34, no_extra), 34);
    assert_eq!(hc_generic_chunk(&bf16_hc, 256, no_extra), 256);

    // Affine-8 generic HC (Recipe B MTP): single pass up to MMAX, chunked to MMAX above unless compiled (bgen).
    let a8_hc = hc_w(hc_lr, h, 8, false, false);
    assert_eq!(hc_generic_chunk(&a8_hc, 0, no_extra), 1);
    assert_eq!(hc_generic_chunk(&a8_hc, 1, no_extra), 1);
    assert_eq!(hc_generic_chunk(&a8_hc, super::MMAX, no_extra), super::MMAX);
    assert_eq!(hc_generic_chunk(&a8_hc, 7, no_extra), super::MMAX);
    assert_eq!(hc_generic_chunk(&a8_hc, 34, no_extra), super::MMAX);
    assert_eq!(hc_generic_chunk(&a8_hc, 256, no_extra), super::MMAX);
    assert_eq!(
        hc_generic_chunk(&a8_hc, 8, |k| k == "k_hcdown_m8" || k == "k_hcup_m8"),
        8
    );

    // Affine-4 caps at 2; FRT caps at MMAX; mixed BF16 + affine-8 caps at MMAX.
    let a4_hc = hc_w(hc_lr, h, 4, false, false);
    assert_eq!(hc_generic_chunk(&a4_hc, 7, no_extra), 2);
    let frt_hc = hc_w(hc_lr, h, 3, true, false);
    assert_eq!(hc_generic_chunk(&frt_hc, 15, no_extra), super::MMAX);
    let mut mixed = hc_w(hc_lr, h, 16, false, false);
    mixed.down.bits = 8;
    assert_eq!(hc_generic_chunk(&mixed, 34, no_extra), super::MMAX);
}

/// Real Metal GPU regression for Recipe B MTP prefill (`mt > MMAX` on generic zero-centred affine-8 HC):
/// verifies fused (`inj=true`, `mt=19` -> 6+6+6+1 and `mt=34` -> 5*6+4) and unfused (`inj=false`, `mt=15` -> 6+6+3)
/// chunked `Enc::hc` match per-token `mt=1` execution across every output row.
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn hc_generic_chunked_prefill_matches_per_token_on_metal_gpu() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let cfg = crate::model_cfg::global_cfg();
    let (d, h, hc_lr, hc_nsl) = (cfg.d, cfg.h(), cfg.hc_lr, cfg.hc_nsl());
    let kern = crate::model_cfg::with_test_norm_zero_centred(true, || super::Kern::new(&dev));
    let max_mt = 34usize;
    let w6cfg = crate::wave2::Wave6aCfg {
        bmax_raw: Some(max_mt),
        ..crate::wave2::WAVE6A_OFF
    };
    let scr = super::Scr::with_wave2_w6(&dev, crate::wave2::WAVE2_OFF, w6cfg);

    // Pack valid affine-8 (gs=64) K-sliced `down` [hc_nsl][hc_lr][1024], plain `up` [h][hc_lr], BF16 `norm` & `inj`.
    let mut rng = Lcg(0xfeed_c0de_1234);
    let mut arena = super::Arena::new(&dev, 16 * 1024 * 1024);
    let fill_q = |a: &mut super::Arena, len: usize, rng: &mut Lcg| -> u64 {
        let (off, s) = a.alloc(len);
        for b in s.iter_mut() {
            *b = ((rng.next() * 127.0) as i32 + 128).clamp(0, 255) as u8;
        }
        off
    };
    let fill_sb = |a: &mut super::Arena, ng: usize, rng: &mut Lcg| -> u64 {
        let (off, s) = a.alloc(ng * 4);
        for g in 0..ng {
            let sc = bf16(0.01 + 0.005 * rng.next().abs());
            let bi = bf16(-1.28 + 0.1 * rng.next());
            let packed = (sc as u32) | ((bi as u32) << 16);
            s[4 * g..4 * g + 4].copy_from_slice(&packed.to_le_bytes());
        }
        off
    };
    let fill_bf16 = |a: &mut super::Arena, len: usize, scale: f32, rng: &mut Lcg| -> u64 {
        let (off, s) = a.alloc(len * 2);
        for i in 0..len {
            let v = bf16(rng.next() * scale).to_le_bytes();
            s[2 * i..2 * i + 2].copy_from_slice(&v);
        }
        off
    };
    let down_q = fill_q(&mut arena, hc_nsl * hc_lr * 1024, &mut rng);
    let down_sb = fill_sb(&mut arena, hc_nsl * hc_lr * (1024 / 64), &mut rng);
    let up_q = fill_q(&mut arena, h * hc_lr, &mut rng);
    let up_sb = fill_sb(&mut arena, h * (hc_lr / 64), &mut rng);
    let norm_off = fill_bf16(&mut arena, h, 0.05, &mut rng);
    let inj_off = fill_bf16(&mut arena, cfg.hc * h, 0.05, &mut rng);
    let abuf = arena.into_buf();

    let hcw = super::HcW {
        down: super::M {
            q: down_q,
            sb: down_sb,
            n: hc_lr,
            k: 1024,
            bits: 8,
            gs: 64,
            sg: 0,
            fr: false,
        },
        up: super::M {
            q: up_q,
            sb: up_sb,
            n: h,
            k: hc_lr,
            bits: 8,
            gs: 64,
            sg: 0,
            fr: false,
        },
        norm: norm_off,
        inj: inj_off,
        cm: false,
    };

    let h_in: Vec<f32> = (0..max_mt * h).map(|_| rng.next() * 1.5).collect();
    let q = dev.new_command_queue();
    let run_hc = |mt: usize, inj: bool, src_rows: &[f32]| -> (Vec<f32>, Vec<f32>) {
        unsafe {
            std::ptr::copy_nonoverlapping(src_rows.as_ptr(), scr.h.contents() as *mut f32, mt * h);
            std::slice::from_raw_parts_mut(scr.mixed.contents() as *mut f32, mt * d).fill(f32::NAN);
            std::slice::from_raw_parts_mut(scr.inj.contents() as *mut f32, mt * cfg.hc)
                .fill(f32::NAN);
        }
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let en = super::Enc::new(e, &kern);
        en.hc(&scr, &abuf, &hcw, inj, mt);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        (
            read_f32(&scr.mixed, mt * d),
            read_f32(&scr.inj, mt * cfg.hc),
        )
    };

    // Reference: per-token mt = 1 for both fused (inj=true) and unfused mixer (inj=false).
    for (inj, widths) in [(true, vec![19usize, max_mt]), (false, vec![15usize])] {
        let mut ref_mixed = Vec::with_capacity(max_mt * d);
        let mut ref_inj = Vec::with_capacity(max_mt * cfg.hc);
        let max_w = *widths.iter().max().unwrap();
        for t in 0..max_w {
            let (m1, i1) = run_hc(1, inj, &h_in[t * h..(t + 1) * h]);
            ref_mixed.extend_from_slice(&m1);
            ref_inj.extend_from_slice(&i1);
        }
        for mt in widths {
            let (got_m, got_i) = run_hc(mt, inj, &h_in[..mt * h]);
            let max_dm = got_m
                .iter()
                .zip(&ref_mixed[..mt * d])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                got_m.iter().all(|v| v.is_finite()) && max_dm <= 1e-5,
                "inj={inj} mt={mt}: mixed max diff {max_dm}"
            );
            if inj {
                let max_di = got_i
                    .iter()
                    .zip(&ref_inj[..mt * cfg.hc])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    got_i.iter().all(|v| v.is_finite()) && max_di <= 1e-5,
                    "inj={inj} mt={mt}: inj max diff {max_di}"
                );
            }
        }
    }
}

/// The legacy expert partials (`fp`) hold verify / batch rows only: a wide prefill chunk must not grow them.
#[test]
#[ignore = "requires Apple Silicon Metal GPU"]
fn legacy_expert_partials_ignore_prefill_rows_on_metal_gpu() {
    let Some(dev) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let _pin = crate::prefill::PrefillMGuard::pin(1024);
    let w6cfg = crate::wave2::Wave6aCfg {
        bmax_raw: Some(0),
        ..crate::wave2::WAVE6A_OFF
    };
    let scr = super::Scr::with_wave2_w6(&dev, crate::wave2::WAVE2_OFF, w6cfg);
    assert_eq!(scr.prefill_rows, 1024);
    let mix = 4 * crate::model_cfg::global_cfg().mix_proj_max();
    let want = mix.max(super::MMAX * crate::moe_bpu::EGU_PART);
    assert_eq!(scr.fp.length(), 4 * want as u64);
}
