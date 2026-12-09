//! Live GPU tests (ignored) of the Wave 6L-2 QSA decode kernels (`k_qsa_qprep_w6h` + `k_attn_step_qsa_gsk_w6h` +
//! `k_qsa_gsk_comb_w6h`) vs the baseline `k_attn_step_qsa_gsk` + `k_qsa_gsk_comb` on 35B and 125B shapes.
//! - Parity: `< 1e-4` max rel at `M = 6`, 0-ULP per token across `M = 1..=6`, dense and sparse positions, for the
//!   main (process KV format, BF16 by default), `_kb` (BF16) and an INT8 (`kv_defs_q(8)`) copy of the KV kernels.
//! - Masked sentinel: `M = 6`, `ctl[3] = 1`, `bt = w6h_qsa_bt(6, 0, true)` through `k_qsa_kvput` + qprep + gsk + comb
//!   leaves every KV row, q row, split partial and output of tokens `1..6` untouched; token 0 is 0-ULP to `M = 1`.
//! - Microbench: per-step GPU us of both chains (and model-specific gsk shape variants) at the model budget
//!   `topk = 512`, KV in a rotating 640 MiB pool. env: `Q38_W6L2_ARCH` (`35b` | `125b`), `Q38_W6L2_REPS` (default
//!   24), `Q38_W6L2_QSA_VARS` (see [`bench_vars`]).
use crate::model_cfg::ModelCfg;
use crate::qsa::wave3_msl::{
    quiet_kv_put, w6h_gsk_shape, wave3_library_src, wave3_w6h_gsk_variant, wave3_w6h_src, W6hGsk,
    W6hQ,
};
use crate::qsa::{attn_pf_qsa_g_for, wave3};
use metal::*;

fn mk_buf<T>(dev: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data);
    let b = dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, bytes)
    };
    b
}

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
}

/// f32 -> IEEE half bits (normal range only; test scales/biases are `|x| in [1e-2, 2]`).
fn f16_bits(x: f32) -> [u8; 2] {
    let u = x.to_bits();
    let e = ((u >> 23) & 0xFF) as i32 - 127 + 15;
    assert!((1..31).contains(&e), "f16_bits: {x} out of normal range");
    (((u >> 16) & 0x8000) as u16 | ((e as u16) << 10) | ((u >> 13) & 0x3FF) as u16).to_le_bytes()
}

fn kernel_text(src: &str, name: &str) -> String {
    let a = src.find(&format!("kernel void {name}(")).unwrap();
    let b = src[a + 12..]
        .find("\nkernel void ")
        .map_or(src.len(), |j| a + 12 + j);
    src[a..b].to_string()
}

/// Copy of kernels with every kernel name suffixed `sfx` (optionally on INT8 KV: `kv_defs_q(8)`, identifiers renamed).
fn suffixed(src: &str, sfx: &str, q8: bool) -> String {
    let mut s = src.to_string();
    if q8 {
        s = quiet_kv_put(&crate::attn::kv_defs_q(8)) + &s;
        for (a, b) in [
            ("KVT", "KV8T"),
            ("KRS", "KRS8"),
            ("KCB", "KCB8"),
            ("kv_put(", "kv_put_8("),
            ("kv_ld8(", "kv_ld8_8("),
        ] {
            s = s.replace(a, b);
        }
    }
    let mut o = String::new();
    let mut rest = s.as_str();
    while let Some(i) = rest.find("kernel void ") {
        let j = i + 12 + rest[i + 12..].find('(').unwrap();
        o += &rest[..j];
        o += sfx;
        rest = &rest[j..];
    }
    o + rest
}

/// Model-specific default gsk bench shapes for GQA group `g` (every `hs` divides `g`).
fn default_vars(g: usize) -> &'static str {
    match g {
        8 => "4:1:4:r:0,4:1:2:t:0,4:1:2:t:32,8:2:1:t:32,8:2:2:t:32,8:4:1:t:32,8:2:2:r:32,4:2:2:t:32,8:2:1:t:64",
        6 => "6:3:1:t:32,6:3:2:t:32,6:1:2:t:32,6:2:1:t:32,4:2:2:t:32,8:2:1:t:32,6:6:1:r:32,6:3:1:t:64,4:1:4:r:0",
        _ => "4:1:4:r:0,4:1:2:t:32,8:2:1:t:32,8:4:1:t:32,4:2:2:t:32,8:2:2:r:32,4:4:1:t:32,8:2:1:t:64",
    }
}

/// Bench shapes for GQA group `g` from `Q38_W6L2_QSA_VARS` (default [`default_vars`]): `nsg:hs:burst:q:cap,..`, `q`
/// in `r` FP32 regs | `h` half4 regs | `t` TGSM. Every shape passes [`W6hGsk::validate`] before any MSL compiles.
fn bench_vars(g: usize) -> Vec<W6hGsk> {
    let spec = std::env::var("Q38_W6L2_QSA_VARS").unwrap_or_else(|_| default_vars(g).into());
    parse_vars(&spec, g)
}

fn parse_vars(spec: &str, g: usize) -> Vec<W6hGsk> {
    spec.split(',')
        .map(|v| {
            let f: Vec<&str> = v.split(':').collect();
            assert_eq!(
                f.len(),
                5,
                "Q38_W6L2_QSA_VARS entry {v:?}: want nsg:hs:burst:q:cap"
            );
            let q = match f[3] {
                "r" => W6hQ::QReg,
                "h" => W6hQ::QHalf,
                "t" => W6hQ::QTgsm,
                x => panic!("Q38_W6L2_QSA_VARS entry {v:?}: bad q mode {x} (r | h | t)"),
            };
            let n = |k: usize| {
                f[k].parse::<usize>()
                    .unwrap_or_else(|e| panic!("Q38_W6L2_QSA_VARS entry {v:?} field {k}: {e}"))
            };
            let s = W6hGsk {
                nsg: n(0),
                hs: n(1),
                burst: n(2),
                q,
                cap: n(4),
            };
            s.validate(g)
                .unwrap_or_else(|e| panic!("Q38_W6L2_QSA_VARS entry {v:?}: {e}"));
            s
        })
        .collect()
}

/// Minor 8 gate (CPU): every model's default bench list validates for its own `G` (35B `G = 8`, 125B `G = 6`), and
/// shapes the emitter cannot build (`hs = 4` on `G = 6`, a wrong field count, a bad q mode) fail before compiling.
#[test]
fn wave6l2_qsa_bench_vars_validated_per_model_g() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let g = attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
        let v = parse_vars(default_vars(g), g);
        assert!(v.iter().all(|s| g % s.hs == 0 && s.validate(g).is_ok()));
    }
    for g in [4usize, 6, 8] {
        assert!(!parse_vars(default_vars(g), g).is_empty());
    }
    assert_eq!(
        attn_pf_qsa_g_for(
            ModelCfg::qwen38_125b().qsa_qh,
            ModelCfg::qwen38_125b().qsa_kvh
        ),
        6
    );
    for bad in [
        "8:4:1:t:32",
        "4:2:2:t",
        "4:2:2:x:32",
        "5:1:1:r:0",
        "4:2:3:r:0",
        "4:2:1:r:65",
    ] {
        let r = std::panic::catch_unwind(|| parse_vars(bad, 6));
        assert!(r.is_err(), "{bad} must be rejected for G = 6");
    }
}

struct Lib {
    lib: Library,
    dev: Device,
    cache: std::cell::RefCell<std::collections::HashMap<String, ComputePipelineState>>,
}

impl Lib {
    fn new(dev: &Device, cfg: &ModelCfg, topk: usize, vars: &[W6hGsk]) -> Self {
        let base = wave3_library_src(cfg, topk, true);
        let w6h = wave3_w6h_src(cfg, topk, true);
        let gb = kernel_text(&base, "k_attn_step_qsa_gsk");
        let gw = kernel_text(&w6h, "k_attn_step_qsa_gsk_w6h");
        let g = attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
        let kvput = kernel_text(&crate::qsa::attn_kernel_qsa_g_for_list(&[g]), "k_qsa_kvput");
        let mut extra = kvput + &suffixed(&(gb + &gw), "_q8", true);
        for (i, v) in vars.iter().enumerate() {
            extra += &wave3_w6h_gsk_variant(cfg, topk, &format!("k_gsk_v{i}"), *v);
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&(base + &w6h + &extra), &opts)
            .expect("compile wave3 + w6h");
        Lib {
            lib,
            dev: dev.clone(),
            cache: Default::default(),
        }
    }
    fn ps(&self, n: &str) -> ComputePipelineState {
        let mut c = self.cache.borrow_mut();
        c.entry(n.to_string())
            .or_insert_with(|| {
                let f = self
                    .lib
                    .get_function(n, None)
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
                self.dev
                    .new_compute_pipeline_state_with_function(&f)
                    .unwrap()
            })
            .clone()
    }
}

/// One attention step's buffers: `[proj, qn, kn, kc, vc, og, ctl]` (+ offsets), `sel`, `part`, the stage `bt`, and
/// whether the W6H chain starts with `k_qsa_kvput` (production order of `w6h_qsa_decode`).
struct Step<'a> {
    b: [(&'a Buffer, u64); 7],
    sel: &'a Buffer,
    part: &'a Buffer,
    tb: [u32; 4],
    kvput: bool,
}

/// Encodes baseline (`w6 = None`) or W6H (`w6 = Some((gsk name, threads))`) attention for `m` tokens at `pos0..`;
/// `fmt` is the KV kernel suffix (`""`, `_kb`, `_q8`); `only = Some(k)` encodes step `k` of the chain alone.
#[allow(clippy::too_many_arguments)]
fn encode(
    e: &ComputeCommandEncoderRef,
    ps: &dyn Fn(&str) -> ComputePipelineState,
    cfg: &ModelCfg,
    topk: usize,
    w6: Option<(&str, W6hGsk)>,
    fmt: &str,
    m: usize,
    pos0: usize,
    st: &Step,
    only: Option<usize>,
) {
    let (nq, g) = (cfg.qsa_qh, attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh));
    let tb = st.tb;
    let cap = if let Some((_, v)) = w6 {
        wave3::w6h_qsa_split_cap(v.cap)
    } else {
        wave3::qsa_decode_split_cap(nq, g, wave3::W3_MAX_SPLITS)
    };
    let sp = wave3::qsa_decode_grid_splits(cap, topk, (0..m).map(|t| pos0 + t)) as u64;
    let mut steps = vec![];
    if let Some((gn, v)) = w6 {
        let thr = 32 * v.nsg as u64;
        if st.kvput {
            steps.push((
                "k_qsa_kvput".to_string(),
                MTLSize::new(cfg.qsa_kvh as u64, m as u64, 1),
                256,
            ));
        }
        steps.push((
            "k_qsa_qprep_w6h".to_string(),
            MTLSize::new(m as u64, nq as u64, 1),
            256,
        ));
        steps.push((
            format!("{gn}{fmt}"),
            MTLSize::new(m as u64, (nq / g) as u64, sp),
            thr,
        ));
    } else {
        steps.push((
            format!("k_attn_step_qsa_gsk{fmt}"),
            MTLSize::new((nq / g) as u64, sp, m as u64),
            256,
        ));
    }
    let nsteps = steps.len();
    for (k, (kn, grid, thr)) in steps.iter().enumerate() {
        if only.is_some_and(|o| o != k) {
            continue;
        }
        e.set_compute_pipeline_state(&ps(kn));
        for (i, (b, o)) in st.b.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(7, 16, tb.as_ptr() as *const _);
        e.set_buffer(8, Some(st.sel), 0);
        e.set_buffer(9, Some(st.part), 0);
        e.dispatch_thread_groups(*grid, MTLSize::new(*thr, 1, 1));
    }
    if only.is_some_and(|o| o != nsteps) {
        return;
    }
    e.set_compute_pipeline_state(&ps(if w6.is_some() {
        "k_qsa_gsk_comb_w6h"
    } else {
        "k_qsa_gsk_comb"
    }));
    for (i, (b, o)) in [st.b[0], (st.part, 0), st.b[5], st.b[6]].iter().enumerate() {
        e.set_buffer(i as u64, Some(b), *o);
    }
    e.set_bytes(4, 16, tb.as_ptr() as *const _);
    let grid = if w6.is_some() {
        MTLSize::new(m as u64, nq as u64, 1)
    } else {
        MTLSize::new(nq as u64, m as u64, 1)
    };
    e.dispatch_thread_groups(grid, MTLSize::new(256, 1, 1));
}

/// Random KV cache rows `[0, nrow)` of each head in the given format (`""`: process format, `_kb`: BF16, `_q8`: INT8).
fn kv_cache(dev: &Device, fmt: &str, nkv: usize, nrow: usize, seed: &mut u64) -> Buffer {
    let (tmax, hd) = (crate::eng::tmax(), 256usize);
    if fmt == "_q8" {
        let mut c = vec![0u8; nkv * tmax * 272];
        for kh in 0..nkv {
            for u in 0..nrow {
                let r = &mut c[(kh * tmax + u) * 272..(kh * tmax + u + 1) * 272];
                for e in r.iter_mut().take(256) {
                    *e = (rnd(seed) * 255.0 + 128.0) as u8;
                }
                for gi in 0..4 {
                    r[256 + 4 * gi..258 + 4 * gi].copy_from_slice(&f16_bits(0.01));
                    r[258 + 4 * gi..260 + 4 * gi]
                        .copy_from_slice(&f16_bits(-1.0 + 0.1 * rnd(seed)));
                }
            }
        }
        return mk_buf(dev, &c);
    }
    let bf = crate::eng::kv16() || fmt == "_kb";
    let mut c = vec![0f32; nkv * tmax * hd];
    for kh in 0..nkv {
        for e in c[kh * tmax * hd..(kh * tmax + nrow) * hd].iter_mut() {
            *e = rnd(seed) * 2.0;
        }
    }
    if bf {
        let h: Vec<u16> = c.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        mk_buf(dev, &h)
    } else {
        mk_buf(dev, &c)
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_qsa_gsk_w6h_parity_35b_and_125b() {
    const TOPK: usize = 64;
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let mm = crate::eng::MMAX;
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let (nq, nkv, hd) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd);
        let lib = Lib::new(&dev, &cfg, TOPK, &[]);
        let ps = |n: &str| lib.ps(n);
        let mut seed = 0x6C2D_0003u64 ^ nq as u64;
        let proj: Vec<f32> = (0..mm * cfg.qsa_astr())
            .map(|_| rnd(&mut seed) * 4.0)
            .collect();
        let qn: Vec<u16> = (0..hd)
            .map(|_| ((1.0f32 + 0.2 * rnd(&mut seed)).to_bits() >> 16) as u16)
            .collect();
        let (b_proj, b_qn) = (mk_buf(&dev, &proj), mk_buf(&dev, &qn));
        let part = dev.new_buffer(
            wave3::w6h_qsa_split_bytes(nq, hd, mm) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let g = attn_pf_qsa_g_for(nq, nkv);
        let (cap_b, cap_w) = (
            wave3::qsa_decode_split_cap(nq, g, wave3::W3_MAX_SPLITS),
            wave3::w6h_qsa_split_cap(0),
        );
        assert!(wave3::w6h_qsa_split_bytes(nq, hd, mm) >= 4 * mm * nq * cap_b * (hd + 2));
        for (pos0, fmt) in [
            (150usize, ""),
            (3000, ""),
            (150, "_kb"),
            (3000, "_kb"),
            (150, "_q8"),
            (3000, "_q8"),
        ] {
            let (kc, vc) = (
                kv_cache(&dev, fmt, nkv, pos0 + mm + 1, &mut seed),
                kv_cache(&dev, fmt, nkv, pos0 + mm + 1, &mut seed),
            );
            let qc = (pos0 + 1) / 4;
            let sel: Vec<u32> = (0..mm * TOPK)
                .map(|i| ((i * 7919 + 13) % qc.max(1)) as u32)
                .collect();
            let (b_sel, b_ctl) = (
                mk_buf(&dev, &sel),
                mk_buf(&dev, &[pos0 as u32, 0, 0, 0, 0, 0, 0, 0]),
            );
            let run = |w6: bool, m: usize| -> Vec<u32> {
                let og = dev.new_buffer(
                    (4 * m * nq * hd) as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                let st = Step {
                    b: [
                        (&b_proj, 0),
                        (&b_qn, 0),
                        (&b_qn, 0),
                        (&kc, 0),
                        (&vc, 0),
                        (&og, 0),
                        (&b_ctl, 0),
                    ],
                    sel: &b_sel,
                    part: &part,
                    tb: wave3::w6h_qsa_bt(m, 0, false),
                    kvput: false,
                };
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                encode(
                    e,
                    &ps,
                    &cfg,
                    TOPK,
                    w6.then_some(("k_attn_step_qsa_gsk_w6h", w6h_gsk_shape(g))),
                    fmt,
                    m,
                    pos0,
                    &st,
                    None,
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                // Un-slice `nsl(t, k, M)` into token-major `[M][NQ HD]` bits.
                let raw =
                    unsafe { std::slice::from_raw_parts(og.contents() as *const u32, m * nq * hd) };
                (0..m)
                    .flat_map(|t| {
                        (0..nq * hd).map(move |k| raw[(k / 1024) * m * 1024 + t * 1024 + k % 1024])
                    })
                    .collect()
            };
            let (b6, w6) = (run(false, mm), run(true, mm));
            let (mut err, mut mag) = (0f32, 0f32);
            for (a, b) in b6.iter().zip(&w6) {
                let (a, b) = (f32::from_bits(*a), f32::from_bits(*b));
                assert!(
                    a.is_finite() && b.is_finite(),
                    "non-finite attention output"
                );
                err = err.max((a - b).abs());
                mag = mag.max(a.abs());
            }
            let rel = err / mag;
            let tag = format!("{} pos0={pos0} kv{fmt}", cfg.model_type);
            assert!(
                mag > 1e-3 && rel < 1e-4,
                "{tag}: w6h vs baseline rel={rel:.3e}"
            );
            for m in 1..mm {
                assert!(
                    run(true, m)[..] == w6[..m * nq * hd],
                    "{tag}: w6h M={m} != M=6 (0-ULP)"
                );
            }
            eprintln!("W6L2 GPU QSA {tag}: rel={rel:.2e} vs baseline gsk, 0-ULP M=1..5 == M=6 (S_cap {cap_b} -> {cap_w})");
        }
    }
}

fn bytes(b: &Buffer) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const u8, b.length() as usize) }.to_vec()
}

/// Major 5 gate: a masked W6H QSA step (`M = 6`, `ctl[3] = 1`, `bt = w6h_qsa_bt(6, 0, true)`) in production order
/// (`k_qsa_kvput` -> qprep -> gsk -> comb) writes only token 0: the K / V caches and the split scratch (q rows +
/// partials) are byte-equal to the unmasked `M = 1` step (so the rows at `pos0 + 1..6` keep their sentinels),
/// `og` of tokens `1..6` keeps its sentinel and token 0 of `og` is 0-ULP to `M = 1`. Negative control: the old
/// `mask_lo` floor `bt.w = 3` writes token 1's KV row, so the byte compare can see a leaked write.
#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_qsa_w6h_masked_sentinel_35b_and_125b() {
    const TOPK: usize = 64;
    const SB: u8 = 0xA5;
    assert_eq!(
        crate::eng::kv_q(),
        0,
        "masked sentinel test needs the BF16 / F32 process KV (unset Q38_KV_Q)"
    );
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let (mm, tmax) = (crate::eng::MMAX, crate::eng::tmax());
    let row = 256 * if crate::eng::kv16() { 2 } else { 4 };
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let (nq, nkv, hd) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd);
        let g = attn_pf_qsa_g_for(nq, nkv);
        let lib = Lib::new(&dev, &cfg, TOPK, &[]);
        let ps = |n: &str| lib.ps(n);
        let mut seed = 0x6C2D_0005u64 ^ nq as u64;
        let proj: Vec<f32> = (0..mm * cfg.qsa_astr())
            .map(|_| rnd(&mut seed) * 4.0)
            .collect();
        let nw = |s: &mut u64| -> Vec<u16> {
            (0..hd)
                .map(|_| ((1.0f32 + 0.2 * rnd(s)).to_bits() >> 16) as u16)
                .collect()
        };
        let (b_proj, b_qn, b_kn) = (
            mk_buf(&dev, &proj),
            mk_buf(&dev, &nw(&mut seed)),
            mk_buf(&dev, &nw(&mut seed)),
        );
        let pbytes = wave3::w6h_qsa_split_bytes(nq, hd, mm);
        for pos0 in [150usize, 3000] {
            let kv0: Vec<Vec<u8>> = (0..2)
                .map(|_| {
                    let mut v = bytes(&kv_cache(&dev, "", nkv, pos0, &mut seed));
                    for kh in 0..nkv {
                        v[(kh * tmax + pos0) * row..(kh * tmax + pos0 + mm) * row].fill(SB);
                    }
                    v
                })
                .collect();
            let qc = (pos0 + 1) / 4;
            let sel: Vec<u32> = (0..mm * TOPK)
                .map(|i| ((i * 7919 + 13) % qc.max(1)) as u32)
                .collect();
            let b_sel = mk_buf(&dev, &sel);
            // One W6H step from fresh copies; returns `[kc, vc, part, og]` bytes.
            let go = |m: usize, ctl3: u32, tb: [u32; 4]| -> [Vec<u8>; 4] {
                let (kc, vc) = (mk_buf(&dev, &kv0[0]), mk_buf(&dev, &kv0[1]));
                let part = mk_buf(&dev, &vec![SB; pbytes]);
                let og = mk_buf(&dev, &vec![SB; 4 * m * nq * hd]);
                let ctl = mk_buf(&dev, &[pos0 as u32, 0, 0, ctl3, 0, 0, 0, 0]);
                let st = Step {
                    b: [
                        (&b_proj, 0),
                        (&b_qn, 0),
                        (&b_kn, 0),
                        (&kc, 0),
                        (&vc, 0),
                        (&og, 0),
                        (&ctl, 0),
                    ],
                    sel: &b_sel,
                    part: &part,
                    tb,
                    kvput: true,
                };
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                let w6 = Some(("k_attn_step_qsa_gsk_w6h", w6h_gsk_shape(g)));
                encode(e, &ps, &cfg, TOPK, w6, "", m, pos0, &st, None);
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                [bytes(&kc), bytes(&vc), bytes(&part), bytes(&og)]
            };
            // Token `t` of `og` under the `nsl(t, k, M)` slicing.
            let tok = |og: &[u8], m: usize, t: usize| -> Vec<u8> {
                (0..nq * hd)
                    .flat_map(|k| {
                        let o = 4 * ((k / 1024) * m * 1024 + t * 1024 + k % 1024);
                        og[o..o + 4].to_vec()
                    })
                    .collect()
            };
            let tag = format!("{} pos0={pos0}", cfg.model_type);
            let r1 = go(1, 0, wave3::w6h_qsa_bt(1, 0, false));
            let k0 = (pos0 * row, (pos0 + 1) * row);
            assert!(
                r1[0][k0.0..k0.1].iter().any(|&b| b != SB)
                    && r1[2][wave3::w6h_qsa_q_offset(nq, hd, mm, wave3::W6H_QSA_MAX_SPLITS) * 4..]
                        .iter()
                        .take(4 * nq * hd)
                        .any(|&b| b != SB),
                "{tag}: M=1 step wrote no KV row / q row (vacuous reference)"
            );
            let ms = go(mm, 1, wave3::w6h_qsa_bt(mm, 0, true));
            for (i, what) in ["k cache", "v cache", "split scratch"].iter().enumerate() {
                assert!(
                    ms[i] == r1[i],
                    "{tag}: masked M=6 ctl3=1 {what} != unmasked M=1 (inactive token wrote)"
                );
            }
            let t0 = tok(&ms[3], mm, 0);
            assert!(
                t0 == tok(&r1[3], 1, 0)
                    && t0
                        .chunks(4)
                        .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
                "{tag}: masked token 0 != M=1 (0-ULP) or non-finite"
            );
            for t in 1..mm {
                assert!(
                    tok(&ms[3], mm, t).iter().all(|&b| b == SB),
                    "{tag}: masked inactive token {t} wrote og"
                );
            }
            let neg = go(mm, 1, [0, mm as u32, 0, 3]);
            let k1 = ((pos0 + 1) * row, (pos0 + 2) * row);
            assert!(
                neg[0][k1.0..k1.1].iter().any(|&b| b != SB) && neg[0] != r1[0],
                "{tag}: negative control bt.w=3 did not write token 1 (sentinel check is blind)"
            );
            eprintln!("W6L2 GPU QSA masked {tag}: M=6 ctl3=1 writes only token 0 (KV + scratch byte-equal to M=1, og t0 0-ULP, t1..5 sentinel); bt.w=3 control leaks token 1");
        }
    }
}

fn gpu_us(cb: &CommandBufferRef) -> f64 {
    use metal::objc::{msg_send, sel, sel_impl};
    let (a, b): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
    (b - a) * 1e6
}

#[test]
#[ignore = "Metal GPU microbench; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_qsa_decode_microbench() {
    const TOPK: usize = 512;
    let cfg = match std::env::var("Q38_W6L2_ARCH").as_deref() {
        Ok("125b") => ModelCfg::qwen38_125b(),
        _ => ModelCfg::qwen4_35b(),
    };
    let reps: usize = std::env::var("Q38_W6L2_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let mm = crate::eng::MMAX;
    let (nq, nkv, hd, tmax) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, crate::eng::tmax());
    let g = attn_pf_qsa_g_for(nq, nkv);
    let vars = bench_vars(g);
    let lib = Lib::new(&dev, &cfg, TOPK, &vars);
    let ps = |n: &str| lib.ps(n);
    let vnames: Vec<String> = (0..vars.len()).map(|i| format!("k_gsk_v{i}")).collect();
    for (i, v) in vars.iter().enumerate() {
        let p = ps(&vnames[i]);
        eprintln!(
            "W6L2 QSA var v{i}={v:?} max_thr_per_tg={}",
            p.max_total_threads_per_threadgroup()
        );
    }
    let mut seed = 0x6C2D_B3u64;
    let proj: Vec<f32> = (0..mm * cfg.qsa_astr())
        .map(|_| rnd(&mut seed) * 4.0)
        .collect();
    let qn: Vec<u16> = (0..hd)
        .map(|_| ((1.0f32 + 0.2 * rnd(&mut seed)).to_bits() >> 16) as u16)
        .collect();
    let (b_proj, b_qn) = (mk_buf(&dev, &proj), mk_buf(&dev, &qn));
    let part = dev.new_buffer(
        wave3::w6h_qsa_split_bytes(nq, hd, mm) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let og = dev.new_buffer(
        (4 * mm * nq * hd) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let pool_bytes = 640usize << 20;
    let pool_v: Vec<u16> = (0..pool_bytes / 2)
        .map(|_| ((rnd(&mut seed) * 2.0).to_bits() >> 16) as u16)
        .collect();
    let pool = mk_buf(&dev, &pool_v);
    drop(pool_v);
    let kv_fmt = if crate::eng::kv16() { "bf16" } else { "f32" };
    eprintln!(
        "W6L2 QSA bench arch={} kv={kv_fmt} topk={TOPK} reps={reps}",
        cfg.model_type
    );
    for pos0 in [1024usize, 4096] {
        let qc = (pos0 + 1) / 4;
        let sel: Vec<u32> = (0..mm * TOPK)
            .map(|i| ((i % TOPK) * qc / TOPK) as u32)
            .collect();
        let (b_sel, b_ctl) = (
            mk_buf(&dev, &sel),
            mk_buf(&dev, &[pos0 as u32, 0, 0, 0, 0, 0, 0, 0]),
        );
        let row = hd * if crate::eng::kv16() { 2 } else { 4 };
        let span = (((nkv - 1) * tmax + pos0 + mm + 1) * row + 16383) & !16383;
        let slots = pool_bytes / span;
        assert!(slots >= 8, "pool too small for {span} B KV regions");
        for m in [1usize, 3, 6] {
            let mut line = format!("W6L2 QSA pos0={pos0} M={m}:");
            let mut runs: Vec<(String, Option<(&str, W6hGsk)>, Option<usize>)> = vec![
                ("base".into(), None, None),
                ("base_gsk".into(), None, Some(0)),
                (
                    "w6h".into(),
                    Some(("k_attn_step_qsa_gsk_w6h", w6h_gsk_shape(g))),
                    None,
                ),
                (
                    "w6h_prep".into(),
                    Some(("k_attn_step_qsa_gsk_w6h", w6h_gsk_shape(g))),
                    Some(0),
                ),
                (
                    "w6h_comb".into(),
                    Some(("k_attn_step_qsa_gsk_w6h", w6h_gsk_shape(g))),
                    Some(2),
                ),
            ];
            for (i, v) in vars.iter().enumerate() {
                runs.push((format!("v{i}_gsk"), Some((vnames[i].as_str(), *v)), Some(1)));
            }
            for (tag, w6, only) in runs {
                let mut best = f64::MAX;
                for round in 0..4 {
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    let n = if round == 0 { 2 } else { reps };
                    for r in 0..n {
                        let o = (((r + round * reps) * 2) % slots * span) as u64;
                        let o2 = (((r + round * reps) * 2 + 1) % slots * span) as u64;
                        let st = Step {
                            b: [
                                (&b_proj, 0),
                                (&b_qn, 0),
                                (&b_qn, 0),
                                (&pool, o),
                                (&pool, o2),
                                (&og, 0),
                                (&b_ctl, 0),
                            ],
                            sel: &b_sel,
                            part: &part,
                            tb: wave3::w6h_qsa_bt(m, 0, false),
                            kvput: false,
                        };
                        encode(e, &ps, &cfg, TOPK, w6, "", m, pos0, &st, only);
                    }
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                    if round > 0 {
                        best = best.min(gpu_us(cb) / n as f64);
                    }
                }
                line += &format!(" {tag}={best:.1}");
            }
            eprintln!("{line}");
        }
    }
}
