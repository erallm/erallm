//! 0-GPU tests for ADR-0003 Metal Wave 6A R1: a lane-level CPU model of the `MTILE = 32` grouped-expert MMA
//! (`stq_w6_moe_mma` + `stq_w6_moe_spill` + epilogue placement) checked bit-for-bit against the Wave 2 `MTILE = 16`
//! model and a naive GEMM, with masked partial 8-row loads; and a CPU model of the `k_moe_write_w6` combine with
//! invalid expert ids and poisoned `pd` scratch.

use super::msl_prefill_wave6::*;
use super::*;

const K: usize = 64;
const NCOL: usize = 128;
const TOPK: usize = 8;

type Mat = [f32; 64];

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // FP16-representable values in [-2, 2).
        (((self.0 >> 40) as u32 % 4096) as f32 - 2048.0) / 1024.0
    }
}

/// `(fm, fn)` of `lane`: thread element 0 sits at (row fm, col fn), element 1 at (fm, fn + 1) (MSL mapping).
fn lane_fm_fn(lane: usize) -> (usize, usize) {
    let qid = lane >> 2;
    (
        (qid & 4) + ((lane >> 1) & 3),
        (qid & 2) * 2 + (lane & 1) * 2,
    )
}

fn mma8(c: &mut Mat, a: &Mat, b: &Mat) {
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

/// Sorted FP16 rows of one expert tile (`xh[row][K]`) with poisoned neighbours; `reads` records every row read.
struct Xh {
    rows: Vec<f32>,
    reads: std::cell::RefCell<Vec<usize>>,
}
impl Xh {
    fn at(&self, row: usize, k: usize) -> f32 {
        self.reads.borrow_mut().push(row);
        self.rows[row * K + k]
    }
}

/// Weight fragment `a(hf, kh)` of SG `sg` / col tile `ct` built lane by lane (p0..p3 -> a00, a01, a10, a11).
fn a_frag(w: &[f32], sg: usize, ct: usize, hf: usize, kk: usize, kh: usize) -> Mat {
    let mut a = [0f32; 64];
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            let col = sg * 32 + ct * 16 + hf * 8 + fm;
            a[fm * 8 + fn_ + e] = w[col * K + kk + kh * 8 + fn_ + e];
        }
    }
    a
}

/// Transposed full 8-row load: b(k, tok) = xh[(t0 + tok) * K + kk + k] (`simdgroup_load(..., true)`).
fn b_full(x: &Xh, t0: usize, kk: usize) -> Mat {
    let mut b = [0f32; 64];
    for k in 0..8 {
        for tok in 0..8 {
            b[k * 8 + tok] = x.at(t0 + tok, kk + k);
        }
    }
    b
}

/// Wave 6A masked partial load (MSL `else if (tb < ntb)`): only rows `< cnt` are read, the rest stay 0.
fn b_masked(x: &Xh, start: usize, tb: usize, cnt: usize, kk: usize) -> Mat {
    let mut b = [0f32; 64];
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            let t = tb * 8 + fn_ + e;
            if t < cnt {
                b[fm * 8 + fn_ + e] = x.at(start + t, kk + fm);
            }
        }
    }
    b
}

/// `stq_w2_acc_st`: element 0 / 1 of `lane` -> sm[(tok0 + fn (+1)) * 128 + col0 + fm].
fn acc_st(sm: &mut [f32], acc: &Mat, tok0: usize, col0: usize) {
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            sm[(tok0 + fn_ + e) * 128 + col0 + fm] = acc[fm * 8 + fn_ + e];
        }
    }
}

/// Wave 6A `stq_w6_moe_mma` + `stq_w6_moe_spill`: token-major sm[32][128] (NaN = never spilled).
fn w6_tile(x: &Xh, w: &[f32], start: usize, cnt: usize) -> Vec<f32> {
    let ntb = cnt.div_ceil(8);
    let mut sm = vec![f32::NAN; 32 * 128];
    for sg in 0..4 {
        let mut acc = [[0f32; 64]; 16];
        for kk in (0..K).step_by(16) {
            let mut b = [[0f32; 64]; 8];
            for tb in 0..4 {
                if tb * 8 + 8 <= cnt {
                    b[tb * 2] = b_full(x, start + tb * 8, kk);
                    b[tb * 2 + 1] = b_full(x, start + tb * 8, kk + 8);
                } else if tb < ntb {
                    b[tb * 2] = b_masked(x, start, tb, cnt, kk);
                    b[tb * 2 + 1] = b_masked(x, start, tb, cnt, kk + 8);
                }
            }
            for ct in 0..2 {
                let a = |hf, kh| a_frag(w, sg, ct, hf, kk, kh);
                for tb in 0..ntb {
                    let (lo, hi) = (ct * 8 + tb, ct * 8 + 4 + tb);
                    mma8(&mut acc[lo], &a(0, 0), &b[tb * 2]);
                    mma8(&mut acc[lo], &a(0, 1), &b[tb * 2 + 1]);
                    mma8(&mut acc[hi], &a(1, 0), &b[tb * 2]);
                    mma8(&mut acc[hi], &a(1, 1), &b[tb * 2 + 1]);
                }
            }
        }
        for (i, a) in acc.iter().enumerate() {
            let (ct, hf, tb) = (i >> 3, (i >> 2) & 1, i & 3);
            if tb < ntb {
                acc_st(&mut sm, a, tb * 8, sg * 32 + ct * 16 + hf * 8);
            }
        }
    }
    sm
}

/// Wave 2 `stq_w2_moe_mma` + `stq_w2_moe_spill` (16-row tile, unmasked loads, `has_hi = cnt > 8`).
fn w2_tile(x: &Xh, w: &[f32], start: usize, cnt: usize) -> Vec<f32> {
    let mut sm = vec![f32::NAN; 16 * 128];
    for sg in 0..4 {
        let mut acc = [[0f32; 64]; 8];
        for kk in (0..K).step_by(16) {
            let (b00, b01) = (b_full(x, start, kk), b_full(x, start, kk + 8));
            let (b10, b11) = (b_full(x, start + 8, kk), b_full(x, start + 8, kk + 8));
            for ct in 0..2 {
                let a = |hf, kh| a_frag(w, sg, ct, hf, kk, kh);
                mma8(&mut acc[ct * 4], &a(0, 0), &b00);
                mma8(&mut acc[ct * 4], &a(0, 1), &b01);
                mma8(&mut acc[ct * 4 + 2], &a(1, 0), &b00);
                mma8(&mut acc[ct * 4 + 2], &a(1, 1), &b01);
                if cnt > 8 {
                    mma8(&mut acc[ct * 4 + 1], &a(0, 0), &b10);
                    mma8(&mut acc[ct * 4 + 1], &a(0, 1), &b11);
                    mma8(&mut acc[ct * 4 + 3], &a(1, 0), &b10);
                    mma8(&mut acc[ct * 4 + 3], &a(1, 1), &b11);
                }
            }
        }
        for (i, a) in acc.iter().enumerate() {
            let (ct, hf, tb) = (i >> 2, (i >> 1) & 1, i & 1);
            acc_st(&mut sm, a, tb * 8, sg * 32 + ct * 16 + hf * 8);
        }
    }
    sm
}

/// Epilogue placement (`ob` of `emit_w6_mma` / Wave 2): row `t < cnt` -> original slot `slot_list[start + t]`.
fn place(
    out: &mut [f32],
    sm: &[f32],
    sc: &[f32],
    slots: &[usize],
    start: usize,
    cnt: usize,
    egu: Option<usize>,
) {
    for t in 0..cnt {
        let slot = slots[start + t];
        let ob = match egu {
            Some(pass) => (slot * 2 + pass) * NCOL,
            None => ((slot / TOPK) * (TOPK + 1) + slot % TOPK) * NCOL,
        };
        for c in 0..NCOL {
            let v = sm[t * 128 + c];
            assert!(v.is_finite(), "unspilled / poisoned sm row {t}");
            out[ob + c] = v * sc[start + t];
        }
    }
}

#[test]
fn wave6a_m32_moe_mma_lane_model_matches_wave2_m16_and_naive() {
    let mut seen = [false; 64];
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            assert!(
                !std::mem::replace(&mut seen[fm * 8 + fn_ + e], true),
                "lane map not a bijection"
            );
        }
    }
    let mut r = Rng(11);
    let nslots = 4 * TOPK;
    let w: Vec<f32> = (0..NCOL * K).map(|_| r.f()).collect();
    for len in [1usize, 15, 16, 17, 31, 32] {
        for egu in [Some(0usize), Some(1), None] {
            // Tile at an unaligned start; rows outside [start, start + len) are the next expert / pad (poisoned).
            let start = 5;
            let total = start + len + W6_XH_PAD_ROWS;
            let mut rows = vec![f32::NAN; total * K];
            for v in &mut rows[start * K..(start + len) * K] {
                *v = r.f();
            }
            let x = Xh {
                rows,
                reads: Default::default(),
            };
            let sc: Vec<f32> = (0..total).map(|i| 0.5 + i as f32 / 64.0).collect();
            // Distinct original slots in scrambled order (catches mis-mapped slots / rows).
            let slots: Vec<usize> = (0..total).map(|i| (i * 13 + 7) % nslots).collect();
            let out_len = match egu {
                Some(_) => nslots * 2 * NCOL,
                None => (nslots / TOPK) * (TOPK + 1) * NCOL,
            };
            let mut o6 = vec![-7.0f32; out_len];
            place(
                &mut o6,
                &w6_tile(&x, &w, start, len),
                &sc,
                &slots,
                start,
                len,
                egu,
            );
            let reads = x.reads.take();
            assert!(
                reads.iter().all(|&p| p >= start && p < start + len),
                "len={len}: W6 read an inactive row"
            );
            let mut o2 = vec![-7.0f32; out_len];
            for s0 in (0..len).step_by(16) {
                let c = (len - s0).min(16);
                place(
                    &mut o2,
                    &w2_tile(&x, &w, start + s0, c),
                    &sc,
                    &slots,
                    start + s0,
                    c,
                    egu,
                );
            }
            assert_eq!(
                o6.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                o2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "len={len} egu={egu:?}: W6 MTILE=32 != W2 MTILE=16"
            );
            let mut naive = vec![-7.0f32; out_len];
            let mut nsm = vec![0f32; 32 * 128];
            for t in 0..len {
                for c in 0..NCOL {
                    nsm[t * 128 + c] = (0..K)
                        .map(|k| w[c * K + k] * x.rows[(start + t) * K + k])
                        .sum();
                }
            }
            place(&mut naive, &nsm, &sc, &slots, start, len, egu);
            for (i, (a, b)) in o6.iter().zip(&naive).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                    "len={len} egu={egu:?} [{i}]: {a} vs {b}"
                );
            }
            let written = o6.iter().filter(|v| **v != -7.0).count();
            assert_eq!(
                written,
                len * NCOL,
                "len={len}: exactly the tile's slot rows are written"
            );
        }
    }
}

#[test]
fn wave6a_m32_moe_mma_msl_matches_lane_model() {
    let src = wave6a_library_src(&ModelCfg::qwen4_35b());
    for frag in [
        "const uint lo = ct * 8u + tb, hi = ct * 8u + 4u + tb;",
        "const uint ct = i >> 3u, hf = (i >> 2u) & 1u, tb = i & 3u;",
        "if (tb * 8u + 8u <= cnt) {",
        "} else if (tb < ntb) {",
        "const uint t0 = tb * 8u + uint(fn);",
        "const device half* xr = xb + kk + uint(fm);",
        "b[tb * 2u].thread_elements()[0] = xr[t0 * K];",
        "b[tb * 2u + 1u].thread_elements()[1] = xr[(t0 + 1u) * K + 8u];",
        "const ushort fm = (qid & 4) + ((lane >> 1) & 3);",
        "const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;",
        "const ulong ob = (ulong(slot) * 2ul + pass) * STQ_I + col0;",
        "const ulong ob = (ulong(slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0;",
        "(const device float4*)(act + ulong(slot) * STQ_I);",
    ] {
        assert!(src.contains(frag), "MSL drifted from the CPU model: {frag}");
    }
    for k in ["k_stq_egu_mma_h_m32_w6", "k_stq_edn_mma_h_m32_w6"] {
        let b = &src[src.find(&format!("kernel void {k}(")).unwrap()..];
        let b = &b[..b.find("\n}\n").unwrap()];
        assert_eq!(
            b.matches("g, cnt, fm, fn, acc); break;").count(),
            STQ_RATES.len(),
            "{k}"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------
// k_moe_write_w6 combine (R1-M1)
// ---------------------------------------------------------------------------------------------------------------

/// CPU model of one row of `k_moe_write_w6` (`guard`) / baseline `k_moe_write` (`!guard`): returns the new `h`.
#[allow(clippy::too_many_arguments)]
fn combine(
    pd: &[f32],
    ew: &[f32],
    eid: &[u32],
    ne: u32,
    d: usize,
    gate: f32,
    inj: &[f32],
    h: &[f32],
    guard: bool,
) -> Vec<f32> {
    let sg = 1.0 / (1.0 + (-gate).exp());
    (0..h.len())
        .map(|c| {
            let i = c % d;
            let mut a = 0f32;
            for k in 0..TOPK {
                if !guard || eid[k] < ne {
                    a += pd[k * d + i] * ew[k];
                }
            }
            h[c] + (a + sg * pd[TOPK * d + i]) * inj[c / d]
        })
        .collect()
}

#[test]
fn wave6a_moe_write_skips_invalid_eids_with_poisoned_pd() {
    let (d, hc, ne) = (32usize, 4usize, 64u32);
    let mut r = Rng(5);
    let ew: Vec<f32> = (0..TOPK).map(|_| 0.25 + r.f().abs()).collect();
    let inj: Vec<f32> = (0..hc).map(|_| r.f()).collect();
    let h: Vec<f32> = (0..hc * d).map(|_| r.f()).collect();
    let mixed = [3, u32::MAX, 7, ne, 1, ne + 100, 63, 0xFFFF];
    let all_bad = [
        ne,
        u32::MAX,
        ne + 1,
        0xFFFF,
        u32::MAX - 1,
        ne,
        1 << 20,
        ne + 7,
    ];
    for eid in [mixed, all_bad] {
        for poison in [f32::NAN, 1e20, -1e20] {
            let mut pd: Vec<f32> = (0..(TOPK + 1) * d).map(|_| r.f()).collect();
            let mut clean = pd.clone();
            for k in (0..TOPK).filter(|&k| eid[k] >= ne) {
                pd[k * d..(k + 1) * d].fill(poison);
                clean[k * d..(k + 1) * d].fill(0.0);
            }
            let got = combine(&pd, &ew, &eid, ne, d, 0.3, &inj, &h, true);
            let want = combine(&clean, &ew, &eid, ne, d, 0.3, &inj, &h, false);
            assert_eq!(got, want, "eid={eid:?} poison={poison}");
            assert!(got.iter().all(|v| v.is_finite() && v.abs() < 1e6));
            // The unguarded baseline combine is corrupted by the same scratch (the bug R1-M1 fixes).
            let base = combine(&pd, &ew, &eid, ne, d, 0.3, &inj, &h, false);
            assert!(base.iter().any(|v| !v.is_finite() || v.abs() > 1e6));
            if eid == all_bad {
                let sg = 1.0 / (1.0 + (-0.3f32).exp());
                for c in 0..h.len() {
                    assert_eq!(
                        got[c],
                        h[c] + (0.0 + sg * pd[TOPK * d + c % d]) * inj[c / d]
                    );
                }
            }
        }
    }
    // The MSL guards `eid < ne` before its only routed `pd` read, and the Wave 6A path dispatches it.
    let src = wave6a_library_src(&ModelCfg::qwen4_35b());
    let k = &src[src.find("kernel void k_moe_write_w6(").unwrap()..];
    let k = &k[..k.find("\n}\n").unwrap() + 2];
    assert!(k.contains("ok_r[k] = eid[k] < ne;"));
    assert!(k.contains("if (ok_r[k]) a += part4[k * D4 + i4] * ew_r[k];"));
    assert_eq!(k.matches("part4[k * D4").count(), 1);
    assert!(k.contains("ne = min(cfg.x, STQ_NUM_EXPERTS)"));
    let enc = include_str!("../eng/enc_prefill_moe.rs");
    assert!(enc.contains("if w6 {\n            self.w6_moe_write(s, ly, mt);\n            return;"));
    assert!(include_str!("../eng/enc_wave6a.rs").contains("(&s.eid, 0),\n            ],"));
}

#[cfg(target_os = "macos")]
mod gpu_router_sact {
    use super::*;
    use metal::*;

    fn mk_buf<T: Copy>(dev: &Device, v: &[T]) -> Buffer {
        let n = std::mem::size_of_val(v).max(16);
        let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                v.as_ptr() as *const u8,
                b.contents() as *mut u8,
                std::mem::size_of_val(v),
            );
        }
        b
    }

    fn mk_zbuf(dev: &Device, bytes: usize) -> Buffer {
        let n = bytes.max(16);
        let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
        unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, n) };
        b
    }

    fn read_f32(b: &Buffer, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        unsafe { std::ptr::copy_nonoverlapping(b.contents() as *const f32, out.as_mut_ptr(), len) };
        out
    }

    fn pipe(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
        let f = lib
            .get_function(name, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        dev.new_compute_pipeline_state_with_function(&f)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// Metal GPU parity for Wave 6K-1 `k_rtr_bf16_h16_w6` (vs FP32 `k_rtr_bf16_mma_pf`) and `k_stq_sact_w6` (0-ULP).
    #[test]
    #[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 180 --"]
    fn wave6k1_metal_gpu_router_h16_and_sact_parity() {
        let dev = Device::system_default().expect("Apple Silicon Metal device");
        let q = dev.new_command_queue();
        let cfg = ModelCfg::qwen4_35b();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let w6a_lib = dev
            .new_library_with_source(&wave6a_library_src(&cfg), &opts)
            .expect("wave6a");
        let mut r = Rng(0x6B1_B002);

        // 1. FP16 MMA router k_rtr_bf16_h16_w6 vs FP32 k_rtr_bf16_mma_pf (M=128, M=67)
        let (d, ne, rsh) = (cfg.d, cfg.ne, cfg.rsh());
        let w: Vec<u16> = (0..ne * d)
            .map(|_| ((r.f() * 0.25).to_bits() >> 16) as u16)
            .collect();
        let b_w = mk_buf(&dev, &w);
        let p_ref = pipe(&dev, &w6a_lib, "k_rtr_bf16_mma_pf");
        let p_h16 = pipe(&dev, &w6a_lib, "k_rtr_bf16_h16_w6");
        for m in [128usize, 67usize] {
            let x: Vec<f32> = (0..m * d).map(|_| r.f()).collect();
            let b_x = mk_buf(&dev, &x);
            let (b_r0, b_r1) = (mk_zbuf(&dev, m * rsh * 4), mk_zbuf(&dev, m * rsh * 4));
            let cfg_r = [rsh as u32, m as u32, 0, 0];
            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&p_ref);
                e.set_buffer(0, Some(&b_w), 0);
                e.set_buffer(1, Some(&b_x), 0);
                e.set_buffer(2, Some(&b_r0), 0);
                e.set_bytes(3, 16, cfg_r.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((ne / 32) as u64, m.div_ceil(32) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.set_compute_pipeline_state(&p_h16);
                e.set_buffer(0, Some(&b_w), 0);
                e.set_buffer(1, Some(&b_x), 0);
                e.set_buffer(2, Some(&b_r1), 0);
                e.set_bytes(3, 16, cfg_r.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(ne.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            });
            let (r0, r1) = (read_f32(&b_r0, m * rsh), read_f32(&b_r1, m * rsh));
            let (mut ma, mut mr) = (0.0f32, 0.0f32);
            for t in 0..m {
                for c in 0..ne {
                    let (a, b) = (r1[t * rsh + c], r0[t * rsh + c]);
                    assert!(a.is_finite());
                    ma = ma.max((a - b).abs());
                    mr = mr.max(b.abs());
                }
            }
            let rel = ma / mr.max(1e-6);
            assert!(
                mr > 1e-1 && rel < 1e-3,
                "k_rtr_bf16_h16_w6 M={m}: rel={rel:e}"
            );
            eprintln!("W6K1 k_rtr_bf16_h16_w6 GPU M={m}: max_ref={mr:.3e} max_rel={rel:.3e}");
        }

        // 2. Flat vectorized k_stq_sact_w6 vs k_stq_sact (0-ULP bit-exact)
        let (sh_i, m) = (cfg.sh_inter, 131usize);
        let rs: Vec<f32> = (0..m * rsh).map(|_| r.f()).collect();
        let b_rs = mk_buf(&dev, &rs);
        let (b_o0, b_o1) = (mk_zbuf(&dev, m * sh_i * 4), mk_zbuf(&dev, m * sh_i * 4));
        let (p_s0, p_s1) = (
            pipe(&dev, &w6a_lib, "k_stq_sact"),
            pipe(&dev, &w6a_lib, "k_stq_sact_w6"),
        );
        let (rs32, cfg_s) = (rsh as u32, [rsh as u32, m as u32, 0, 0]);
        metal::objc::rc::autoreleasepool(|| {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&p_s0);
            e.set_buffer(0, Some(&b_rs), (4 * ne) as u64);
            e.set_buffer(1, Some(&b_o0), 0);
            e.set_bytes(2, 4, &rs32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(sh_i.div_ceil(256) as u64, m as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            e.set_compute_pipeline_state(&p_s1);
            e.set_buffer(0, Some(&b_rs), (4 * ne) as u64);
            e.set_buffer(1, Some(&b_o1), 0);
            e.set_bytes(2, 16, cfg_s.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m * (sh_i / 4)).div_ceil(256) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        });
        let (o0, o1) = (read_f32(&b_o0, m * sh_i), read_f32(&b_o1, m * sh_i));
        for (i, (&a, &b)) in o1.iter().zip(&o0).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "k_stq_sact_w6 mismatch at {i}: {a} vs {b}"
            );
        }
        eprintln!("W6K1 k_stq_sact_w6 GPU M={m}: 0-ULP bit-exact");
    }
}
