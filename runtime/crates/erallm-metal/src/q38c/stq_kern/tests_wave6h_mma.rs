//! Live GPU parity of the Wave 6L-2 opt-in MMA8 K6 kernels (`ERALLM_METAL_WAVE6_DECODE_MMA=1`) on 35B and 125B:
//! - `< 5e-5` max rel error vs the scalar Wave 6H kernels (`qkvz`, `qkvix`, `shgu_sk` with the production `cfg.w = 1`
//!   co-scheduled router top-K) and baseline `k_stq_k6_sk_m6`; router expert ids / weights 0-ULP vs the standalone
//!   `k_rtr_topk_w6h` and equal to an f64 softmax top-K.
//! - 0-ULP per token across `M = 1..=6` (token `t` of every `M` equals token `t` of `M = 6`).
//! - Masked `M = 6` (`ctl[3] = 1, 3`): live tokens 0-ULP to `M = 6`, inactive outputs keep their sentinels.
//! - FP16 range guard: in-contract `x = +-32768` H128 blocks with `suh = 1` (`H128` grows a constant block to
//!   `32768 sqrt(128)`, above `half` max) stay finite for every kind and width, match `16 * scalar(x / 16)` and are
//!   bit-exact to `16 * MMA(x / 16)` on zero-background tokens.
use super::{check_rel_f32, mk_buf, mk_pso, Rng};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::wave6h_cfg::{
    k6_mma_name, k6_mma_threads, k6_qkvix_threads, k6_qkvz_threads, library, shgu_split_k, K6Kind,
};
use crate::stq_kern::{k6_sk_name, k6_sk_threads, k6_split_k, wave4_k6_library_src};
use metal::*;

const SENT: u32 = 0x3F34_5678;

/// Per-kind dispatch: `(kernel, threads, M, masked, x, ctl, out0, out1)`.
type Disp<'a> = dyn Fn(&str, u64, usize, bool, &Buffer, &Buffer, &Buffer, &Buffer) + 'a;

/// Range-guard mode of [`check_kind`]: `(x / 16 builder, zero-background tokens, out1 scales with x)`.
type Big<'a> = Option<(&'a dyn Fn(usize) -> Buffer, &'a [usize], bool)>;

fn f32s(b: &Buffer, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const u32, n) }.to_vec()
}

fn scale16(b: &Buffer, n: usize) {
    let v = unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut f32, n) };
    v.iter_mut().for_each(|x| *x *= 16.0);
}

fn run(q: &CommandQueue, f: impl FnOnce(&ComputeCommandEncoderRef)) {
    let cb = q.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    f(e);
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
}

/// One kind: `blk(M, t)` lists the `(offset, len)` output slices of token `t` (`out0` then `out1` slices offset by
/// `split`), `x_of(M)` builds the token-major input of width `M` from the shared 6-token data. With `big`, the
/// reference is `16 * scalar(x / 16)` and `MMA(x) == 16 * MMA(x / 16)` bit-exactly on the listed tokens.
#[allow(clippy::too_many_arguments)]
fn check_kind(
    dev: &Device,
    label: &str,
    disp: &Disp<'_>,
    scalar: (&str, u64),
    kind: K6Kind,
    (len0, len1): (usize, usize),
    blk: &dyn Fn(usize, usize) -> Vec<(usize, usize)>,
    x_of: &dyn Fn(usize) -> Buffer,
    big: Big<'_>,
) {
    let mk_out = |n: usize| mk_buf(dev, &vec![SENT; n.max(1)]);
    let ctl0 = mk_buf(dev, &[0u32; 8]);
    let x6 = x_of(6);
    let (r0, r1) = (mk_out(len0 * 6), mk_out(len1 * 6));
    let mma6 = (k6_mma_name(kind, 6), k6_mma_threads(kind, 6));
    match big {
        None => disp(scalar.0, scalar.1, 6, false, &x6, &ctl0, &r0, &r1),
        Some((xs, _, s1)) => {
            disp(scalar.0, scalar.1, 6, false, &xs(6), &ctl0, &r0, &r1);
            scale16(&r0, len0 * 6);
            if s1 {
                scale16(&r1, len1 * 6);
            }
        }
    }
    let (m0, m1) = (mk_out(len0 * 6), mk_out(len1 * 6));
    disp(&mma6.0, mma6.1, 6, false, &x6, &ctl0, &m0, &m1);
    let rel = check_rel_f32(
        &r0,
        &m0,
        len0 * 6,
        5e-5,
        &format!("{label} M=6 mma vs scalar"),
    );
    if len1 > 0 {
        check_rel_f32(
            &r1,
            &m1,
            len1 * 6,
            5e-5,
            &format!("{label} M=6 mma vs scalar out1"),
        );
    }
    let ref6 = [f32s(&m0, len0 * 6), f32s(&m1, len1 * 6)];
    let tok = |v: &[Vec<u32>; 2], m: usize, t: usize| -> Vec<u32> {
        blk(m, t)
            .into_iter()
            .flat_map(|(o, n)| {
                if o >= len0 * m {
                    v[1][o - len0 * m..o - len0 * m + n].to_vec()
                } else {
                    v[0][o..o + n].to_vec()
                }
            })
            .collect()
    };
    if let Some((xs, exact, s1)) = big {
        let (e0, e1) = (mk_out(len0 * 6), mk_out(len1 * 6));
        disp(&mma6.0, mma6.1, 6, false, &xs(6), &ctl0, &e0, &e1);
        scale16(&e0, len0 * 6);
        if s1 {
            scale16(&e1, len1 * 6);
        }
        let sc = [f32s(&e0, len0 * 6), f32s(&e1, len1 * 6)];
        for &t in exact {
            assert!(
                tok(&sc, 6, t) == tok(&ref6, 6, t),
                "{label}: token {t}: MMA(x) != 16 * MMA(x / 16) (power-of-two FP16 guard not exact)"
            );
        }
    }
    let widths = (1..=6usize).map(|m| (m, 0u32)).chain([(6, 1), (6, 3)]);
    for (m, ctl3) in widths {
        let masked = ctl3 != 0;
        let live = if masked { ctl3 as usize } else { m };
        let ctl = mk_buf(dev, &[0u32, 0, 0, ctl3, 0, 0, 0, 0]);
        let (o0, o1) = (mk_out(len0 * m), mk_out(len1 * m));
        let (kn, thr) = (k6_mma_name(kind, m), k6_mma_threads(kind, m));
        disp(&kn, thr, m, masked, &x_of(m), &ctl, &o0, &o1);
        let got = [f32s(&o0, len0 * m), f32s(&o1, len1 * m)];
        for t in 0..m {
            let g = tok(&got, m, t);
            if t < live {
                assert!(
                    g == tok(&ref6, 6, t),
                    "{label}: M={m} ctl3={ctl3} token {t} != M=6 (0-ULP)"
                );
            } else {
                assert!(
                    g.iter().all(|&b| b == SENT),
                    "{label}: M={m} ctl3={ctl3} inactive token {t} written"
                );
            }
        }
    }
    eprintln!(
        "W6L2 GPU MMA {label}: rel={rel:.2e} vs scalar, 0-ULP across M=1..6 + masked ctl3=1,3{}",
        if big.is_some() {
            ", exact 16x homogeneity"
        } else {
            ""
        }
    );
}

/// 6 tokens x `kmax` inputs. `big == false`: uniform `[-0.5, 0.5)`. `big == true` (FP16 guard, `nb` blocks shared by
/// all kinds): t0 (the only live token of `M = 1` and masked `ctl[3] = 1`) constant `+32768` and `-32768` blocks on a
/// zero background; t1 / t4 constant `+32768` blocks; t2 a random-sign `+-32768` block; t3 constant `-32768` and
/// `+32768` blocks in different chunks; t5 random background plus a constant block.
fn tokens(rng: &mut Rng, kmax: usize, nb: usize, big: bool) -> Vec<f32> {
    let mut u = || (rng.next_u32() as f32) / (u32::MAX as f32) - 0.5;
    if !big {
        return (0..6 * kmax).map(|_| u()).collect();
    }
    let mut x = vec![0f32; 6 * kmax];
    x[5 * kmax..6 * kmax].iter_mut().for_each(|v| *v = u());
    let mut blkset = |t: usize, b: usize, f: &mut dyn FnMut() -> f32| {
        for j in b * 128..b * 128 + 128 {
            x[t * kmax + j] = f();
        }
    };
    blkset(0, nb / 4, &mut || 32768.0);
    blkset(0, (3 * nb) / 4, &mut || -32768.0);
    blkset(1, 1 % nb, &mut || 32768.0);
    let mut sg = 0x9E37_79B9u32;
    blkset(2, 3 % nb, &mut || {
        sg = sg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if sg >> 31 == 0 {
            32768.0
        } else {
            -32768.0
        }
    });
    blkset(3, 0, &mut || -32768.0);
    blkset(3, nb - 1, &mut || 32768.0);
    blkset(4, nb / 2, &mut || 32768.0);
    blkset(5, 2 % nb, &mut || 32768.0);
    x
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_k6_mma_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut rng = Rng(0x6C2D_0001);
    for (cfg, big) in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()]
        .into_iter()
        .flat_map(|c| [(c.clone(), false), (c, true)])
    {
        let lib = dev
            .new_library_with_source(&library(&cfg), &opts)
            .expect("compile wave6h_decode.metal");
        let w4_lib = dev
            .new_library_with_source(&wave4_k6_library_src(&cfg), &opts)
            .expect("compile wave4");
        let d = cfg.d;
        let (gproj, gch, gvd) = (cfg.gdn_proj(), cfg.gdn_ch(), cfg.gdn_vd());
        let (qastr, qq, qkv, ixd) = (
            cfg.qsa_astr(),
            cfg.qsa_qrows(),
            cfg.qsa_kvrows(),
            cfg.idx_qk_out(),
        );
        let kmax = d.max(gvd).max(cfg.qsa_out_dim());
        let nmax = qq
            .max(qkv)
            .max(ixd)
            .max(gch)
            .max(gvd)
            .max(d)
            .max(cfg.sh_inter);
        let w: Vec<u32> = (0..(kmax / 16) * (nmax / 16) * 48)
            .map(|_| rng.next_u32())
            .collect();
        let hv = |r: &mut Rng, n: usize| {
            (0..n)
                .map(|_| ((r.next_u32() & 0x03FF) | 0x3800) as u16)
                .collect::<Vec<_>>()
        };
        let su = if big {
            vec![0x3C00u16; kmax]
        } else {
            hv(&mut rng, kmax)
        };
        let (b_w, b_su, b_sv) = (
            mk_buf(&dev, &w),
            mk_buf(&dev, &su),
            mk_buf(&dev, &hv(&mut rng, nmax)),
        );
        let xt_v = tokens(&mut rng, kmax, d.min(gvd) / 128, big);
        let xt_s: Vec<f32> = xt_v.iter().map(|v| v / 16.0).collect();
        let xsrc = |sc: bool| if sc { &xt_s[..] } else { &xt_v[..] };
        let dense = |m: usize, sc: bool| -> Buffer {
            let xt = xsrc(sc);
            mk_buf(
                &dev,
                &(0..m)
                    .flat_map(|t| xt[t * kmax..t * kmax + d].to_vec())
                    .collect::<Vec<_>>(),
            )
        };
        let (x_dense, x_dense_s) = (|m: usize| dense(m, false), |m: usize| dense(m, true));
        let exact: &[usize] = &[0, 1, 2, 3, 4];
        let xd_s: &dyn Fn(usize) -> Buffer = &x_dense_s;
        let mode = |s1: bool| big.then_some((xd_s, exact, s1));
        let ab_n = 2 * cfg.gdn_vh;
        let b_abq = mk_buf(
            &dev,
            &(0..ab_n * d)
                .map(|_| rng.next_u32() as u8)
                .collect::<Vec<_>>(),
        );
        let b_absb = mk_buf(&dev, &vec![0x3C00_3A00u32; ab_n * (d / 128)]);
        let name = format!("{}{}", cfg.model_type, if big { " big" } else { "" });

        // GDN qkv + z (+ fused a8 ab rows, scheduled first).
        let qkvz = |kn: &str,
                    thr: u64,
                    _m: usize,
                    masked: bool,
                    x: &Buffer,
                    ctl: &Buffer,
                    o0: &Buffer,
                    _o1: &Buffer| {
            let ps = mk_pso(&dev, &lib, kn);
            let desc: [[u32; 4]; 2] = [
                [(gch / 128) as u32, 1, gproj as u32, 0],
                [(gvd / 128) as u32, 1, gproj as u32, gch as u32],
            ];
            let c = [masked as u32, 2, ab_n as u32, (gch + gvd) as u32];
            run(&q, |e| {
                e.set_compute_pipeline_state(&ps);
                for (i, b) in [
                    &b_w, &b_su, &b_sv, &b_w, &b_su, &b_sv, x, o0, ctl, &b_abq, &b_absb,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.set_bytes(11, 32, desc.as_ptr() as *const _);
                e.set_bytes(12, 16, c.as_ptr() as *const _);
                let ntg = (gch + gvd) / 128 + ab_n.div_ceil((thr / 32) as usize);
                e.dispatch_thread_groups(MTLSize::new(ntg as u64, 1, 1), MTLSize::new(thr, 1, 1));
            });
        };
        let blk_gz = |_m: usize, t: usize| vec![(t * gproj, gproj)];
        check_kind(
            &dev,
            &format!("{name} qkvz+ab"),
            &qkvz,
            ("k_stq_k6_qkvz_w6h_m6", k6_qkvz_threads(6)),
            K6Kind::Qkvz,
            (gproj, 0),
            &blk_gz,
            &x_dense,
            mode(false),
        );

        // Attn q + k + v + STQ ix_qk.
        let qkvix = |kn: &str,
                     thr: u64,
                     _m: usize,
                     masked: bool,
                     x: &Buffer,
                     ctl: &Buffer,
                     o0: &Buffer,
                     o1: &Buffer| {
            let ps = mk_pso(&dev, &lib, kn);
            let desc: [[u32; 4]; 4] = [
                [(qq / 128) as u32, 1, qastr as u32, 0],
                [(qkv / 128) as u32, 1, qastr as u32, qq as u32],
                [(qkv / 128) as u32, 1, qastr as u32, (qq + qkv) as u32],
                [(ixd / 128) as u32, 1 | (1u32 << 16), ixd as u32, 0],
            ];
            let c = [masked as u32, 4, 0, 0];
            run(&q, |e| {
                e.set_compute_pipeline_state(&ps);
                for slot in 0..4u64 {
                    e.set_buffer(slot * 3, Some(&b_w), 0);
                    e.set_buffer(slot * 3 + 1, Some(&b_su), 0);
                    e.set_buffer(slot * 3 + 2, Some(&b_sv), 0);
                }
                for (i, b) in [x, o0, o1, ctl].iter().enumerate() {
                    e.set_buffer(12 + i as u64, Some(b), 0);
                }
                e.set_bytes(16, 64, desc.as_ptr() as *const _);
                e.set_bytes(17, 16, c.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(((qq + 2 * qkv + ixd) / 128) as u64, 1, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
        };
        let blk_ix = |m: usize, t: usize| vec![(t * qastr, qastr), (m * qastr + t * ixd, ixd)];
        check_kind(
            &dev,
            &format!("{name} qkvix"),
            &qkvix,
            ("k_stq_k6_qkvix_w6h_m6", k6_qkvix_threads(6)),
            K6Kind::Qkvix,
            (qastr, ixd),
            &blk_ix,
            &x_dense,
            mode(true),
        );

        // Shared gate + up Split-K partials with the production co-scheduled router top-K (`cfg.w = 1`): `out1` =
        // `[eid u32 x M topk][ew f32 x M topk]`.
        let (sh_i, sk, ne, tk) = (
            cfg.sh_inter,
            shgu_split_k(d, cfg.sh_inter),
            cfg.ne,
            cfg.topk,
        );
        let nblk = sh_i / 128;
        let rs: Vec<f32> = (0..6 * ne)
            .map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32) - 0.5) * 8.0)
            .collect();
        let b_rs = mk_buf(&dev, &rs);
        let shgu = |kn: &str,
                    thr: u64,
                    m: usize,
                    masked: bool,
                    x: &Buffer,
                    ctl: &Buffer,
                    o0: &Buffer,
                    o1: &Buffer| {
            let ps = mk_pso(&dev, &lib, kn);
            let c = [sk as u32, masked as u32, nblk as u32, 1];
            let c_rtr = [ne as u32, masked as u32, m as u32, 0];
            run(&q, |e| {
                e.set_compute_pipeline_state(&ps);
                for (i, b) in [&b_w, &b_su, &b_w, &b_su, x, o0, ctl, &b_rs]
                    .iter()
                    .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.set_buffer(8, Some(o1), 0);
                e.set_buffer(9, Some(o1), (4 * m * tk) as u64);
                e.set_bytes(10, 16, c.as_ptr() as *const _);
                e.set_bytes(11, 16, c_rtr.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((m + 2 * nblk * sk) as u64, 1, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
        };
        let len_sh = 2 * sk * sh_i;
        let blk_sh = |m: usize, t: usize| {
            let o1 = len_sh * m;
            (0..2)
                .flat_map(|p| (0..sk).map(move |s| (((p * m + t) * sk + s) * sh_i, sh_i)))
                .chain([(o1 + t * tk, tk), (o1 + (m + t) * tk, tk)])
                .collect()
        };
        check_kind(
            &dev,
            &format!("{name} shgu_sk+topk"),
            &shgu,
            ("k_stq_k6_shgu_sk_w6h_m6", 256),
            K6Kind::ShguSk,
            (len_sh, 2 * tk),
            &blk_sh,
            &x_dense,
            mode(false),
        );
        if !big {
            check_router(&dev, &q, &lib, &shgu, &x_dense, &rs, (ne, tk), &name);
        }

        // gdn.out Split-K stage 1 (K-sliced x) vs baseline `k_stq_k6_sk_m6`.
        let (k, n) = (gvd, d);
        let ssk = k6_split_k(k, n);
        let base_sk = mk_pso(&dev, &w4_lib, &k6_sk_name(6));
        let sk_d = |kn: &str,
                    thr: u64,
                    m: usize,
                    masked: bool,
                    x: &Buffer,
                    ctl: &Buffer,
                    o0: &Buffer,
                    _o1: &Buffer| {
            let ps = if kn == k6_sk_name(6) {
                base_sk.clone()
            } else {
                mk_pso(&dev, &lib, kn)
            };
            let dims = [(k / 16) as u32, (n / 16) as u32, m as u32, ssk as u32];
            let o5 = [masked as u32, 0, k as u32, 1];
            run(&q, |e| {
                e.set_compute_pipeline_state(&ps);
                for (i, b) in [&b_w, x, &b_su, o0].iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                e.set_bytes(4, 16, dims.as_ptr() as *const _);
                e.set_bytes(5, 16, o5.as_ptr() as *const _);
                e.set_buffer(6, Some(ctl), 0);
                e.dispatch_thread_groups(
                    MTLSize::new((n / 128) as u64, ssk as u64, 1),
                    MTLSize::new(thr, 1, 1),
                );
            });
        };
        let sliced = |m: usize, sc: bool| -> Buffer {
            let xt = xsrc(sc);
            let mut v = vec![0f32; m * k.next_multiple_of(1024)];
            for t in 0..m {
                for j in 0..k {
                    v[((j >> 10) * m + t) * 1024 + (j & 1023)] = xt[t * kmax + j];
                }
            }
            mk_buf(&dev, &v)
        };
        let (xs, xs_s) = (|m: usize| sliced(m, false), |m: usize| sliced(m, true));
        let blk_sk = |m: usize, t: usize| (0..ssk).map(|s| ((s * m + t) * n, n)).collect();
        check_kind(
            &dev,
            &format!("{name} sk"),
            &sk_d,
            (&k6_sk_name(6), k6_sk_threads(6)),
            K6Kind::Sk,
            (ssk * n, 0),
            &blk_sk,
            &xs,
            big.then_some((&xs_s as &dyn Fn(usize) -> Buffer, exact, false)),
        );
    }
}

/// Router reference for the co-scheduled top-K of `k_stq_k6_shgu_sk_w6h_mma_m6` (`cfg.w = 1`): expert ids and
/// weights 0-ULP vs the standalone `k_rtr_topk_w6h`, ids equal and weights `< 1e-5` rel vs an f64 softmax top-K
/// (descending probability, lower id on ties, weights renormalized over the top-K).
#[allow(clippy::too_many_arguments)]
fn check_router(
    dev: &Device,
    q: &CommandQueue,
    lib: &Library,
    shgu: &Disp<'_>,
    x_of: &dyn Fn(usize) -> Buffer,
    rs: &[f32],
    (ne, tk): (usize, usize),
    label: &str,
) {
    let ctl0 = mk_buf(dev, &[0u32; 8]);
    let (o0, o1) = (
        dev.new_buffer(1 << 24, MTLResourceOptions::StorageModeShared),
        mk_buf(dev, &vec![SENT; 12 * tk]),
    );
    let kind = K6Kind::ShguSk;
    shgu(
        &k6_mma_name(kind, 6),
        k6_mma_threads(kind, 6),
        6,
        false,
        &x_of(6),
        &ctl0,
        &o0,
        &o1,
    );
    let got = f32s(&o1, 12 * tk);
    let (b_rs, b_eid, b_ew) = (
        mk_buf(dev, rs),
        mk_buf(dev, &vec![SENT; 6 * tk]),
        mk_buf(dev, &vec![SENT; 6 * tk]),
    );
    let ps = mk_pso(dev, lib, "k_rtr_topk_w6h");
    let c_rtr = [ne as u32, 0, 6, 0];
    run(q, |e| {
        e.set_compute_pipeline_state(&ps);
        for (i, b) in [&b_rs, &b_eid, &b_ew, &ctl0].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        e.set_bytes(4, 16, c_rtr.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(6, 1, 1), MTLSize::new(256, 1, 1));
    });
    assert!(
        got[..6 * tk] == f32s(&b_eid, 6 * tk)[..] && got[6 * tk..] == f32s(&b_ew, 6 * tk)[..],
        "{label}: co-scheduled top-K != standalone k_rtr_topk_w6h (0-ULP)"
    );
    let mut wrel = 0f64;
    for t in 0..6 {
        let row = &rs[t * ne..(t + 1) * ne];
        let mx = row.iter().fold(f64::MIN, |a, &v| a.max(v as f64));
        let p: Vec<f64> = row.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let z: f64 = p.iter().sum();
        let mut ids: Vec<usize> = (0..ne).collect();
        ids.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
        let sm: f64 = ids[..tk].iter().map(|&i| p[i] / z).sum();
        for k in 0..tk {
            assert_eq!(
                got[t * tk + k] as usize,
                ids[k],
                "{label}: token {t} expert #{k}"
            );
            let w = f32::from_bits(got[6 * tk + t * tk + k]) as f64;
            let want = p[ids[k]] / z / sm;
            wrel = wrel.max((w - want).abs() / want);
        }
    }
    assert!(wrel < 1e-5, "{label}: router weights rel={wrel:.3e} vs f64");
    eprintln!("W6L2 GPU MMA {label} router top-K: ids == f64 softmax top-{tk}, weights rel={wrel:.2e}, 0-ULP vs k_rtr_topk_w6h");
}

/// `k_plekv_w6h_m{1..6}` vs an f64 CPU A8 (`gs = 64`) reference on every 16th row (`< 1e-6` max rel), 0-ULP per token
/// across `M = 1..=6` + masked `ctl[3] = 1, 3`, for the model PLE shape and the `K % 512 != 0` tails `K = 576`
/// (`512 + 64`, odd 1-group last chunk) and `K = 192` (odd 3-group single chunk), and (for the process-global arch,
/// model shape) vs baseline `k_plekv` (`M = 1`).
#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6l2_metal_gpu_plekv_mma_parity_35b_and_125b() {
    use crate::stq_kern::wave6h_cfg::{ple_kv_bounds, ple_tgs, ple_threads};
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut rng = Rng(0x6C2D_0002);
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let lib = dev
            .new_library_with_source(&library(&cfg), &opts)
            .expect("compile wave6h_decode.metal");
        for (n, k) in [((cfg.hc + 1) * cfg.d, cfg.d), (1280, 576), (640, 192)] {
            let model_shape = k == cfg.d;
            let tag = format!("{} plekv n={n} k={k}", cfg.model_type);
            ple_kv_bounds(n, k, (0, (n * k) as u64), (n * k + 4 * n * (k / 64)) as u64).unwrap();
            let qv: Vec<u8> = (0..n * k).map(|_| rng.next_u32() as u8).collect();
            let sbv: Vec<u32> = (0..n * (k / 64))
                .map(|_| {
                    ((0xBC00 | (rng.next_u32() & 0xFF)) << 16) | (0x3B80 | (rng.next_u32() & 0x7F))
                })
                .collect();
            let xv: Vec<f32> = (0..6 * k)
                .map(|_| (rng.next_u32() as f32) / (u32::MAX as f32) - 0.5)
                .collect();
            let (b_q, b_sb, b_x) = (mk_buf(&dev, &qv), mk_buf(&dev, &sbv), mk_buf(&dev, &xv));
            let go = |m: usize, ctl3: u32| -> Vec<u32> {
                let ps = mk_pso(&dev, &lib, &format!("k_plekv_w6h_m{m}"));
                let b_y = mk_buf(&dev, &vec![SENT; m * n]);
                let b_ctl = mk_buf(&dev, &[0u32, 0, 0, ctl3, 0, 0, 0, 0]);
                let c = [n as u32, k as u32, (ctl3 != 0) as u32, 0];
                run(&q, |e| {
                    e.set_compute_pipeline_state(&ps);
                    for (i, b) in [&b_q, &b_sb, &b_x, &b_y, &b_ctl].iter().enumerate() {
                        e.set_buffer(i as u64, Some(b), 0);
                    }
                    e.set_bytes(5, 16, c.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(ple_tgs(n) as u64, 1, 1),
                        MTLSize::new(ple_threads(), 1, 1),
                    );
                });
                f32s(&b_y, m * n)
            };
            let y6 = go(6, 0);
            let bf = |h: u32| f32::from_bits(h << 16) as f64;
            let (mut err, mut mag) = (0f64, 0f64);
            for r in (0..n).step_by(16) {
                for t in 0..6 {
                    let mut acc = 0f64;
                    for g in 0..k / 64 {
                        let w = sbv[r * (k / 64) + g];
                        let (sc, bi) = (bf(w & 0xFFFF), bf(w >> 16));
                        let (mut dq, mut sx) = (0f64, 0f64);
                        for i in g * 64..g * 64 + 64 {
                            let xx = xv[t * k + i] as f64;
                            dq += qv[r * k + i] as f64 * xx;
                            sx += xx;
                        }
                        acc += sc * dq + bi * sx;
                    }
                    let got = f32::from_bits(y6[t * n + r]) as f64;
                    assert!(got.is_finite(), "{tag}: non-finite row {r} tok {t}");
                    err = err.max((got - acc).abs());
                    mag = mag.max(acc.abs());
                }
            }
            let rel = err / mag;
            assert!(
                mag > 1e-3 && rel < 1e-6,
                "{tag}: rel={rel:.3e} vs f64 (mag {mag:.3e})"
            );
            let widths = (1..=6usize).map(|m| (m, 0u32)).chain([(6, 1), (6, 3)]);
            for (m, ctl3) in widths {
                let live = if ctl3 != 0 { ctl3 as usize } else { m };
                let ym = go(m, ctl3);
                for t in 0..m {
                    let got = &ym[t * n..(t + 1) * n];
                    if t < live {
                        assert!(
                            got == &y6[t * n..(t + 1) * n],
                            "{tag}: M={m} ctl3={ctl3} tok {t} != M=6"
                        );
                    } else {
                        assert!(
                            got.iter().all(|&b| b == SENT),
                            "{tag}: M={m} ctl3={ctl3} tok {t} written"
                        );
                    }
                }
            }
            let gcfg = crate::model_cfg::global_cfg();
            let mut base = String::new();
            if model_shape && gcfg.d == cfg.d && gcfg.hc == cfg.hc {
                let blib = dev
                    .new_library_with_source(&crate::eng::library_src(), &opts)
                    .expect("compile eng library");
                let ps = mk_pso(&dev, &blib, "k_plekv");
                let b_y = mk_buf(&dev, &vec![0f32; n]);
                run(&q, |e| {
                    e.set_compute_pipeline_state(&ps);
                    for (i, b) in [&b_q, &b_sb, &b_x, &b_y].iter().enumerate() {
                        e.set_buffer(i as u64, Some(b), 0);
                    }
                    e.dispatch_thread_groups(MTLSize::new(80, 1, 1), MTLSize::new(256, 1, 1));
                });
                let b_m = mk_buf(
                    &dev,
                    &y6[..n]
                        .iter()
                        .map(|&b| f32::from_bits(b))
                        .collect::<Vec<_>>(),
                );
                let r = check_rel_f32(&b_y, &b_m, n, 1e-6, &format!("{tag} vs baseline k_plekv"));
                base = format!(", rel={r:.2e} vs baseline k_plekv M=1");
            }
            eprintln!(
                "W6L2 GPU MMA {tag}: rel={rel:.2e} vs f64{base}, 0-ULP across M=1..6 + masked ctl3=1,3"
            );
        }
    }
}
