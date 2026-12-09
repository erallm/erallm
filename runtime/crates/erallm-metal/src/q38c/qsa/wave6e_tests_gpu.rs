//! Real Metal GPU parity test for Wave 6E-1 / 6J-1 (`wave6e_qsa.metal` `simdgroup_half8x8` MMA +
//! dense/sparse prefix split vs baseline `k_attn_pf_dense` / `k_attn_pf_qsa_g`).
//! Marked `#[ignore]` so 0-GPU CI stays 0-GPU; run under `qrun.sh gpu --timeout 120 --`:
//! `cargo test -p erallm-metal --lib qsa::wave6e::tests_gpu -- --ignored --nocapture`.

#[path = "wave6e_tests_gpu_edge.rs"]
mod edge;

use super::{
    dense_prefix_for, qmask_bytes_for, skip_bytes_for, sparse_eligible_prefix, W6E_ATTN_KERNEL,
    W6E_BQ, W6E_IX_SCORE_KERNEL, W6E_IX_SKIP_KERNEL, W6E_IX_TOPK_MASK_KERNEL, W6E_MASK_KERNEL,
    W6E_NPW, W6E_SKIP_STRIDE,
};
use crate::model_cfg::ModelCfg;
use crate::qsa::wave6e_msl::wave6e_library_src_for;
use metal::*;
use std::collections::BTreeSet;

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub(super) fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u32() as f32) * (1.0 / (u32::MAX as f32)))
    }
    pub(super) fn bf16(&mut self, lo: f32, hi: f32) -> u16 {
        (self.f32(lo, hi).to_bits() >> 16) as u16
    }
}

pub(super) fn buf_from_slice<T: Copy>(dev: &Device, data: &[T]) -> Buffer {
    let n = std::mem::size_of_val(data);
    let b = dev.new_buffer(n.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, n);
    }
    b
}

pub(super) fn zbuf(dev: &Device, bytes: usize) -> Buffer {
    let n = bytes.max(16);
    let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::write_bytes(b.contents() as *mut u8, 0, n);
    }
    b
}

pub(super) fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), len);
    }
    out
}

pub(super) fn gen_sel_pools(seed: u64, qc: usize, topk: usize) -> Vec<u32> {
    let mut r = Rng(seed);
    let mut set = BTreeSet::new();
    while set.len() < topk.min(qc) {
        set.insert((r.next_u32() as usize % qc) as u32);
    }
    let mut v: Vec<u32> = set.into_iter().collect();
    v.resize(topk, 0);
    v
}

fn run_qsa_parity_for_cfg(dev: &Device, q: &CommandQueue, cfg: &ModelCfg, label: &str) {
    let (nq, nkv, hd, rot) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot);
    let astr = cfg.qsa_astr();
    let qout = cfg.qsa_out_dim();
    let tmax = 8192usize;
    let topk = 16usize; // dense for pos <= 66, sparse for pos >= 67 -> 192-row chunk splits [0..64) dense + [64..192) sparse
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);

    let mut base_src = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
    );
    base_src += "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n";
    base_src +=
        &crate::attn::attn_msl_rope(nq, nkv, hd, rot, &crate::eng::rope_cfg(), cfg.eps, tmax);
    base_src += &format!("constant constexpr uint IXTOPK = {topk}u;\n");
    base_src += &crate::qsa::attn_prefill_msl_for(nq, nkv);
    let base_lib = dev
        .new_library_with_source(&base_src, &opts)
        .expect("compile baseline qsa prefill");
    let mk_ps = |lib: &Library, name: &str| {
        let f = lib.get_function(name, None).expect(name);
        dev.new_compute_pipeline_state_with_function(&f)
            .expect(name)
    };
    let ps_kvput = mk_ps(&base_lib, "k_qsa_kvput_pf");
    let ps_dense = mk_ps(&base_lib, "k_attn_pf_dense");
    let ps_qsa_g = mk_ps(&base_lib, "k_attn_pf_qsa_g");

    let w6e_lib = dev
        .new_library_with_source(&wave6e_library_src_for(cfg, topk, tmax, false), &opts)
        .expect("compile wave6e_qsa.metal");
    let ps_mask = mk_ps(&w6e_lib, W6E_MASK_KERNEL);
    let ps_w6e = mk_ps(&w6e_lib, W6E_ATTN_KERNEL);

    for &mt in &[192usize, 137usize] {
        let pos = 0usize;
        let mut rng = Rng(0x6E_1000 ^ (nq as u64) ^ (mt as u64));
        let proj: Vec<f32> = (0..mt * astr).map(|_| rng.f32(-0.8, 0.8)).collect();
        let qn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let kn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let ctl = [pos as u32, 0u32, 0u32, 0u32];

        let b_proj = buf_from_slice(dev, &proj);
        let b_qn = buf_from_slice(dev, &qn);
        let b_kn = buf_from_slice(dev, &kn);
        let b_ctl = buf_from_slice(dev, &ctl);
        let kv_bytes = nkv * tmax * hd.max(272) * 4;
        let b_kc = zbuf(dev, kv_bytes);
        let b_vc = zbuf(dev, kv_bytes);
        let og_elems = qout.div_ceil(1024) * mt * 1024;
        let b_og_dense_ref = zbuf(dev, og_elems * 4);
        let b_og_dense_w6e = zbuf(dev, og_elems * 4);
        let b_og_mix_ref = zbuf(dev, og_elems * 4);
        let b_og_mix_w6e = zbuf(dev, og_elems * 4);
        let b_qm = zbuf(dev, qmask_bytes_for(mt).unwrap());
        let b_sk = zbuf(dev, skip_bytes_for(mt).unwrap());

        let mut sub_sels: Vec<Buffer> = Vec::new();
        for sub_off in (0..mt).step_by(W6E_BQ) {
            let sub_m = W6E_BQ.min(mt - sub_off);
            let mut isel = vec![0u32; W6E_BQ * topk];
            for r in 0..sub_m {
                let p = pos + sub_off + r;
                let qc = (p + 1) / 4;
                if qc > topk {
                    let s = gen_sel_pools(0x900 + (sub_off + r) as u64, qc, topk);
                    isel[r * topk..(r + 1) * topk].copy_from_slice(&s);
                }
            }
            sub_sels.push(buf_from_slice(dev, &isel));
        }

        let n_elig = sparse_eligible_prefix(pos, mt);
        let n_dense = dense_prefix_for(pos, n_elig, topk);
        assert_eq!((n_elig, n_dense), (mt, 64));
        let g_pf = crate::qsa::attn_pf_qsa_g_for(nq, nkv);

        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();

        e.set_compute_pipeline_state(&ps_kvput);
        e.set_buffer(0, Some(&b_proj), 0);
        e.set_buffer(2, Some(&b_kn), 0);
        e.set_buffer(3, Some(&b_kc), 0);
        e.set_buffer(4, Some(&b_vc), 0);
        e.set_buffer(6, Some(&b_ctl), 0);
        let cfg_kv = [mt as u32, 0u32, 0u32, 0u32];
        e.set_bytes(7, 16, cfg_kv.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(nkv as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        e.set_compute_pipeline_state(&ps_dense);
        for (i, b) in [
            (0, &b_proj),
            (1, &b_qn),
            (3, &b_kc),
            (4, &b_vc),
            (5, &b_og_dense_ref),
            (6, &b_ctl),
        ] {
            e.set_buffer(i, Some(b), 0);
        }
        let cfg_d = [mt as u32, mt as u32, 0u32, 0u32];
        e.set_bytes(7, 16, cfg_d.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(mt.div_ceil(16) as u64, nq as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        e.set_compute_pipeline_state(&ps_w6e);
        for (i, b) in [
            (0, &b_proj),
            (1, &b_qn),
            (3, &b_kc),
            (4, &b_vc),
            (5, &b_og_dense_w6e),
            (6, &b_ctl),
            (8, &b_qm),
            (9, &b_sk),
        ] {
            e.set_buffer(i, Some(b), 0);
        }
        let cfg_w6e_d = [0u32, mt as u32, mt as u32, 0u32];
        e.set_bytes(7, 16, cfg_w6e_d.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(mt.div_ceil(W6E_BQ) as u64, nq as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        for (si, sub_off) in (0..mt).step_by(W6E_BQ).enumerate() {
            let sub_m = W6E_BQ.min(mt - sub_off);
            e.set_compute_pipeline_state(&ps_qsa_g);
            for (i, b) in [
                (0, &b_proj),
                (1, &b_qn),
                (3, &b_kc),
                (4, &b_vc),
                (5, &b_og_mix_ref),
                (6, &b_ctl),
                (8, &sub_sels[si]),
            ] {
                e.set_buffer(i, Some(b), 0);
            }
            let cfg_g = [sub_off as u32, mt as u32, sub_m as u32, 0u32];
            e.set_bytes(7, 16, cfg_g.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((nq / g_pf) as u64, sub_m as u64, 1),
                MTLSize::new(128, 1, 1),
            );

            if sub_off >= n_dense {
                e.set_compute_pipeline_state(&ps_mask);
                for (i, b) in [(0, &sub_sels[si]), (1, &b_qm), (2, &b_sk), (3, &b_ctl)] {
                    e.set_buffer(i, Some(b), 0);
                }
                let cfg_m = [sub_off as u32, sub_m as u32, sub_off as u32, 0u32];
                e.set_bytes(4, 16, cfg_m.as_ptr() as *const _);
                e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            }
        }
        e.set_compute_pipeline_state(&ps_w6e);
        for (i, b) in [
            (0, &b_proj),
            (1, &b_qn),
            (3, &b_kc),
            (4, &b_vc),
            (5, &b_og_mix_w6e),
            (6, &b_ctl),
            (8, &b_qm),
            (9, &b_sk),
        ] {
            e.set_buffer(i, Some(b), 0);
        }
        let cfg_mix = [0u32, mt as u32, n_elig as u32, n_dense as u32];
        e.set_bytes(7, 16, cfg_mix.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(n_elig.div_ceil(W6E_BQ) as u64, nq as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        for (tag, ref_b, got_b) in [
            ("dense", &b_og_dense_ref, &b_og_dense_w6e),
            ("mixed_split", &b_og_mix_ref, &b_og_mix_w6e),
        ] {
            let r = read_f32(ref_b, og_elems);
            let g = read_f32(got_b, og_elems);
            let (mut max_abs, mut max_ref) = (0.0f32, 0.0f32);
            for (&a, &b) in r.iter().zip(&g) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label} mt={mt} {tag}: non-finite"
                );
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(a.abs());
            }
            let max_rel = max_abs / max_ref.max(1e-12);
            eprintln!(
                "W6J-1 QSA h16 GPU parity {label:4} mt={mt:3} {tag:11}: max_ref={max_ref:.3e} max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
            );
            assert!(max_ref > 1e-2, "{label} mt={mt} {tag}: degenerate output");
            assert!(
                max_rel < 3e-3,
                "{label} mt={mt} {tag}: max_rel={max_rel:.3e} >= 3e-3"
            );
        }
    }
}

fn run_fused_ix_parity(dev: &Device, q: &CommandQueue, cfg: &ModelCfg, label: &str) {
    let tmax = 8192usize;
    let topk = 512usize;
    let rs = tmax / 4;
    let ixq = cfg.idx_q_dim();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mk_ps = |lib: &Library, name: &str| {
        let f = lib.get_function(name, None).expect(name);
        dev.new_compute_pipeline_state_with_function(&f)
            .expect(name)
    };

    let mut base_src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    base_src += "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n";
    base_src += &crate::attn::attn_msl_rope(
        cfg.qsa_qh,
        cfg.qsa_kvh,
        cfg.qsa_hd,
        cfg.qsa_rot,
        &crate::eng::rope_cfg(),
        cfg.eps,
        tmax,
    );
    base_src += &crate::qsa::qsa_msl_rope_cfg_topk(
        tmax,
        &crate::eng::rope_cfg(),
        cfg.d,
        cfg.idx_nh,
        cfg.idx_kvh,
        cfg.idx_hd,
        cfg.idx_cr,
        topk,
    );
    base_src += &crate::qsa::topk3_msl_for(tmax);
    let base_lib = dev.new_library_with_source(&base_src, &opts).unwrap();
    let ps_sc_ref = mk_ps(&base_lib, "k_ix_score_pf");
    let ps_tk_ref = mk_ps(&base_lib, "k_ix_topk3");

    let w6e_lib = dev
        .new_library_with_source(&wave6e_library_src_for(cfg, topk, tmax, false), &opts)
        .unwrap();
    let ps_mk_ref = mk_ps(&w6e_lib, W6E_MASK_KERNEL);
    let ps_sc_new = mk_ps(&w6e_lib, W6E_IX_SCORE_KERNEL);
    let ps_tk_new = mk_ps(&w6e_lib, W6E_IX_TOPK_MASK_KERNEL);
    let ps_sk_new = mk_ps(&w6e_lib, W6E_IX_SKIP_KERNEL);
    for (n, p) in [
        (W6E_MASK_KERNEL, &ps_mk_ref),
        (W6E_IX_SCORE_KERNEL, &ps_sc_new),
        (W6E_IX_TOPK_MASK_KERNEL, &ps_tk_new),
        (W6E_IX_SKIP_KERNEL, &ps_sk_new),
    ] {
        assert!(p.max_total_threads_per_threadgroup() >= super::required_threads(n));
    }

    // Exercise production batch-splitting under both full (8192-TMAX) and tight (4096-TMAX) s.isc capacities.
    for &(pos, mt, force_ties, isc_floats) in &[
        (1984usize, 228usize, false, 64 * rs),
        (1984usize, 228usize, false, 64 * 1024),
        (2048usize, 192usize, true, 64 * rs),
        (2048usize, 192usize, true, 64 * 1024),
    ] {
        let n_elig = sparse_eligible_prefix(pos, mt);
        let n_dense = dense_prefix_for(pos, n_elig, topk);
        assert!(n_elig > n_dense);
        let mut rng = Rng(0x61F0_1234 ^ (pos as u64) ^ (cfg.qsa_qh as u64));
        let iq_v: Vec<f32> = (0..mt * ixq)
            .map(|_| if force_ties { 0.25 } else { rng.f32(-0.5, 0.5) })
            .collect();
        let n_pools = (pos + mt) / 4;
        let ik_v: Vec<f32> = (0..n_pools * cfg.idx_hd)
            .map(|i| {
                if force_ties {
                    if (i / cfg.idx_hd) % 7 == 0 {
                        0.5
                    } else {
                        0.25
                    }
                } else {
                    rng.f32(-0.5, 0.5)
                }
            })
            .collect();
        let ctl = [pos as u32, 0u32, 0u32, 0u32];
        let b_iq = buf_from_slice(dev, &iq_v);
        let b_ik = buf_from_slice(dev, &ik_v);
        let b_ctl = buf_from_slice(dev, &ctl);
        let b_isc_ref = zbuf(dev, 64 * rs * 4);
        let b_isc_new = zbuf(dev, isc_floats * 4);
        let b_isel = zbuf(dev, 64 * topk * 4);
        let b_qm_ref = zbuf(dev, qmask_bytes_for(mt).unwrap());
        let b_sk_ref = zbuf(dev, skip_bytes_for(mt).unwrap());
        let w6e_scr = crate::eng::W6eScr {
            on: true,
            mask_rows: mt,
            qmask: Some(zbuf(dev, qmask_bytes_for(mt).unwrap())),
            skip: Some(zbuf(dev, skip_bytes_for(mt).unwrap())),
        };

        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for sub_off in (n_dense..n_elig).step_by(64) {
            let sub_m = (n_elig - sub_off).min(64);
            let t0s = (0..sub_m).find(|&t| (pos + sub_off + t + 1) / 4 > topk);
            if let Some(t0) = t0s {
                let cnt_max = (pos + sub_off + sub_m) / 4;
                e.set_compute_pipeline_state(&ps_sc_ref);
                e.set_buffer(0, Some(&b_iq), (4 * ixq * sub_off) as u64);
                e.set_buffer(1, Some(&b_ik), 0);
                e.set_buffer(2, Some(&b_isc_ref), 0);
                e.set_buffer(3, Some(&b_ctl), 0);
                let cfg_s = [sub_off as u32, sub_m as u32, 0u32, 0u32];
                e.set_bytes(4, 16, cfg_s.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(cnt_max.div_ceil(8) as u64, sub_m.div_ceil(8) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.set_compute_pipeline_state(&ps_tk_ref);
                e.set_buffer(0, Some(&b_isc_ref), (4 * t0 * rs) as u64);
                e.set_buffer(1, Some(&b_isel), (4 * t0 * topk) as u64);
                e.set_buffer(2, Some(&b_ctl), 0);
                let tt0 = (sub_off + t0) as u32;
                let rs_u32 = rs as u32;
                e.set_bytes(3, 4, &tt0 as *const u32 as *const _);
                e.set_bytes(4, 4, &rs_u32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((sub_m - t0) as u64, 1, 1),
                    MTLSize::new(1024, 1, 1),
                );
            }
            e.set_compute_pipeline_state(&ps_mk_ref);
            e.set_buffer(0, Some(&b_isel), 0);
            e.set_buffer(1, Some(&b_qm_ref), 0);
            e.set_buffer(2, Some(&b_sk_ref), 0);
            e.set_buffer(3, Some(&b_ctl), 0);
            let cfg_m = [sub_off as u32, sub_m as u32, sub_off as u32, 0u32];
            e.set_bytes(4, 16, cfg_m.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(sub_m.div_ceil(W6E_BQ) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }

        // Production encode_fused_ix (automatically splits into multiple packed batches when isc_floats is tight).
        let mut fused_dispatches = 0usize;
        super::encode_fused_ix(
            |_| {
                fused_dispatches += 1;
                e
            },
            (Some(&ps_sc_new), Some(&ps_tk_new), Some(&ps_sk_new)),
            &w6e_scr,
            (&b_iq, &b_ik, &b_isc_new, (&b_ctl, 0)),
            pos,
            (n_dense, n_elig),
        );
        if isc_floats == 64 * 1024 {
            assert!(
                fused_dispatches >= 6,
                "{label} expected multi-batch split under tight isc_floats={isc_floats}, got {fused_dispatches}"
            );
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        let b_qm_new = w6e_scr.qmask.as_ref().unwrap();
        let b_sk_new = w6e_scr.skip.as_ref().unwrap();
        let qm_r: &[u32] =
            unsafe { std::slice::from_raw_parts(b_qm_ref.contents() as *const u32, mt * W6E_NPW) };
        let qm_n: &[u32] =
            unsafe { std::slice::from_raw_parts(b_qm_new.contents() as *const u32, mt * W6E_NPW) };
        let sk_r: &[u8] = unsafe {
            std::slice::from_raw_parts(
                b_sk_ref.contents() as *const u8,
                mt.div_ceil(W6E_BQ) * W6E_SKIP_STRIDE,
            )
        };
        let sk_n: &[u8] = unsafe {
            std::slice::from_raw_parts(
                b_sk_new.contents() as *const u8,
                mt.div_ceil(W6E_BQ) * W6E_SKIP_STRIDE,
            )
        };
        let qm_diff: u64 = qm_r
            .iter()
            .zip(qm_n)
            .map(|(a, b)| (a ^ b).count_ones() as u64)
            .sum();
        let sk_diff = sk_r.iter().zip(sk_n).filter(|(a, b)| a != b).count();
        eprintln!(
            "W6L-1 fused IX GPU parity {label:4} pos={pos} mt={mt} ties={force_ties} isc={isc_floats}: dispatches={fused_dispatches} qmask_diff_bits={qm_diff} skip_diff={sk_diff}"
        );
        assert_eq!(qm_diff, 0, "{label} pos={pos} mt={mt} qmask mismatch");
        assert_eq!(sk_diff, 0, "{label} pos={pos} mt={mt} skip mismatch");
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 120 --"]
fn wave6e_h16_gpu_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    run_qsa_parity_for_cfg(&dev, &q, &ModelCfg::qwen4_35b(), "35B");
    run_qsa_parity_for_cfg(&dev, &q, &ModelCfg::qwen38_125b(), "125B");
    run_fused_ix_parity(&dev, &q, &ModelCfg::qwen4_35b(), "35B");
    run_fused_ix_parity(&dev, &q, &ModelCfg::qwen38_125b(), "125B");
    edge::run_fused_ix_cutoff_tie_regression(&dev, &q);
    edge::run_qsa_edge_cases_gpu(&dev, &q);
}
