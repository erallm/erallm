//! Finite-range FP16 MMA boundary Metal GPU tests for Wave 6E-1 / 6J-1 (`wave6e_qsa.metal`):
//! all-masked sparse rows (standalone & warp-shared -> finite 0.0) and eligible sparse prefix of an 8192-crossing request.

use super::{buf_from_slice, gen_sel_pools, read_f32, zbuf, Rng};
use crate::model_cfg::ModelCfg;
use crate::qsa::wave6e::{
    dense_prefix_for, encode_fused_ix, qmask_bytes_for, skip_bytes_for, sparse_eligible_prefix,
    W6E_ATTN_KERNEL, W6E_BQ, W6E_IX_SCORE_KERNEL, W6E_IX_SKIP_KERNEL, W6E_IX_TOPK_MASK_KERNEL,
    W6E_MASK_KERNEL, W6E_NPW, W6E_SKIP_STRIDE,
};
use crate::qsa::wave6e_msl::wave6e_library_src_for;
use metal::*;

fn mk_ps(lib: &Library, dev: &Device, name: &str) -> ComputePipelineState {
    dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
        .unwrap()
}

/// GPU edge-case parity under the finite-range FP16 MMA contract (`mem_2f32b23a`):
/// (1) all-masked sparse rows (both standalone and warp-shared) write exact finite `0.0`,
/// (2) eligible sparse prefix `[8128..8192)` (`n_elig = 64`) of an 8192-boundary-crossing request
/// (`pos = 8128, mt = 128`) matches baseline `k_attn_pf_qsa_g`.
pub(super) fn run_qsa_edge_cases_gpu(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (nq, nkv, hd, rot) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot);
    let (astr, qout, tmax, topk) = (cfg.qsa_astr(), cfg.qsa_out_dim(), 8256usize, 16usize);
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
    let base_lib = dev.new_library_with_source(&base_src, &opts).unwrap();
    let w6e_lib = dev
        .new_library_with_source(&wave6e_library_src_for(&cfg, topk, tmax, false), &opts)
        .unwrap();
    let ps_kvput = mk_ps(&base_lib, dev, "k_qsa_kvput_pf");
    let ps_qsa_g = mk_ps(&base_lib, dev, "k_attn_pf_qsa_g");
    let ps_mask = mk_ps(&w6e_lib, dev, W6E_MASK_KERNEL);
    let ps_w6e = mk_ps(&w6e_lib, dev, W6E_ATTN_KERNEL);

    let kv_bytes = nkv * tmax * hd.max(272) * 4;
    let (b_kc, b_vc) = (zbuf(dev, kv_bytes), zbuf(dev, kv_bytes));
    let nsl_idx = |t: usize, k: usize, m: usize| (k / 1024) * m * 1024 + t * 1024 + (k % 1024);

    // 1. All-masked sparse row (pos=127 standalone + pos=126 warp-shared -> exact finite 0.0).
    {
        let mut rng = Rng(0x6E_A110);
        let qn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let kn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let proj_pre: Vec<f32> = (0..128 * astr).map(|_| rng.f32(-0.5, 0.5)).collect();
        let (b_pre, b_qn, b_kn, b_ctl0) = (
            buf_from_slice(dev, &proj_pre),
            buf_from_slice(dev, &qn),
            buf_from_slice(dev, &kn),
            buf_from_slice(dev, &[0u32; 4]),
        );
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(&ps_kvput);
        for (i, b) in [
            (0, &b_pre),
            (2, &b_kn),
            (3, &b_kc),
            (4, &b_vc),
            (6, &b_ctl0),
        ] {
            e.set_buffer(i, Some(b), 0);
        }
        e.set_bytes(7, 16, [128u32, 0, 0, 0].as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(nkv as u64, 128, 1), MTLSize::new(256, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        for (pos_m, mt_m, masked_row) in [(127usize, 1usize, 0usize), (126usize, 2usize, 1usize)] {
            let b_pm = buf_from_slice(dev, &proj_pre[pos_m * astr..(pos_m + mt_m) * astr]);
            let b_ctlm = buf_from_slice(dev, &[pos_m as u32, 0, 0, 0]);
            let b_sel = buf_from_slice(dev, &vec![999u32; W6E_BQ * topk]);
            let b_qm = zbuf(dev, qmask_bytes_for(W6E_BQ).unwrap());
            let b_sk = zbuf(dev, skip_bytes_for(W6E_BQ).unwrap());
            let og_n = qout.div_ceil(1024) * mt_m * 1024;
            let b_og = buf_from_slice(dev, &vec![f32::NAN; og_n]);
            let cb2 = q.new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            e2.set_compute_pipeline_state(&ps_mask);
            for (i, b) in [(0, &b_sel), (1, &b_qm), (2, &b_sk), (3, &b_ctlm)] {
                e2.set_buffer(i, Some(b), 0);
            }
            e2.set_bytes(4, 16, [0u32, mt_m as u32, 0, 0].as_ptr() as *const _);
            e2.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            e2.set_compute_pipeline_state(&ps_w6e);
            for (i, b) in [
                (0, &b_pm),
                (1, &b_qn),
                (3, &b_kc),
                (4, &b_vc),
                (5, &b_og),
                (6, &b_ctlm),
                (8, &b_qm),
                (9, &b_sk),
            ] {
                e2.set_buffer(i, Some(b), 0);
            }
            e2.set_bytes(
                7,
                16,
                [0u32, mt_m as u32, mt_m as u32, 1u32].as_ptr() as *const _,
            );
            e2.dispatch_thread_groups(MTLSize::new(1, nq as u64, 1), MTLSize::new(256, 1, 1));
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
            let og = read_f32(&b_og, og_n);
            for k in 0..qout {
                assert_eq!(og[nsl_idx(masked_row, k, mt_m)].to_bits(), 0.0f32.to_bits());
            }
        }
    }

    // 2. Eligible sparse prefix [8128..8192) (n_elig=64) of an 8192-boundary-crossing request (pos=8128, mt=128).
    {
        let (pos_b, mt_b) = (8128usize, 128usize);
        let n_elig = sparse_eligible_prefix(pos_b, mt_b);
        assert_eq!(n_elig, 64);
        assert_eq!(dense_prefix_for(pos_b, n_elig, topk), 0);
        let mut rng = Rng(0x6E_8192);
        let qn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let kn: Vec<u16> = (0..hd).map(|_| rng.bf16(0.5, 1.5)).collect();
        let proj_blk: Vec<f32> = (0..256 * astr).map(|_| rng.f32(-0.6, 0.6)).collect();
        let (b_pb, b_qn, b_kn) = (
            buf_from_slice(dev, &proj_blk),
            buf_from_slice(dev, &qn),
            buf_from_slice(dev, &kn),
        );
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for p0 in (0..8256usize).step_by(256) {
            let chunk = 256usize.min(8256 - p0);
            let b_ct = buf_from_slice(dev, &[p0 as u32, 0, 0, 0]);
            e.set_compute_pipeline_state(&ps_kvput);
            for (i, b) in [(0, &b_pb), (2, &b_kn), (3, &b_kc), (4, &b_vc), (6, &b_ct)] {
                e.set_buffer(i, Some(b), 0);
            }
            e.set_bytes(7, 16, [chunk as u32, 0, 0, 0].as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(nkv as u64, chunk as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        let mut isel = vec![0u32; W6E_BQ * topk];
        for r in 0..n_elig {
            let qc = (pos_b + r + 1) / 4;
            let mut s = gen_sel_pools(0x8192 + r as u64, qc, topk);
            s[topk - 1] = (qc - 1) as u32;
            isel[r * topk..(r + 1) * topk].copy_from_slice(&s);
        }
        let b_sel = buf_from_slice(dev, &isel);
        let b_ctlb = buf_from_slice(dev, &[pos_b as u32, 0, 0, 0]);
        let b_qm = zbuf(dev, qmask_bytes_for(n_elig).unwrap());
        let b_sk = zbuf(dev, skip_bytes_for(n_elig).unwrap());
        let og_n = qout.div_ceil(1024) * mt_b * 1024;
        let (b_ref, b_got) = (zbuf(dev, og_n * 4), zbuf(dev, og_n * 4));
        let g_pf = crate::qsa::attn_pf_qsa_g_for(nq, nkv);
        let cb2 = q.new_command_buffer();
        let e2 = cb2.new_compute_command_encoder();
        e2.set_compute_pipeline_state(&ps_qsa_g);
        for (i, b) in [
            (0, &b_pb),
            (1, &b_qn),
            (3, &b_kc),
            (4, &b_vc),
            (5, &b_ref),
            (6, &b_ctlb),
            (8, &b_sel),
        ] {
            e2.set_buffer(i, Some(b), 0);
        }
        e2.set_bytes(
            7,
            16,
            [0u32, mt_b as u32, n_elig as u32, 0].as_ptr() as *const _,
        );
        e2.dispatch_thread_groups(
            MTLSize::new((nq / g_pf) as u64, n_elig as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        e2.set_compute_pipeline_state(&ps_mask);
        for (i, b) in [(0, &b_sel), (1, &b_qm), (2, &b_sk), (3, &b_ctlb)] {
            e2.set_buffer(i, Some(b), 0);
        }
        e2.set_bytes(4, 16, [0u32, n_elig as u32, 0, 0].as_ptr() as *const _);
        e2.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        e2.set_compute_pipeline_state(&ps_w6e);
        for (i, b) in [
            (0, &b_pb),
            (1, &b_qn),
            (3, &b_kc),
            (4, &b_vc),
            (5, &b_got),
            (6, &b_ctlb),
            (8, &b_qm),
            (9, &b_sk),
        ] {
            e2.set_buffer(i, Some(b), 0);
        }
        e2.set_bytes(
            7,
            16,
            [0u32, mt_b as u32, n_elig as u32, 1u32].as_ptr() as *const _,
        );
        e2.dispatch_thread_groups(MTLSize::new(1, nq as u64, 1), MTLSize::new(256, 1, 1));
        e2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();
        assert_eq!(cb2.status(), MTLCommandBufferStatus::Completed);
        let (r, g) = (read_f32(&b_ref, og_n), read_f32(&b_got, og_n));
        let (mut max_abs, mut max_ref) = (0.0f32, 0.0f32);
        for t in 0..n_elig {
            for k in 0..qout {
                let idx = nsl_idx(t, k, mt_b);
                assert!(r[idx].is_finite() && g[idx].is_finite());
                max_abs = max_abs.max((r[idx] - g[idx]).abs());
                max_ref = max_ref.max(r[idx].abs());
            }
        }
        let max_rel = max_abs / max_ref.max(1e-12);
        eprintln!(
            "W6J-1 QSA edge GPU (mem_2f32b23a FP16 contract): all-masked=0 OK, 8192-boundary rel={max_rel:.3e}"
        );
        assert!(
            max_ref > 1e-2 && max_rel < 3e-3,
            "8192-boundary max_rel={max_rel:.3e}"
        );
    }
}

/// Blocker 1 regression (Astra R1 exact cutoff tie): 513 pools, topk=512, all 4 query heads = 1.0,
/// pool 511 has k[0]=1 and k[8,16,...,120]=2^-27 (zeros elsewhere), pool 512 is pool 511 rotated left once,
/// pools 0..510 score higher -> assert 0-ULP score parity, 0-bit qmask/skip diff, and pool 511 wins.
pub(super) fn run_fused_ix_cutoff_tie_regression(dev: &Device, q: &CommandQueue) {
    let cfg = ModelCfg::qwen4_35b();
    let (tmax, topk, pos, mt) = (8192usize, 512usize, 2051usize, 1usize);
    let (rs, n_pools, ixd) = (tmax / 4, 513usize, cfg.idx_hd);
    assert_eq!((pos + 1) / 4, n_pools);
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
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
    let w6e_lib = dev
        .new_library_with_source(&wave6e_library_src_for(&cfg, topk, tmax, false), &opts)
        .unwrap();

    let iq_v = vec![1.0f32; cfg.idx_q_dim()];
    let mut ik_v = vec![0.0f32; n_pools * ixd];
    for b in 0..511 {
        ik_v[b * ixd] = 2.0f32;
    }
    let eps27 = 2.0f32.powi(-27);
    let mut p511 = vec![0.0f32; ixd];
    p511[0] = 1.0f32;
    for m in 1..16 {
        p511[m * 8] = eps27;
    }
    ik_v[511 * ixd..512 * ixd].copy_from_slice(&p511);
    for i in 0..ixd {
        ik_v[512 * ixd + i] = p511[(i + 1) % ixd];
    }

    let b_iq = buf_from_slice(dev, &iq_v);
    let b_ik = buf_from_slice(dev, &ik_v);
    let b_ctl = buf_from_slice(dev, &[pos as u32, 0, 0, 0]);
    let b_isc_ref = zbuf(dev, rs * 4);
    let b_isc_new = zbuf(dev, n_pools * 4);
    let b_isel = zbuf(dev, topk * 4);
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
    e.set_compute_pipeline_state(&mk_ps(&base_lib, dev, "k_ix_score_pf"));
    for (i, b) in [(0, &b_iq), (1, &b_ik), (2, &b_isc_ref), (3, &b_ctl)] {
        e.set_buffer(i, Some(b), 0);
    }
    e.set_bytes(4, 16, [0u32, 1, 0, 0].as_ptr() as *const _);
    e.dispatch_thread_groups(
        MTLSize::new(n_pools.div_ceil(8) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    e.set_compute_pipeline_state(&mk_ps(&base_lib, dev, "k_ix_topk3"));
    for (i, b) in [(0, &b_isc_ref), (1, &b_isel), (2, &b_ctl)] {
        e.set_buffer(i, Some(b), 0);
    }
    let (tt0, rs32) = (0u32, rs as u32);
    e.set_bytes(3, 4, &tt0 as *const u32 as *const _);
    e.set_bytes(4, 4, &rs32 as *const u32 as *const _);
    e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
    e.set_compute_pipeline_state(&mk_ps(&w6e_lib, dev, W6E_MASK_KERNEL));
    for (i, b) in [(0, &b_isel), (1, &b_qm_ref), (2, &b_sk_ref), (3, &b_ctl)] {
        e.set_buffer(i, Some(b), 0);
    }
    e.set_bytes(4, 16, [0u32, 1, 0, 0].as_ptr() as *const _);
    e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));

    let ps_sc_new = mk_ps(&w6e_lib, dev, W6E_IX_SCORE_KERNEL);
    let ps_tk_new = mk_ps(&w6e_lib, dev, W6E_IX_TOPK_MASK_KERNEL);
    let ps_sk_new = mk_ps(&w6e_lib, dev, W6E_IX_SKIP_KERNEL);
    encode_fused_ix(
        |_| e,
        (Some(&ps_sc_new), Some(&ps_tk_new), Some(&ps_sk_new)),
        &w6e_scr,
        (&b_iq, &b_ik, &b_isc_new, (&b_ctl, 0)),
        pos,
        (0, 1),
    );
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

    let sc_r = read_f32(&b_isc_ref, n_pools);
    let sc_n = read_f32(&b_isc_new, n_pools);
    for b in 0..n_pools {
        assert_eq!(
            sc_r[b].to_bits(),
            sc_n[b].to_bits(),
            "cutoff tie score bit mismatch at pool {b}: ref={:#010x} new={:#010x}",
            sc_r[b].to_bits(),
            sc_n[b].to_bits()
        );
    }
    let qm_r = unsafe { std::slice::from_raw_parts(b_qm_ref.contents() as *const u32, W6E_NPW) };
    let qm_n = unsafe {
        std::slice::from_raw_parts(
            w6e_scr.qmask.as_ref().unwrap().contents() as *const u32,
            W6E_NPW,
        )
    };
    let sk_r =
        unsafe { std::slice::from_raw_parts(b_sk_ref.contents() as *const u8, W6E_SKIP_STRIDE) };
    let sk_n = unsafe {
        std::slice::from_raw_parts(
            w6e_scr.skip.as_ref().unwrap().contents() as *const u8,
            W6E_SKIP_STRIDE,
        )
    };
    assert_eq!(qm_r, qm_n, "cutoff tie qmask mismatch");
    assert_eq!(sk_r, sk_n, "cutoff tie skip mismatch");
    let bit = |qm: &[u32], p: usize| (qm[p / 32] >> (p % 32)) & 1;
    assert_eq!(bit(qm_r, 511), 1, "reference must select pool 511");
    assert_eq!(bit(qm_r, 512), 0, "reference must drop pool 512");
    assert_eq!(bit(qm_n, 511), 1, "fused must select pool 511");
    assert_eq!(bit(qm_n, 512), 0, "fused must drop pool 512");
    eprintln!(
        "W6L-1 cutoff tie GPU regression: sc[511]={:#010x} sc[512]={:#010x} pool511=1 pool512=0 qmask_diff=0",
        sc_n[511].to_bits(),
        sc_n[512].to_bits()
    );
}

fn gpu_cb_ms(cb: &CommandBufferRef) -> f64 {
    use metal::foreign_types::ForeignTypeRef;
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    let obj = cb.as_ptr() as *mut Object;
    let (a, b): (f64, f64) = unsafe { (msg_send![obj, GPUStartTime], msg_send![obj, GPUEndTime]) };
    (b - a) * 1e3
}

#[test]
#[ignore = "Metal GPU timing bench; run under qrun.sh gpu --timeout 120 --"]
fn wave6l1_ix_gpu_timing() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let cfg = ModelCfg::qwen4_35b();
    let (tmax, topk, ixq) = (8192usize, 512usize, cfg.idx_q_dim());
    let rs = tmax / 4;
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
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
    let w6e_lib = dev
        .new_library_with_source(&wave6e_library_src_for(&cfg, topk, tmax, false), &opts)
        .unwrap();
    let (ps_sc_ref, ps_tk_ref) = (
        mk_ps(&base_lib, &dev, "k_ix_score_pf"),
        mk_ps(&base_lib, &dev, "k_ix_topk3"),
    );
    let (ps_mk_ref, ps_sc_new, ps_tk_new, ps_sk_new) = (
        mk_ps(&w6e_lib, &dev, W6E_MASK_KERNEL),
        mk_ps(&w6e_lib, &dev, W6E_IX_SCORE_KERNEL),
        mk_ps(&w6e_lib, &dev, W6E_IX_TOPK_MASK_KERNEL),
        mk_ps(&w6e_lib, &dev, W6E_IX_SKIP_KERNEL),
    );
    let (mt, isc_floats) = (4096usize, 64 * 8192usize);
    let mut rng = Rng(0x61F0_7117);
    let b_iq = buf_from_slice(
        &dev,
        &(0..mt * ixq)
            .map(|_| rng.f32(-0.5, 0.5))
            .collect::<Vec<_>>(),
    );
    let b_ik = buf_from_slice(
        &dev,
        &(0..(tmax / 4) * cfg.idx_hd)
            .map(|_| rng.f32(-0.5, 0.5))
            .collect::<Vec<_>>(),
    );
    let b_isc_ref = zbuf(&dev, 64 * rs * 4);
    let b_isc_new = zbuf(&dev, isc_floats * 4);
    let b_isel = zbuf(&dev, 64 * topk * 4);
    let (b_qm_ref, b_sk_ref) = (
        zbuf(&dev, qmask_bytes_for(mt).unwrap()),
        zbuf(&dev, skip_bytes_for(mt).unwrap()),
    );
    let w6e_scr = crate::eng::W6eScr {
        on: true,
        mask_rows: mt,
        qmask: Some(zbuf(&dev, qmask_bytes_for(mt).unwrap())),
        skip: Some(zbuf(&dev, skip_bytes_for(mt).unwrap())),
    };
    for &(label, pos) in &[("pp4k_0", 0usize), ("pp4k_4096", 4096usize)] {
        let n_elig = sparse_eligible_prefix(pos, mt);
        let n_dense = dense_prefix_for(pos, n_elig, topk);
        let b_ctl = buf_from_slice(&dev, &[pos as u32, 0, 0, 0]);
        let run_ref = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            for sub_off in (n_dense..n_elig).step_by(64) {
                let sub_m = (n_elig - sub_off).min(64);
                let t0s = (0..sub_m).find(|&t| (pos + sub_off + t + 1) / 4 > topk);
                if let Some(t0) = t0s {
                    let cnt_max = (pos + sub_off + sub_m) / 4;
                    e.set_compute_pipeline_state(&ps_sc_ref);
                    for (i, b, o) in [
                        (0, &b_iq, (4 * ixq * sub_off) as u64),
                        (1, &b_ik, 0),
                        (2, &b_isc_ref, 0),
                        (3, &b_ctl, 0),
                    ] {
                        e.set_buffer(i, Some(b), o);
                    }
                    e.set_bytes(
                        4,
                        16,
                        [sub_off as u32, sub_m as u32, 0, 0].as_ptr() as *const _,
                    );
                    e.dispatch_thread_groups(
                        MTLSize::new(cnt_max.div_ceil(8) as u64, sub_m.div_ceil(8) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    e.set_compute_pipeline_state(&ps_tk_ref);
                    for (i, b, o) in [
                        (0, &b_isc_ref, (4 * t0 * rs) as u64),
                        (1, &b_isel, (4 * t0 * topk) as u64),
                        (2, &b_ctl, 0),
                    ] {
                        e.set_buffer(i, Some(b), o);
                    }
                    let (tt0, rs32) = ((sub_off + t0) as u32, rs as u32);
                    e.set_bytes(3, 4, &tt0 as *const u32 as *const _);
                    e.set_bytes(4, 4, &rs32 as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new((sub_m - t0) as u64, 1, 1),
                        MTLSize::new(1024, 1, 1),
                    );
                }
                e.set_compute_pipeline_state(&ps_mk_ref);
                for (i, b) in [(0, &b_isel), (1, &b_qm_ref), (2, &b_sk_ref), (3, &b_ctl)] {
                    e.set_buffer(i, Some(b), 0);
                }
                e.set_bytes(
                    4,
                    16,
                    [sub_off as u32, sub_m as u32, sub_off as u32, 0].as_ptr() as *const _,
                );
                e.dispatch_thread_groups(
                    MTLSize::new(sub_m.div_ceil(W6E_BQ) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            gpu_cb_ms(cb)
        };
        let run_new = || {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            encode_fused_ix(
                |_| e,
                (Some(&ps_sc_new), Some(&ps_tk_new), Some(&ps_sk_new)),
                &w6e_scr,
                (&b_iq, &b_ik, &b_isc_new, (&b_ctl, 0)),
                pos,
                (n_dense, n_elig),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            gpu_cb_ms(cb)
        };
        for _ in 0..3 {
            let _ = run_ref();
            let _ = run_new();
        }
        let (mut tr, mut tn) = (Vec::with_capacity(11), Vec::with_capacity(11));
        for _ in 0..11 {
            tr.push(run_ref());
            tn.push(run_new());
        }
        tr.sort_by(|a, b| a.total_cmp(b));
        tn.sort_by(|a, b| a.total_cmp(b));
        let (mr, mn) = (tr[5], tn[5]);
        eprintln!(
            "W6L-1 IX timing {label:9} (sparse={}..{}): ref={mr:.3}ms fused={mn:.3}ms ({:.2}x) | 10-layer: ref={:.2}ms fused={:.2}ms",
            n_dense, n_elig, mr / mn, mr * 10.0, mn * 10.0
        );
    }
}
