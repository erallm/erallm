use super::*;

/// default (Q38_MOE_FRT=0 disables): routed experts of the main layers stay in MLX nibble order at load and are converted on the GPU to Track 9's
/// SEP layout (moe_frt.rs, sep_convert); the MTP head keeps the A4 layout
pub fn moe_sep(name: &str) -> bool {
    std::env::var("Q38_MOE_FRT")
        .map(|v| v != "0")
        .unwrap_or(true)
        && name.contains("model.layers.")
        && name.contains("switch_mlp")
}

/// convert every SEP layer's egu / ed (MLX layout in the arena) to SEP in place: GPU kernel into a scratch buffer + blit back
/// Q38_HC2 (default on, Q38_HC2=0 disables; not with the megakernel): Track 10 2-dispatch HC
pub fn hc2_on() -> bool {
    std::env::var("Q38_HC2").map(|v| v != "0").unwrap_or(true) && !crate::run::mega_on()
}
/// 8-bit matrix (n rows x k, stored as k / w K-slices [sl][n][w] with sb [sl][n][w/64]; w = k: row-major) in place ->
/// chunk-major q [k/16][n] x 16 bytes, sb [k/64][n]
fn cm16(a: &mut Arena, m: &M, n: usize, k: usize, w: usize) {
    let (gw, ng) = (w / 64, k / 64);
    let q = unsafe { std::slice::from_raw_parts_mut(a.ptr.add(m.q as usize), n * k) };
    let sb =
        unsafe { std::slice::from_raw_parts_mut(a.ptr.add(m.sb as usize) as *mut u32, n * ng) };
    let (q0, s0) = (q.to_vec(), sb.to_vec());
    for r in 0..n {
        for kk in (0..k).step_by(16) {
            let (sl, j) = (kk / w, kk % w);
            let src = (sl * n + r) * w + j;
            q[((kk / 16) * n + r) * 16..((kk / 16) * n + r + 1) * 16]
                .copy_from_slice(&q0[src..src + 16]);
            if kk % 64 == 0 {
                sb[(kk / 64) * n + r] = s0[(sl * n + r) * gw + j / 64];
            }
        }
    }
}

/// Q38_HC2MMA: the K-sliced 8-bit HC matrix -> row-major -> the k_mma8 tile order (mma8::repack), s|b row-major [n][k / 64]
/// (Radar R41 q38_hc2_a8_mma8.metal layout; lossless reorder)
fn hc_mma8(a: &mut Arena, m: &M, n: usize, k: usize, w: usize) {
    let (gw, ng) = (w / 64, k / 64);
    let q = unsafe { std::slice::from_raw_parts_mut(a.ptr.add(m.q as usize), n * k) };
    let sb =
        unsafe { std::slice::from_raw_parts_mut(a.ptr.add(m.sb as usize) as *mut u32, n * ng) };
    let (mut q_rm, mut sb_rm) = (vec![0u8; n * k], vec![0u32; n * ng]);
    for r in 0..n {
        for sl in 0..k / w {
            q_rm[r * k + sl * w..r * k + (sl + 1) * w]
                .copy_from_slice(&q[(sl * n + r) * w..(sl * n + r + 1) * w]);
            sb_rm[r * ng + sl * gw..r * ng + (sl + 1) * gw]
                .copy_from_slice(&sb[(sl * n + r) * gw..(sl * n + r + 1) * gw]);
        }
    }
    q.copy_from_slice(&crate::mma8::repack(&q_rm, n, k));
    sb.copy_from_slice(&sb_rm);
}

/// Q38_GDN=f32r4 (default) | f32r8 (lossless, bit-identical to k_gdn_step) | r1 (original) | f16w (fp16 state + Weyl dither, RPW 4 / M=2: 8):
/// (variant, RPW at M = 1, RPW at M = 2)
pub fn gdn_mode() -> Option<(String, usize, usize)> {
    // default f32r4 (bit-identical, clean gen +1.6% on FRT3HT); Q38_GDN=r1: the original 1536-TG k_gdn_step
    let m = std::env::var("Q38_GDN").unwrap_or_else(|_| "f32r4".into());
    if crate::run::mega_on() {
        assert!(
            std::env::var("Q38_GDN").is_err(),
            "Q38_GDN: not with the megakernel"
        );
        return None;
    }
    let r = match m.as_str() {
        "f32r4" => ("fp32", 4, 4),
        "f32r8" => ("fp32", 8, 8),
        "f16w" => ("fp16_weyl", 4, 8),
        "r1" => return None,
        _ => panic!("Q38_GDN={m}"),
    };
    Some((r.0.to_string(), r.1, r.2))
}

/// Q38_MOE_MMA4=1: Radar R45 routed experts on 4-bit dequant -> simdgroup MMA8 (q38_moe_4bit_mma8.metal) for every M
/// (single stream, MTP, bgen; per-token columns independent: batch == single stream). Load-time layout (fixed per process)
pub fn moe_mma4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("Q38_MOE_MMA4")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

pub fn sep_convert(dev: &Device, q: &CommandQueueRef, layers: &[&Layer]) {
    let ls: Vec<&&Layer> = layers.iter().filter(|l| l.sep && l.egu.bits == 4).collect(); // FRT3 experts: loaded in their final layout
    if ls.is_empty() {
        return;
    }
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    if moe_mma4_on() {
        // MLX aff4 -> Wp4 [E][N/8][K/64][32] uint2 (mma8 fragment order) + sbo [E][N/8][K/64][8]: same byte counts
        let lib = dev
            .new_library_with_source(
                include_str!("../../../shaders/q38_moe_4bit_mma8.metal"),
                &opts,
            )
            .unwrap_or_else(|e| panic!("MMA4 MSL: {e}"));
        let ps = dev
            .new_compute_pipeline_state_with_function(
                &lib.get_function("k_mma4_repack", None).unwrap(),
            )
            .unwrap();
        let (qb, sbb) = (ne() * 1280 * 1280, ne() * 1280 * 40 * 4);
        let tq = dev.new_buffer(qb as u64, MTLResourceOptions::StorageModePrivate);
        let ts = dev.new_buffer(sbb as u64, MTLResourceOptions::StorageModePrivate);
        for l in ls {
            for (m, nr, k) in [(&l.egu, 1280usize, 2560usize), (&l.ed, 2560, 640)] {
                let (qbytes, sbytes) = (ne() * nr * k / 2, ne() * nr * k / 64 * 4);
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&ps);
                e.set_buffer(0, Some(&l.a), m.q);
                e.set_buffer(1, Some(&l.a), m.sb);
                e.set_buffer(2, Some(&tq), 0);
                e.set_buffer(3, Some(&ts), 0);
                let dims = [ne() as u32, nr as u32, k as u32, 0];
                e.set_bytes(4, 16, dims.as_ptr() as *const _);
                let lanes = ne() * (nr / 8) * (k / 64) * 32;
                e.dispatch_thread_groups(
                    MTLSize::new(lanes.div_ceil(256) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
                e.end_encoding();
                let b = cb.new_blit_command_encoder();
                b.copy_from_buffer(&tq, 0, &l.a, m.q, qbytes as u64);
                b.copy_from_buffer(&ts, 0, &l.a, m.sb, sbytes as u64);
                b.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
        }
        return;
    }
    let src = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}{}",
        crate::moe_frt::sep_conv("k_sep_egu", 1280, 2560),
        crate::moe_frt::sep_conv("k_sep_ed", 2560, 640)
    );
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("sep MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let (pe, pd) = (pso("k_sep_egu"), pso("k_sep_ed"));
    let (qb, sbb) = (ne() * 1280 * 1280, ne() * 1280 * 40 * 4); // egu (largest) bytes of q and of sb
    let tq = dev.new_buffer(qb as u64, MTLResourceOptions::StorageModePrivate);
    let ts = dev.new_buffer(sbb as u64, MTLResourceOptions::StorageModePrivate);
    for l in ls {
        for (m, ps, nr, k) in [(&l.egu, &pe, 1280usize, 2560usize), (&l.ed, &pd, 2560, 640)] {
            let rows = ne() * nr;
            let (qbytes, sbytes) = (rows * k / 2, rows * k / 64 * 4);
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(ps);
            e.set_buffer(0, Some(&l.a), m.q);
            e.set_buffer(1, Some(&l.a), m.sb);
            e.set_buffer(2, Some(&tq), 0);
            e.set_buffer(3, Some(&ts), 0);
            let r = rows as u32;
            e.set_bytes(4, 4, &r as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((rows * k / 32).div_ceil(256) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            e.end_encoding();
            let b = cb.new_blit_command_encoder();
            b.copy_from_buffer(&tq, 0, &l.a, m.q, qbytes as u64);
            b.copy_from_buffer(&ts, 0, &l.a, m.sb, sbytes as u64);
            b.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
    }
}

pub(super) fn zbuf(dev: &Device, bytes: usize) -> Buffer {
    let b = dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, bytes.max(16)) };
    b
}

pub fn load_layer(dev: &Device, ld: &Loader, l: usize, cfg: &serde_json::Value) -> Layer {
    load_layer_at(
        dev,
        ld,
        &format!("{PFX}{l}."),
        l,
        cfg["layer_types"][l].as_str().unwrap() == "linear_attention",
    )
}

/// one decoder layer from tensor prefix `p` (main layers: PFX + l; the MTP head: language_model.mtp.layers.0.)
pub fn load_layer_at(dev: &Device, ld: &Loader, p: &str, l: usize, linear: bool) -> Layer {
    let cfg = crate::model_cfg::global_cfg();
    let (d, h, hc_lr, sh_i) = (cfg.d, cfg.h(), cfg.hc_lr, cfg.sh_inter);
    let p = p.to_string();
    let names: Vec<&String> = ld.st.t.keys().filter(|k| k.starts_with(&p)).collect();
    // Step 2 FRT3 experts: the checkpoint's switch_mlp tensors (if any) are not loaded; the overlay's experts + 2 sign vectors are
    let stq_moe = ld.has_stq_moe(&format!("{p}mlp."));
    let moe3 = !stq_moe && ld.has_moe3(&format!("{p}mlp."));
    let sw = format!("{p}mlp.switch_mlp.");
    let stq_plan = stq_moe.then(|| {
        crate::stq::moe_layer_plan_from_store_cfg(ld.st, &sw, l, p.contains(".mtp."), cfg)
            .unwrap_or_else(|e| panic!("stq moe plan {sw}: {e}"))
    });
    // R78 Q38_MOE_PE: a per-expert mixed main layer (its experts from the 3 / 4 / 5 exports, moe_pe::load_pe)
    let pe = moe3 && p.starts_with(PFX) && l < cfg.nl && crate::moe_pe::pe_layer(l);
    let cap: usize = names
        .iter()
        .filter(|k| !(moe3 && k.starts_with(&sw)))
        .map(|k| ld.bytes_of(k) + 256)
        .sum::<usize>()
        + 4096
        + if stq_moe {
            2 * cfg.ne * std::mem::size_of::<crate::stq::StqExpertMeta>() + 65536
        } else {
            0
        }
        + if pe {
            crate::moe_pe::pe_bytes(l, ne())
        } else if moe3 {
            ld.ov3_bytes(&sw) + (d + cfg.inter) * 4 + 512 + 2 * (8192 + 256)
        } else {
            0
        }
        + ld.ov3_orphan_bytes(&p, &sw)
        + ld.rtr16_bytes(&format!("{p}mlp.gate.weight"));
    let mut a = Arena::new(dev, cap);
    let s = |n: &str| format!("{p}{n}");
    let hc = |a: &mut Arena, w: &str| {
        let mut hcw = HcW {
            down: ld.mat_any_shaped(
                a,
                &[s(&format!("{w}.input_mix_weight_down"))],
                &[(hc_lr, h)],
                Some(1024),
            ),
            up: ld.mat_any_shaped(
                a,
                &[s(&format!("{w}.input_mix_weight_up"))],
                &[(h, hc_lr)],
                None,
            ),
            norm: ld.raw(a, &s(&format!("{w}.hc_norm.weight"))),
            inj: ld.raw(a, &s(&format!("{w}.block_inject_weight.weight"))),
            cm: false,
        };
        // Track 10 HC 5->2: the 8-bit down / up re-laid chunk-major for k_hc2_*_a8 (the old 5-kernel path cannot read it)
        // zero-centred norms (Recipe B) stay on the generic HC path: the HC2 / MMA8 kernels read folded `bf16(1 + w)` gammas
        if hc2_on()
            && !cfg.norm_zero_centred
            && hcw.down.bits == 8
            && hcw.up.bits == 8
            && !hcw.down.fr
            && !hcw.up.fr
        {
            assert!(
                hcw.down.n == hc_lr && hcw.down.k == 1024 && hcw.up.n == h && hcw.up.k == hc_lr,
                "hc2 shape mismatch: down ({},{}) up ({},{}) vs hc_lr={hc_lr} h={h}",
                hcw.down.n,
                hcw.down.k,
                hcw.up.n,
                hcw.up.k
            );
            if hc2mma_on() {
                hc_mma8(a, &hcw.down, hc_lr, h, 1024);
                hc_mma8(a, &hcw.up, h, hc_lr, hc_lr);
            } else {
                cm16(a, &hcw.down, hc_lr, h, 1024);
                cm16(a, &hcw.up, h, hc_lr, hc_lr);
            }
            hcw.cm = true;
        }
        hcw
    };
    let ha = hc(&mut a, "attn_hyper_connection");
    let hm = hc(&mut a, "mlp_hyper_connection");
    let (mut stq_gdn, mut stq_attn) = (None, None);
    let mix = if linear {
        let la = |n: &str| s(&format!("linear_attn.{n}"));
        // GDN a | b: one [gdn_vh, d] row block each (raw BF16 parts are shape-checked per part)
        let gab_shapes = [(cfg.gdn_vh, d), (cfg.gdn_vh, d)];
        let (inp, ab, out) = if ld.has_trunk(&la("in_proj_qkv")) {
            stq_gdn = Some(StqMixGdn {
                qkv: ld.stq_mat(&mut a, &la("in_proj_qkv"), (d, cfg.gdn_ch())),
                z: ld.stq_mat(&mut a, &la("in_proj_z"), (d, cfg.gdn_vd())),
                out: ld.stq_mat(&mut a, &la("out_proj"), (cfg.gdn_vd(), d)),
            });
            (
                M::empty(),
                Some(ld.mat_shaped(
                    &mut a,
                    &[la("in_proj_a"), la("in_proj_b")],
                    &gab_shapes,
                    None,
                )),
                M::empty(),
            )
        } else {
            // route A: qkv|z 3-bit (FRT), a|b stay 8-bit (gab, written after them into proj) unless exported too
            let (inp, ab) = if ld.has3(&la("in_proj_qkv")) && !ld.has3(&la("in_proj_a")) {
                (
                    ld.mat3(&mut a, &[la("in_proj_qkv"), la("in_proj_z")]),
                    Some(ld.mat_shaped(
                        &mut a,
                        &[la("in_proj_a"), la("in_proj_b")],
                        &gab_shapes,
                        None,
                    )),
                )
            } else {
                (
                    ld.mat_any(
                        &mut a,
                        &[
                            la("in_proj_qkv"),
                            la("in_proj_z"),
                            la("in_proj_a"),
                            la("in_proj_b"),
                        ],
                        None,
                    ),
                    None,
                )
            };
            let out = ld.mat_any(&mut a, &[la("out_proj")], Some(1024));
            (inp, ab, out)
        };
        let (cw, al, dt, nw) = (
            ld.raw(&mut a, &la("conv1d.weight")),
            ld.raw(&mut a, &la("A_log")),
            ld.raw(&mut a, &la("dt_bias")),
            ld.raw(&mut a, &la("norm.weight")),
        );
        let gs_b = cfg.gdn_state_bytes();
        let gcs_b = 3 * cfg.gdn_ch() * 4;
        Mix::Gdn {
            inp,
            ab,
            out,
            cw,
            al,
            dt,
            nw,
            sc: zbuf(dev, gs_b),
            sc2: zbuf(dev, if MMAX >= 3 { gs_b } else { 4 }),
            sf: zbuf(dev, gs_b),
            cs: std::array::from_fn(|_| zbuf(dev, gcs_b)),
            fb: std::array::from_fn(|_| {
                zbuf(
                    dev,
                    if MMAX >= 3 {
                        MMAX * cfg.gdn_ft() * 4
                    } else {
                        4
                    },
                )
            }),
        }
    } else {
        let sa = |n: &str| s(&format!("self_attn.{n}"));
        let (inp, out) = if ld.has_trunk(&sa("q_proj")) {
            stq_attn = Some(StqMixAttn {
                q: ld.stq_mat(&mut a, &sa("q_proj"), (d, cfg.qsa_qrows())),
                k: ld.stq_mat(&mut a, &sa("k_proj"), (d, cfg.qsa_kvrows())),
                v: ld.stq_mat(&mut a, &sa("v_proj"), (d, cfg.qsa_kvrows())),
                out: ld.stq_mat(&mut a, &sa("o_proj"), (cfg.qsa_out_dim(), d)),
            });
            (M::empty(), M::empty())
        } else {
            (
                ld.mat_any(&mut a, &[sa("q_proj"), sa("k_proj"), sa("v_proj")], None),
                ld.mat_any(&mut a, &[sa("o_proj")], Some(1024)),
            )
        };
        let (qn, kn) = (
            ld.raw(&mut a, &sa("q_norm.weight")),
            ld.raw(&mut a, &sa("k_norm.weight")),
        );
        // Q38_QSA_MTPHEAD=0 (debug): the MTP head layer (index cfg.nl) attends densely
        let ix = if crate::qsa::qsa_on()
            && !(l == cfg.nl
                && std::env::var("Q38_QSA_MTPHEAD")
                    .map(|v| v == "0")
                    .unwrap_or(false))
        {
            let ip = |n: &str| sa(&format!("indexer.{n}"));
            let ix_out = cfg.idx_qk_out();
            ld.assert_single_tensor_family(&ip("index_qk_proj"));
            if ld.has_trunk(&ip("index_qk_proj")) {
                Some(IxW {
                    w: 0,
                    s: 0,
                    b: 0,
                    sb: 0,
                    gs: 0,
                    stq: Some(ld.stq_mat(&mut a, &ip("index_qk_proj"), (d, ix_out))),
                    qn: ld.raw(&mut a, &ip("q_layernorm.weight")),
                    kn: ld.raw(&mut a, &ip("k_layernorm.weight")),
                })
            } else {
                let (in_n, in_k, in_bits, in_gs) = ld.meta(&ip("index_qk_proj"), false);
                assert_eq!(
                    (in_n, in_k, in_bits),
                    (ix_out, d, 8),
                    "index_qk_proj: 8-bit [{ix_out}, {d}] expected"
                );
                if in_gs == 128 {
                    let im = ld.mat(&mut a, &[ip("index_qk_proj")], false, None);
                    Some(IxW {
                        w: im.q,
                        s: 0,
                        b: 0,
                        sb: im.sb,
                        gs: 128,
                        stq: None,
                        qn: ld.raw(&mut a, &ip("q_layernorm.weight")),
                        kn: ld.raw(&mut a, &ip("k_layernorm.weight")),
                    })
                } else {
                    assert_eq!(
                        (
                            ld.bytes_of(&ip("index_qk_proj.weight")),
                            ld.bytes_of(&ip("index_qk_proj.scales"))
                        ),
                        (ix_out * d, ix_out * (d / 64) * 2),
                        "index_qk_proj: 8-bit g64 [{ix_out}, {d}] expected"
                    );
                    Some(IxW {
                        w: ld.raw(&mut a, &ip("index_qk_proj.weight")),
                        s: ld.raw(&mut a, &ip("index_qk_proj.scales")),
                        b: ld.raw(&mut a, &ip("index_qk_proj.biases")),
                        sb: 0,
                        gs: 64,
                        stq: None,
                        qn: ld.raw(&mut a, &ip("q_layernorm.weight")),
                        kn: ld.raw(&mut a, &ip("k_layernorm.weight")),
                    })
                }
            }
        } else {
            None
        };
        Mix::Attn {
            inp,
            out,
            qn,
            kn,
            kc: zbuf(dev, kv_bytes_layer(l)),
            vc: zbuf(dev, kv_bytes_layer(l)),
            ix,
            ik: zbuf(dev, ik_bytes()),
            ixr: zbuf(dev, IXR_BYTES),
        }
    };
    let m = |n: &str| s(&format!("mlp.{n}"));
    // router | shared gate | shared up as one GEMV, unless the shared expert is STQ or 4-bit (router stays separate: rtr)
    let r16 = ld.rtr16(&mut a, &m("gate.weight"));
    if r16.is_none() && ld.st.t.contains_key(&m("gate.weight")) {
        assert_ne!(
            ld.info(&m("gate.weight")).dtype,
            "BF16",
            "{}: BF16 router in the checkpoint with Q38_RTR_BF16=0 (its 8-bit scales do not match)",
            m("gate")
        );
    }
    let (rsh, rtr, sdn, stq_shx) = if ld.has_trunk(&m("shared_expert.gate_proj")) {
        assert!(
            stq_moe,
            "{}: STQ/raw BF16 shared_expert requires STQ routed MoE experts",
            m("shared_expert")
        );
        let r = r16.unwrap_or_else(|| {
            panic!(
                "{}: STQ/raw BF16 shared_expert requires BF16 router ({}gate.weight)",
                m("shared_expert"),
                m("")
            )
        });
        let shx = StqShx {
            gate: ld.stq_mat(&mut a, &m("shared_expert.gate_proj"), (d, sh_i)),
            up: ld.stq_mat(&mut a, &m("shared_expert.up_proj"), (d, sh_i)),
            down: ld.stq_mat(&mut a, &m("shared_expert.down_proj"), (sh_i, d)),
        };
        let raw_shx = shx.gate.is_raw() || shx.up.is_raw() || shx.down.is_raw();
        assert!(
            !raw_shx || (shx.gate.is_raw() && shx.up.is_raw() && shx.down.is_raw()),
            "{}: shared_expert gate/up/down cannot mix raw BF16 and STQ",
            m("shared_expert")
        );
        (M::empty(), Some(r), M::empty(), Some(shx))
    } else {
        let (rsh, rtr) = if let Some(r) = r16 {
            (
                ld.mat_any(
                    &mut a,
                    &[m("shared_expert.gate_proj"), m("shared_expert.up_proj")],
                    None,
                ),
                Some(r),
            )
        } else if {
            let (mg, ms) = (
                ld.meta(&m("gate"), false),
                ld.meta(&m("shared_expert.gate_proj"), false),
            );
            (mg.2, mg.3) == (ms.2, ms.3)
        } && !rtn4(&m("shared_expert.gate_proj"))
            && !ld.has3(&m("shared_expert.gate_proj"))
        {
            (
                ld.mat(
                    &mut a,
                    &[
                        m("gate"),
                        m("shared_expert.gate_proj"),
                        m("shared_expert.up_proj"),
                    ],
                    false,
                    None,
                ),
                None,
            )
        } else {
            let r = ld.mat(&mut a, &[m("gate")], false, None);
            (
                ld.mat_any(
                    &mut a,
                    &[m("shared_expert.gate_proj"), m("shared_expert.up_proj")],
                    None,
                ),
                Some(r),
            )
        };
        let sdn = ld.mat_any(&mut a, &[m("shared_expert.down_proj")], None);
        (rsh, rtr, sdn, None)
    };
    let mut pel = None;
    let mut stq_pe = None;
    let (egu, ed) = if let Some(plan) = &stq_plan {
        stq_pe = Some(ld.stq_moe(&mut a, plan));
        (M::empty(), M::empty())
    } else if moe3 {
        assert!(!moe_mma4_on() && !bmoe_on() && !crate::moe_bpu::bpu_on() && crate::moe_frt::moe_planes().is_none() && !crate::run::mega_on(),
            "FRT3 experts: the default SEP path only (no Q38_MOE_MMA4 / Q38_BMOE / Q38_BPU / Q38_MOE_PLANES / Q38_MEGA)");
        if pe {
            let (g, d_, x) = crate::moe_pe::load_pe(&mut a, &m(""), l, ne());
            pel = Some(x);
            (g, d_)
        } else {
            ld.moe3(&mut a, &m(""), ne())
        }
    } else {
        (
            ld.mat_gu(
                &mut a,
                &m("switch_mlp.gate_proj"),
                &m("switch_mlp.up_proj"),
                ne(),
                cfg.inter,
            ),
            ld.mat(&mut a, &[m("switch_mlp.down_proj")], true, None),
        )
    };
    let sgw = ld.raw(&mut a, &m("shared_expert_gate.weight"));
    let pp = |n: &str| s(&format!("ple.{n}"));
    ld.assert_single_tensor_family(&pp("key_proj"));
    ld.assert_single_tensor_family(&pp("value_proj"));
    let has_stq_any = |base: &str| {
        ld.st.t.contains_key(&format!("{base}.trellis"))
            || ld.st.t.contains_key(&format!("{base}.suh"))
            || ld.st.t.contains_key(&format!("{base}.svh"))
    };
    let has_proj_any =
        |base: &str| ld.st.t.contains_key(&format!("{base}.weight")) || has_stq_any(base);
    let (has_pk, has_pv) = (
        has_proj_any(&pp("key_proj")),
        has_proj_any(&pp("value_proj")),
    );
    assert_eq!(
        has_pk,
        has_pv,
        "{}: asymmetric PLE key_proj/value_proj presence",
        s("ple")
    );
    let ple = if has_pk {
        let (k_stq, v_stq) = (has_stq_any(&pp("key_proj")), has_stq_any(&pp("value_proj")));
        assert_eq!(
            k_stq,
            v_stq,
            "{}: PLE key_proj and value_proj cannot mix STQ and non-STQ families",
            s("ple")
        );
        let (kv, stq_kv) = if k_stq {
            (
                M::empty(),
                Some((
                    ld.stq_mat(&mut a, &pp("key_proj"), (d, cfg.h())),
                    ld.stq_mat(&mut a, &pp("value_proj"), (d, d)),
                )),
            )
        } else {
            (
                ld.mat_any_shaped(
                    &mut a,
                    &[pp("key_proj"), pp("value_proj")],
                    &[(cfg.h(), d), (d, d)],
                    None,
                ),
                None,
            )
        };
        Some(PleW {
            kv,
            stq_kv,
            nk: ld.raw(&mut a, &pp("norm_key.weight")),
            nq: ld.raw(&mut a, &pp("norm_query.weight")),
            nc: ld.raw(&mut a, &pp("norm_conv.weight")),
            cw: ld.raw(&mut a, &pp("conv1d.weight")),
        })
    } else {
        None
    };
    if stq_pe.is_none() {
        assert_eq!(
            (egu.n, egu.k, ed.n, ed.k),
            (ne() * 2 * cfg.inter, cfg.d, ne() * cfg.d, cfg.inter)
        );
    }
    let sep = stq_pe.is_some() || moe3 || moe_sep(&m("switch_mlp.down_proj"));
    if a8_mma_on() {
        // Q38_A8_MMA: the K = 2560 A8 dense matrices in the MMA-native tile order (lossless byte reorder; k_mma8 reads them at every M)
        let (gi, go) = match &mix {
            Mix::Gdn { inp, out, .. } => (inp, out),
            Mix::Attn { inp, out, .. } => (inp, out),
        };
        for mm in [Some(gi), Some(&rsh), ple.as_ref().map(|p| &p.kv)]
            .into_iter()
            .flatten()
        {
            if mma8_site(mm) {
                mma8_repack(&a, mm, 1);
            }
        }
        if mma8_out6(go) {
            mma8_repack(&a, go, 6);
        }
        // shared down: only on SEP layers (k_sdn through gemv_o); the non-SEP path (MTP layer) reads the raw rows in the fused k_edn_sdn
        if sep && mma8_sdn(&sdn) {
            mma8_repack(&a, &sdn, 1);
        }
    }
    let f3f = (moe3 && !pe && crate::moe_frt::moe_mix().is_some()).then(|| ld.moe3_fmt(&m("")));
    Layer {
        idx: l,
        sep,
        a: a.buf,
        ha,
        hm,
        mix,
        rsh,
        rtr,
        sdn,
        egu,
        ed,
        sgw,
        ple,
        f3f,
        pe: pel,
        stq_gdn,
        stq_attn,
        stq_shx,
        stq_pe,
    }
}
