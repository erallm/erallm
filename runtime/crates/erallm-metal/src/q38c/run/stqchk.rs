use super::*;

pub fn stqchk(store: &Store, args: &[String]) {
    let l: usize = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let full = args.iter().any(|a| a == "--full")
        || std::env::var("Q38_STQCHK_FULL").is_ok_and(|v| v != "0");
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let mcfg = crate::model_cfg::global_cfg();
    let (d, h_dim, v, ne, topk, inter, pds) = (
        mcfg.d,
        mcfg.h(),
        mcfg.vocab,
        mcfg.ne,
        mcfg.topk,
        mcfg.inter,
        mcfg.pd_slots(),
    );
    assert!(
        eng::stq_on(),
        "stqchk requires an STQ checkpoint (Q38_MODEL)"
    );
    let ld = Loader::new(store);
    let k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let sh = MTLResourceOptions::StorageModeShared;

    // 1. Exhaustive 0-ULP trellis-w15 decode probes for all 9 supported rates.
    let dec_out = dev.new_buffer((65536 * 2) as u64, sh);
    for n in crate::stq_kern::STQ_RATES {
        let kn = format!("k_decall_w15_n{n}");
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(k.pso(&kn));
        e.set_buffer(0, Some(&dec_out), 0);
        e.dispatch_thread_groups(MTLSize::new(32768 / 256, 1, 1), MTLSize::new(256, 1, 1));
        e.end_encoding();
        cb.commit();
        eng::cb_wait(cb);
        let got: Vec<u16> = slice(&dec_out, 65536);
        let lut = crate::stq::trellis_lut(n);
        let mut bad = 0usize;
        for cw in 0..32768usize {
            let want = lut[cw];
            if got[2 * cw] != want || got[2 * cw + 1] != want {
                bad += 1;
            }
        }
        println!(
            "stqchk decall n={n:2}: {bad}/32768 mismatches (0-ULP {})",
            if bad == 0 { "PASS" } else { "FAIL" }
        );
        assert_eq!(bad, 0, "stqchk decall n={n} failed with {bad} mismatches");
    }

    // 2. Single-layer dense K6 MMA (M=1,3,6,32 + K-sliced), ragged MoE (c=1,2), and a8_g128 (M=1,2,3,6).
    let ly = eng::load_layer(&dev, &ld, l, &cfg);
    let pfx = format!("{}{l}.", eng::PFX);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_f = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng % 20001) as f32 / 10000.0 - 1.0) * 0.5
    };

    // 2a. Dense K6 MMA (shared_expert.gate_proj, M=1,3,6,32) vs project_f64_kernel_ref & project_f64(round16=false).
    if let Some(shx) = ly.stq_shx {
        let x32: Vec<f32> = (0..32 * d).map(|_| next_f()).collect();
        let tr_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(shx.gate.trellis as usize) as *const u16,
                (shx.gate.k / 16) * (shx.gate.n / 16) * shx.gate.rate_n,
            )
        };
        let su_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(shx.gate.suh as usize) as *const u16,
                shx.gate.k,
            )
        };
        let sv_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(shx.gate.svh as usize) as *const u16,
                shx.gate.n,
            )
        };
        let refs_kref: Vec<Vec<f64>> = (0..32)
            .map(|t| {
                crate::stq::project_f64_kernel_ref(
                    &x32[t * d..(t + 1) * d],
                    tr_u16,
                    su_u16,
                    sv_u16,
                    shx.gate.k / 16,
                    shx.gate.n / 16,
                    shx.gate.rate_n,
                )
            })
            .collect();
        let ref0_f64 = crate::stq::project_f64(
            &x32[..d],
            tr_u16,
            su_u16,
            sv_u16,
            shx.gate.k / 16,
            shx.gate.n / 16,
            shx.gate.rate_n,
            false,
        );
        let xb = dev.new_buffer((32 * d * 4) as u64, sh);
        let yb = dev.new_buffer((32 * shx.gate.n * 4) as u64, sh);
        put(&xb, 0, &x32);
        for mt in [1usize, 2, 3, 6, 32] {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            Enc::new(e, &k).stq_dense(
                &s,
                &ly.a,
                &shx.gate,
                (&xb, 0),
                d,
                false,
                (&yb, 0),
                shx.gate.n,
                0,
                mt,
            );
            e.end_encoding();
            cb.commit();
            eng::cb_wait(cb);
            let y: Vec<f32> = slice(&yb, mt * shx.gate.n);
            let mut worst = 0.0f64;
            for t in 0..mt {
                let re = checked_rel_err(
                    &y[t * shx.gate.n..(t + 1) * shx.gate.n],
                    &refs_kref[t],
                    &format!("L{l} dense K6 M={mt} tok={t}"),
                )
                .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                worst = checked_max(worst, re, &format!("L{l} dense K6 M={mt}"))
                    .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            }
            let re0_f64 = checked_rel_err(
                &y[..shx.gate.n],
                &ref0_f64,
                &format!("L{l} dense K6 M={mt} vs f64"),
            )
            .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            println!("stqchk L{l} dense K6 MMA M={mt:2}: worst rel err vs kernel_ref = {worst:.3e} (tok0 vs f64 = {re0_f64:.3e})");
            assert!(
                worst.is_finite() && worst < 5e-3,
                "stqchk L{l} dense K6 M={mt} kernel_ref rel err {worst:.3e}"
            );
            assert!(
                re0_f64.is_finite() && re0_f64 < 2e-2,
                "stqchk L{l} dense K6 M={mt} f64 rel err {re0_f64:.3e}"
            );
        }
        // 2a-off. Non-zero y_col_off / wider y_stride (the fused-output column offsets of the real model) at M = 1..3:
        // written columns vs kernel_ref, every other column and every row t >= M keeps its sentinel.
        {
            let n = shx.gate.n;
            let (off, ys) = (128usize, n + 256);
            const SENT: f32 = 12345.0;
            let yo = dev.new_buffer((3 * ys * 4) as u64, sh);
            for mt in [1usize, 2, 3] {
                put(&yo, 0, &vec![SENT; 3 * ys]);
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                Enc::new(e, &k).stq_dense(
                    &s,
                    &ly.a,
                    &shx.gate,
                    (&xb, 0),
                    d,
                    false,
                    (&yo, 0),
                    ys,
                    off,
                    mt,
                );
                e.end_encoding();
                cb.commit();
                eng::cb_wait(cb);
                let y: Vec<f32> = slice(&yo, 3 * ys);
                let mut worst = 0.0f64;
                for t in 0..3 {
                    let row = &y[t * ys..(t + 1) * ys];
                    if t < mt {
                        assert!((0..off).chain(off + n..ys).all(|c| row[c] == SENT), "stqchk FAIL: L{l} dense K6 M={mt} y_col_off={off}: wrote outside [off, off + n) in row {t}");
                        let re = checked_rel_err(
                            &row[off..off + n],
                            &refs_kref[t],
                            &format!("L{l} dense K6 y_col_off M={mt} tok={t}"),
                        )
                        .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                        worst = checked_max(worst, re, &format!("L{l} dense K6 y_col_off M={mt}"))
                            .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                    } else {
                        assert!(
                            row.iter().all(|&v| v == SENT),
                            "stqchk FAIL: L{l} dense K6 M={mt}: row {t} >= M was written"
                        );
                    }
                }
                println!("stqchk L{l} dense K6 y_col_off={off} y_stride={ys} M={mt}: worst rel err vs kernel_ref = {worst:.3e}, guard columns / rows untouched");
                assert!(
                    worst.is_finite() && worst < 5e-3,
                    "stqchk L{l} dense K6 y_col_off M={mt} rel err {worst:.3e}"
                );
            }
        }
    }

    // 2a-ks. Dense K6 MMA K-sliced input check (`out_proj` or `o_proj`, K = nsl x 1024 slices, M=1,3,6,32).
    let out_stq = ly
        .stq_gdn
        .map(|g| ("linear_attn.out_proj", g.out))
        .or_else(|| ly.stq_attn.map(|a| ("self_attn.o_proj", a.out)));
    if let Some((out_lbl, om)) = out_stq {
        let kdim = om.k;
        assert_eq!(kdim % 1024, 0, "K-sliced input requires K % 1024 == 0");
        let nsl = kdim / 1024;
        let x_flat: Vec<f32> = (0..32 * kdim).map(|_| next_f()).collect();
        let tr_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(om.trellis as usize) as *const u16,
                (om.k / 16) * (om.n / 16) * om.rate_n,
            )
        };
        let su_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(om.suh as usize) as *const u16,
                om.k,
            )
        };
        let sv_u16 = unsafe {
            std::slice::from_raw_parts(
                (ly.a.contents() as *const u8).add(om.svh as usize) as *const u16,
                om.n,
            )
        };
        let refs_ks: Vec<Vec<f64>> = (0..32)
            .map(|t| {
                crate::stq::project_f64_kernel_ref(
                    &x_flat[t * kdim..(t + 1) * kdim],
                    tr_u16,
                    su_u16,
                    sv_u16,
                    om.k / 16,
                    om.n / 16,
                    om.rate_n,
                )
            })
            .collect();
        let xb_ks = dev.new_buffer((32 * kdim * 4) as u64, sh);
        let yb_ks = dev.new_buffer((32 * om.n * 4) as u64, sh);
        for mt in [1usize, 2, 3, 6, 32] {
            let mut packed = vec![0.0f32; mt * kdim];
            for sl in 0..nsl {
                for t in 0..mt {
                    packed[(sl * mt + t) * 1024..(sl * mt + t + 1) * 1024]
                        .copy_from_slice(&x_flat[t * kdim + sl * 1024..t * kdim + (sl + 1) * 1024]);
                }
            }
            put(&xb_ks, 0, &packed);
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            Enc::new(e, &k).stq_dense(
                &s,
                &ly.a,
                &om,
                (&xb_ks, 0),
                kdim,
                true,
                (&yb_ks, 0),
                om.n,
                0,
                mt,
            );
            e.end_encoding();
            cb.commit();
            eng::cb_wait(cb);
            let y: Vec<f32> = slice(&yb_ks, mt * om.n);
            let mut worst = 0.0f64;
            for t in 0..mt {
                let re = checked_rel_err(
                    &y[t * om.n..(t + 1) * om.n],
                    &refs_ks[t],
                    &format!("L{l} {out_lbl} ksliced M={mt} tok={t}"),
                )
                .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                worst = checked_max(worst, re, &format!("L{l} {out_lbl} ksliced M={mt}"))
                    .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            }
            println!("stqchk L{l} dense K6 K-sliced ({out_lbl}) M={mt:2}: worst rel err vs kernel_ref = {worst:.3e}");
            assert!(
                worst.is_finite() && worst < 5e-3,
                "stqchk L{l} K-sliced {out_lbl} M={mt} rel err {worst:.3e}"
            );
        }
    }

    // 2b. Ragged MoE (c=1 and c=2 experts in same M=2 batch) vs project_f64_kernel_ref.
    if let Some(sp) = ly.stq_pe {
        let plan = crate::stq::moe_layer_plan_from_store_cfg(
            store,
            &format!("{pfx}mlp.switch_mlp."),
            l,
            false,
            mcfg,
        )
        .unwrap();
        let x2: Vec<f32> = (0..2 * d).map(|_| next_f()).collect();
        put(&s.mixed, 0, &x2);
        // Token 0 uses experts 0..topk; Token 1 shares 0..(topk/2) (c=2) and uses distinct (ne-topk/2)..ne (c=1).
        let half_k = topk / 2;
        let mut eids: Vec<u32> = Vec::with_capacity(2 * topk);
        for e in 0..topk {
            eids.push(e as u32);
        }
        for e in 0..half_k {
            eids.push(e as u32);
        }
        for e in (ne - (topk - half_k))..ne {
            eids.push(e as u32);
        }
        put(&s.eid, 0, &eids);
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        {
            e.set_compute_pipeline_state(k.pso("k_stq_moe_plan"));
            for (i, b) in [
                &s.eid,
                &s.ctl,
                &s.stq_tasks,
                &s.stq_ia_egu,
                &s.stq_ia_edn,
                &s.stq_ntasks,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let cfg_p = [2u32, 0u32, ne as u32, 0u32];
            e.set_bytes(6, 16, cfg_p.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));

            if eng::egu_split_on() {
                e.set_compute_pipeline_state(k.pso("k_stq_egu_gu"));
                for (i, (b, o)) in [
                    (&ly.a, sp.tr_gu),
                    (&ly.a, sp.su_gu),
                    (&ly.a, sp.em_g),
                    (&s.mixed, 0),
                    (&s.gu, 0),
                    (&s.stq_tasks, 0),
                    (&s.stq_ntasks, 0),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.dispatch_thread_groups_indirect(
                    &s.stq_ia_egu,
                    0,
                    MTLSize::new(crate::stq_kern::STQ_EGU_GU_THREADS, 1, 1),
                );

                e.set_compute_pipeline_state(k.pso("k_stq_egu_act"));
                for (i, (b, o)) in [
                    (&ly.a, sp.sv_gu),
                    (&ly.a, sp.em_g),
                    (&s.gu, 0),
                    (&s.act, 0),
                    (&s.stq_tasks, 0),
                    (&s.stq_ntasks, 0),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.dispatch_thread_groups_indirect(
                    &s.stq_ia_egu,
                    16,
                    MTLSize::new(crate::stq_kern::STQ_EGU_ACT_THREADS, 1, 1),
                );
            } else {
                e.set_compute_pipeline_state(k.pso("k_stq_egu_rag"));
                for (i, (b, o)) in [
                    (&ly.a, sp.tr_gu),
                    (&ly.a, sp.su_gu),
                    (&ly.a, sp.sv_gu),
                    (&ly.a, sp.em_g),
                    (&s.mixed, 0),
                    (&s.act, 0),
                    (&s.stq_tasks, 0),
                    (&s.stq_ntasks, 0),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.dispatch_thread_groups_indirect(
                    &s.stq_ia_egu,
                    16,
                    MTLSize::new(crate::stq_kern::STQ_EGU_THREADS, 1, 1),
                );
            }

            e.set_compute_pipeline_state(k.pso("k_stq_edn_rag"));
            for (i, (b, o)) in [
                (&ly.a, sp.tr_dn),
                (&ly.a, sp.su_dn),
                (&ly.a, sp.sv_dn),
                (&ly.a, sp.em_d),
                (&s.act, 0),
                (&s.pd, 0),
                (&s.stq_tasks, 0),
                (&s.stq_ntasks, 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(
                &s.stq_ia_edn,
                0,
                MTLSize::new(crate::stq_kern::STQ_EDN_THREADS, 1, 1),
            );
        }
        e.end_encoding();
        cb.commit();
        eng::cb_wait(cb);
        let ntasks = slice::<u32>(&s.stq_ntasks, 1)[0];
        let act_gpu = slice::<f32>(&s.act, 2 * topk * inter);
        let pd_gpu = slice::<f32>(&s.pd, 2 * pds * d);
        // Assert EVERY active GPU output element across all 2*topk slots is finite.
        assert!(
            act_gpu.iter().all(|v| v.is_finite()),
            "stqchk L{l} ragged MoE: non-finite value in act_gpu"
        );
        for tok in 0..2usize {
            for ks in 0..topk {
                let pd_off = (tok * pds + ks) * d;
                assert!(
                    pd_gpu[pd_off..pd_off + d].iter().all(|v| v.is_finite()),
                    "stqchk L{l} ragged MoE: non-finite pd tok={tok} ks={ks}"
                );
            }
        }
        let mut worst_act = 0.0f64;
        let mut worst_pd = 0.0f64;
        // Verify representative slots: slot 0 (c=2, tok 0, e=0), slot topk (c=2, tok 1, e=0), last slot (c=1, tok 1, e=ne-1).
        for slot in [0usize, topk, 2 * topk - 1] {
            let tok = slot / topk;
            let ks = slot % topk;
            let eid = eids[slot] as usize;
            let (trg, sug, svg, itg, otg, rng) = plan.read_expert_u16(&store.dir, "gate_proj", eid);
            let (tru, suu, svu, itu, otu, rnu) = plan.read_expert_u16(&store.dir, "up_proj", eid);
            let (trd, sud, svd, itd, otd, rnd) = plan.read_expert_u16(&store.dir, "down_proj", eid);
            let g_ref = crate::stq::project_f64_kernel_ref(
                &x2[tok * d..(tok + 1) * d],
                &trg,
                &sug,
                &svg,
                itg,
                otg,
                rng,
            );
            let u_ref = crate::stq::project_f64_kernel_ref(
                &x2[tok * d..(tok + 1) * d],
                &tru,
                &suu,
                &svu,
                itu,
                otu,
                rnu,
            );
            let act_ref: Vec<f64> = g_ref
                .iter()
                .zip(&u_ref)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let ra = checked_rel_err(
                &act_gpu[slot * inter..(slot + 1) * inter],
                &act_ref,
                &format!("L{l} rag act slot={slot}"),
            )
            .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            worst_act = checked_max(worst_act, ra, "rag act")
                .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            let act_f32: Vec<f32> = act_ref.iter().map(|&v| v as f32).collect();
            let dn_ref =
                crate::stq::project_f64_kernel_ref(&act_f32, &trd, &sud, &svd, itd, otd, rnd);
            let pd_off = (tok * pds + ks) * d;
            let rd = checked_rel_err(
                &pd_gpu[pd_off..pd_off + d],
                &dn_ref,
                &format!("L{l} rag edn slot={slot}"),
            )
            .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
            worst_pd = checked_max(worst_pd, rd, "rag edn")
                .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
        }
        let want_tasks = (2 * topk - half_k) as u32;
        println!("stqchk L{l} ragged MoE (ntasks={ntasks}, c=1&2): act rel={worst_act:.3e}, edn rel={worst_pd:.3e}");
        assert!(ntasks == want_tasks && worst_act.is_finite() && worst_pd.is_finite() && worst_act < 5e-3 && worst_pd < 5e-3,
            "stqchk L{l} ragged MoE failed: ntasks={ntasks} (want {want_tasks}) act={worst_act:.3e} edn={worst_pd:.3e}");
    }

    // 2c. Affine 8-bit gs=128 check on GDN in_proj_{a,b} across M in {1, 2, 3, 6}.
    if let eng::Mix::Gdn { ab: Some(ab), .. } = &ly.mix {
        if ab.gs == 128 {
            let x6: Vec<f32> = (0..6 * d).map(|_| next_f()).collect();
            let wa = store.qmat(&format!("{pfx}linear_attn.in_proj_a"), 128);
            let wb = store.qmat(&format!("{pfx}linear_attn.in_proj_b"), 128);
            let mut refs = Vec::with_capacity(6);
            for t in 0..6 {
                let xt = &x6[t * d..(t + 1) * d];
                let mut r_ref = vec![0.0f64; ab.n];
                for r in 0..wa.n {
                    for j in 0..d {
                        r_ref[r] += wa.at(r, j) as f64 * xt[j] as f64;
                    }
                }
                for r in 0..wb.n {
                    for j in 0..d {
                        r_ref[wa.n + r] += wb.at(r, j) as f64 * xt[j] as f64;
                    }
                }
                refs.push(r_ref);
            }
            put(&s.mixed, 0, &x6);
            let yb = dev.new_buffer((6 * ab.n * 4) as u64, sh);
            for mt in [1usize, 2, 3, 6] {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                Enc::new(e, &k).a8_g128(
                    &ly.a,
                    ab,
                    (&s.mixed, 0),
                    d,
                    (&yb, 0),
                    ab.n,
                    0,
                    (&s.ctl, 0),
                    mt,
                );
                e.end_encoding();
                cb.commit();
                eng::cb_wait(cb);
                let y = slice::<f32>(&yb, mt * ab.n);
                let mut worst = 0.0f64;
                for t in 0..mt {
                    let re = checked_rel_err(
                        &y[t * ab.n..(t + 1) * ab.n],
                        &refs[t],
                        &format!("L{l} a8_g128 M={mt} tok={t}"),
                    )
                    .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                    worst = checked_max(worst, re, &format!("L{l} a8_g128 M={mt}"))
                        .unwrap_or_else(|err| panic!("stqchk FAIL: {err}"));
                }
                println!(
                    "stqchk L{l} a8_g128 (in_proj_a|b, M={mt}): rel err vs f64 ref = {worst:.3e}"
                );
                assert!(
                    worst.is_finite() && worst < 1e-4,
                    "stqchk L{l} a8_g128 M={mt} rel err {worst:.3e}"
                );
            }
        }
    }

    // 3. Full NL boundary cosine + named baseline.json (p64/p256) + MTP == plain greedy 100% coverage (--full / Q38_STQCHK_FULL=1).
    if full {
        let m = load_model(store);
        let mt = crate::mtp::Mtp::new(&m.dev, &Loader::new(store));
        let cos_env = std::env::var("Q38_STQCHK_COS_THR").ok();
        let cos_thr = validate_stqchk_cos_thr(cos_env.as_deref())
            .unwrap_or_else(|e| panic!("stqchk --full FAIL: {e}"));

        let hid_env = std::env::var("Q38_STQCHK_HIDDEN_DIR").ok();
        let hid_dir =
            std::path::PathBuf::from(hid_env.clone().unwrap_or_else(default_stqchk_hidden_dir));
        let base_env = std::env::var("Q38_STQCHK_BASELINE_DIR").ok();
        let base_dir =
            std::path::PathBuf::from(base_env.clone().unwrap_or_else(default_stqchk_baseline_dir));
        let gen_override: Option<usize> = std::env::var("Q38_STQCHK_GEN").ok().map(|v| {
            v.parse::<usize>()
                .unwrap_or_else(|e| panic!("stqchk --full FAIL: invalid Q38_STQCHK_GEN '{v}': {e}"))
        });
        let toks_cap = (m.s.toks.length() as usize) / 4;
        let nl = m.layers.len();
        let (p64_fixture, prompt_plan) = require_stqchk_full_fixtures_nl(
            &hid_dir,
            &base_dir,
            eng::tmax(),
            toks_cap,
            gen_override,
            nl,
        )
        .unwrap_or_else(|e| panic!("stqchk --full FAIL: {e}"));

        // 3a. Mandatory NL boundary cosine check against boundary-00..=NL.bin (and optional boundary-{NL+1}.bin).
        {
            let p64 = &p64_fixture.prompt_tokens;
            let check_pos = [0usize, p64.len() - 1];
            eng::reset(&m.s, &m.layers);
            put(&m.s.toks, 0, p64);
            let mut min_cos = 1.0f64;
            for pos in 0..p64.len() {
                eng::gather(&m.ng, &m.s, p64, pos);
                if check_pos.contains(&pos) {
                    // Check boundary-00 (post-embed) and boundary-01..=NL (post-layer 0..NL-1).
                    {
                        let cb = m.q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        Enc::new(e, &m.k).embed(&m.s, &m.hd, pos);
                        e.end_encoding();
                        cb.commit();
                        eng::cb_wait(cb);
                        let got = slice::<f32>(&m.s.h, h_dim);
                        let want =
                            read_bf16_boundary_row(&hid_dir.join("boundary-00.bin"), pos, h_dim)
                                .unwrap_or_else(|err| panic!("stqchk --full: {err}"));
                        let cos = checked_cosine(&got, &want, &format!("boundary-00 pos={pos}"))
                            .unwrap_or_else(|err| panic!("stqchk --full FAIL: {err}"));
                        min_cos = min_cos.min(cos);
                        stqchk_cos_check(
                            cos.is_finite() && cos >= cos_thr,
                            &format!(
                                "stqchk --full boundary-00 pos={pos} cos={cos:.6} < {cos_thr}"
                            ),
                        );
                    }
                    for (li, ly) in m.layers.iter().enumerate() {
                        let cb = m.q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        Enc::new(e, &m.k).layer(&m.s, ly, pos, pos % nslot());
                        e.end_encoding();
                        cb.commit();
                        eng::cb_wait(cb);
                        let bname = format!("boundary-{:02}.bin", li + 1);
                        let got = slice::<f32>(&m.s.h, h_dim);
                        let want = read_bf16_boundary_row(&hid_dir.join(&bname), pos, h_dim)
                            .unwrap_or_else(|err| panic!("stqchk --full: {err}"));
                        let cos = checked_cosine(&got, &want, &format!("{bname} pos={pos}"))
                            .unwrap_or_else(|err| panic!("stqchk --full FAIL: {err}"));
                        min_cos = min_cos.min(cos);
                        stqchk_cos_check(
                            cos.is_finite() && cos >= cos_thr,
                            &format!("stqchk --full {bname} pos={pos} cos={cos:.6} < {cos_thr}"),
                        );
                    }
                    let b_mix = hid_dir.join(format!("boundary-{:02}.bin", nl + 1));
                    if b_mix.is_file() {
                        let cb = m.q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        Enc::new(e, &m.k).mixer(&m.s, &m.hd);
                        e.end_encoding();
                        cb.commit();
                        eng::cb_wait(cb);
                        let got = slice::<f32>(&m.s.mixed, d);
                        let want = read_bf16_boundary_row(&b_mix, pos, d)
                            .unwrap_or_else(|err| panic!("stqchk --full: {err}"));
                        let cos = checked_cosine(
                            &got,
                            &want,
                            &format!("boundary-{:02} pos={pos}", nl + 1),
                        )
                        .unwrap_or_else(|err| panic!("stqchk --full FAIL: {err}"));
                        min_cos = min_cos.min(cos);
                        stqchk_cos_check(
                            cos.is_finite() && cos >= cos_thr,
                            &format!(
                                "stqchk --full boundary-{:02} pos={pos} cos={cos:.6} < {cos_thr}",
                                nl + 1
                            ),
                        );
                    }
                } else {
                    let cb = m.q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    m.enc_a(e, pos);
                    m.enc_b(e, pos, false, false);
                    e.end_encoding();
                    cb.commit();
                    eng::cb_wait(cb);
                }
            }
            if stqchk_diag() && !(min_cos.is_finite() && min_cos >= cos_thr) {
                println!("stqchk-diag min boundary cos={min_cos:.6} < {cos_thr}: FAIL deferred to the end (running the MTP coverage)");
                STQCHK_DIAG_FAIL.store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                assert!(
                    min_cos.is_finite() && min_cos >= cos_thr,
                    "stqchk --full min boundary cos={min_cos:.6} < {cos_thr}"
                );
            }
            if min_cos >= cos_thr {
                println!("stqchk --full {nl}L boundary cosine (pos {:?}): min_cos={min_cos:.6} >= {cos_thr:.4} PASS", check_pos);
            }
        }

        // 3b. Mandatory named baseline prompts (`p64` & `p256`) greedy decode + full MTP == plain greedy coverage through EOS.
        let eos_vec = eng::eos_ids();
        let eos: &[u32] = &eos_vec;
        for (bp, gen_len) in &prompt_plan {
            let (plain_toks, _) = m.gen(&bp.prompt_tokens, *gen_len, 16);
            crate::ple::validate_tokens(&plain_toks, v, &format!("stqchk --full plain {}", bp.id))
                .unwrap_or_else(|e| panic!("{e}"));
            let (mtp_toks, kept, _) = m.gen_mtp(&mt, &bp.prompt_tokens, *gen_len, 16);
            crate::ple::validate_tokens(&mtp_toks, v, &format!("stqchk --full mtp {}", bp.id))
                .unwrap_or_else(|e| panic!("{e}"));
            let plen = bp.prompt_tokens.len();
            let covered = verify_mtp_full_greedy_coverage(
                &bp.id,
                plen,
                *gen_len,
                &plain_toks,
                &mtp_toks,
                &kept,
                eos,
            )
            .unwrap_or_else(|e| panic!("{e}"));
            let mlen = bp.generated_tokens.len().min(covered);
            let eq = (0..mlen)
                .filter(|&i| plain_toks[plen + i] == bp.generated_tokens[i])
                .count();
            println!(
                "stqchk --full {}: prompt={} gen={} MTP==plain {covered}/{covered} (100%), vs sushi ref {eq}/{mlen}",
                bp.id, plen, covered
            );
        }
    }
    assert!(!STQCHK_DIAG_FAIL.load(std::sync::atomic::Ordering::Relaxed), "stqchk --full FAIL (Q38_STQCHK_DIAG: boundary cosine below threshold, see stqchk-diag lines)");
    println!("stqchk: PASS (layer {l}, full={full})");
}
