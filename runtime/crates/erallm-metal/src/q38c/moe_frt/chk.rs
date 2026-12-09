use super::*;

/// q38c moe3chk (GPU; Q38_MOE3_E experts, default 32): the FRT3 egu / edn kernels vs an f64 host reference of the export
/// contract, both in the rotated space (W' x') and in the original space (W x with W = W' blockdiag(H_128 / sqrt 128) diag(sgn))
/// R76 S4D: all four kernel variants ((a) 8 KB / (b) 2 KB Z4 x tg / const) are compiled; the process variant (s4d_fmt) is checked
/// against the f64 reference, the other three bitwise against it; Q38_S4D_TV=<dir> (runs/s3_wave2_metal/npz2bin.py of the
/// exporter's l18_testvec.npz): eid / x from the testvec, GPU y vs its y_egu / y_edn f64; Q38_MOE3_BENCH benches every variant
/// (Q38_MOE3_REP=r rotates their order)
pub fn chk3() {
    use metal::*;
    // Q38_MOE3_REAL=<q38_dense3 dir>: the real layer-L experts (Q38_MOE3_L, default 0) and signs of an export instead of random data
    // R74 Q38_MOE_MIX (+ Q38_MIX_DIRS): layer L's egu / edn formats and exports per the manifest (each projection its own kernel)
    let rl: usize = std::env::var("Q38_MOE3_L")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0);
    let mix = moe_mix();
    let fmts: [F3; 2] = match mix {
        Some(m) => [F3::of_planes(m.layers[rl].0), F3::of_planes(m.layers[rl].1)],
        None => [f3_fmt(); 2],
    };
    let real = match mix {
        Some(m) => Some(mix_store(m, Some(rl))),
        None => std::env::var("Q38_MOE3_REAL")
            .ok()
            .map(|d| crate::st::Store::open(std::path::Path::new(&d))),
    };
    let rn = |m: &str, t: &str| format!("language_model.model.layers.{rl}.mlp.switch_mlp.{m}.{t}");
    let ne: usize = match &real {
        Some(r) => r.info(&rn("gate_proj", fmts[0].pn())).shape[0],
        None => std::env::var("Q38_MOE3_E")
            .map(|v| v.parse().unwrap())
            .unwrap_or(32),
    };
    assert!(ne >= TOPK);
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let (gc, dc) = (egu_f3_cfg(), edn_f3_cfg());
    // kernel variants: [process format] or, with S4D, the process variant first, then the other three (rotated by Q38_MOE3_REP)
    let s4 = fmts.iter().any(|f| f.is_s4d());
    let vars: Vec<F3> = if s4 {
        let p = s4d_fmt();
        let mut o: Vec<F3> = S4D_VARIANTS.into_iter().filter(|&v| v != p).collect();
        o.rotate_left(
            std::env::var("Q38_MOE3_REP")
                .map(|v| v.parse::<usize>().unwrap())
                .unwrap_or(0)
                % 3,
        );
        // Q38_S4D_NV=n (probe runs): only the first n variants
        let nv = std::env::var("Q38_S4D_NV")
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(4)
            .clamp(1, 4);
        std::iter::once(p).chain(o).take(nv).collect()
    } else {
        vec![fmts[0]]
    };
    let fv = |v: F3, i: usize| if s4 && fmts[i].is_s4d() { v } else { fmts[i] };
    let kname = |v: F3, i: usize| -> String {
        let f = fv(v, i);
        match (i, mix.is_some() || f.is_s4d()) {
            (0, true) => egu_f3_name_as(&gc, f),
            (0, false) => egu_f3_name(&gc),
            (_, true) => edn_f3_name_as(&dc, f),
            (_, false) => edn_f3_name(&dc),
        }
    };
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let mut seen = std::collections::BTreeSet::new();
    for &v in &vars {
        for i in 0..2 {
            let n = kname(v, i);
            if !seen.insert(n.clone()) {
                continue;
            }
            src += &if i == 0 {
                gen_egu_f3_as(&gc, fv(v, 0), &n)
            } else {
                gen_edn_f3_as(&dc, fv(v, 1), &n)
            };
        }
    }
    if let Ok(f) = std::env::var("Q38_MOE3_MSL") {
        std::fs::write(&f, &src).unwrap();
    }
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("moe3 MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let psos: std::collections::BTreeMap<String, ComputePipelineState> =
        seen.iter().map(|n| (n.clone(), pso(n))).collect();
    for (n, p) in &psos {
        println!(
            "moe3chk {n}: max threads {} TG mem {} B",
            p.max_total_threads_per_threadgroup(),
            p.static_threadgroup_memory_length()
        );
    }
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let f16v = |b: u16| -> f64 {
        let (e, m) = ((b >> 10) & 31, b & 1023);
        let v = if e == 0 {
            2f64.powi(-14) * (m as f64 / 1024.0)
        } else {
            2f64.powi(e as i32 - 15) * (1.0 + m as f64 / 1024.0)
        };
        if b >> 15 == 1 {
            -v
        } else {
            v
        }
    };
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let rdf = |p: std::path::PathBuf| -> Vec<u8> {
        std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    };
    // R76 Q38_S4D_TV: the exporter testvec (eid, x_2560, x_640_10, y_egu_10e_f64 [10][1280], y_edn_10e_f64 [10][2560])
    let s4tv = std::env::var("Q38_S4D_TV")
        .ok()
        .map(std::path::PathBuf::from);
    // eid: 10 distinct experts, the last one = ne - 1 (top of the stacked tensor); testvec: its eid
    let mut eid: Vec<u32> = vec![ne as u32 - 1];
    while eid.len() < TOPK {
        let e = (rnd() % ne as u64) as u32;
        if !eid.contains(&e) {
            eid.push(e);
        }
    }
    if let Some(d) = &s4tv {
        eid = rdf(d.join("eid.bin"))
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(eid.len(), TOPK);
    }
    let sh = MTLResourceOptions::StorageModeShared;
    let bb = |p: *const u8, n: usize| dev.new_buffer_with_data(p as *const _, n as u64, sh);
    let fwht = |v: &mut [f64]| {
        let mut h = 1;
        while h < v.len() {
            for i in (0..v.len()).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (v[j], v[j + h]);
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let s = (v.len() as f64).sqrt();
        for x in v.iter_mut() {
            *x /= s;
        }
    };
    // R76 S4D LUTs (u16 f16 bits, half4 rows): base [256][4] and the materialised full [1024][4] = roll(base, r) (r = 1 -> wxyz);
    // real: the store's tensors (full checked against roll(base) bitwise); synthetic: random normal halves 2^-2 .. 2^1
    let roll = |base: &[u16]| -> Vec<u16> {
        (0..1024 * 4)
            .map(|i| {
                let (r, b, j) = (i / 1024, (i / 4) % 256, i % 4);
                base[b * 4 + (j + 4 - r) % 4]
            })
            .collect()
    };
    let luts: Option<(Vec<u16>, Vec<u16>)> = s4.then(|| {
        let cast16 = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect() };
        match &real {
            Some(r) => {
                let (bz, bf) = (cast16(r.bytes("__lut_s4d14z")), cast16(r.bytes("__lut_s4d14")));
                assert_eq!((bz.len(), bf.len()), (1024, 4096));
                let d = bf.iter().zip(roll(&bz)).filter(|(a, b)| **a != *b).count();
                println!("moe3chk S4D LUT: __lut_s4d14 vs roll(__lut_s4d14z): {d} differing halves of 4096 {}", if d == 0 { "PASS" } else { "FAIL" });
                assert_eq!(d, 0, "S4D LUT: full != roll(base)");
                (bz, bf)
            }
            None => { let bz: Vec<u16> = (0..1024).map(|_| { let r = rnd(); ((r & 1) << 15) as u16 | (((13 + (r >> 1) % 4) as u16) << 10) | ((r >> 8) % 1024) as u16 }).collect(); let bf = roll(&bz); (bz, bf) }
        }
    });
    let lut_of = |f: F3| -> Vec<u16> {
        let (bz, bf) = luts.as_ref().unwrap();
        if f.lut().unwrap().1 == 1024 {
            bf.clone()
        } else {
            bz.clone()
        }
    };
    // R72: with Q38_DENSE3 (= the Q38_MOE3_REAL dir) + Q38_MODEL, the engine's own Loader::moe3 packs the same layer; its
    // arena must equal this check's layout byte for byte (R71: a stride bug there passed this check and broke 48L)
    let ldm = real
        .as_ref()
        .filter(|_| std::env::var("Q38_DENSE3").is_ok() || mix.is_some())
        .map(|_| {
            let main = crate::st::Store::open(std::path::Path::new(
                &std::env::var("Q38_MODEL").expect("Q38_MODEL (Loader::moe3 check)"),
            ));
            let ld = crate::eng::Loader::new(&main);
            let cap = ne * (fmts[0].rows(80) * 1280 + fmts[1].rows(20) * 2560) * 4
                + ne * (20 * 1280 + 5 * 2560) * 2
                + (2560 + 640) * 4
                + 256 * 16
                + 2 * (8192 + 256);
            let mut a = crate::eng::Arena::new(&dev, cap);
            let (egu, ed) = ld.moe3(
                &mut a,
                &format!("language_model.model.layers.{rl}.mlp."),
                ne,
            );
            (a.into_buf(), egu, ed)
        });
    let mut ok = true;
    // (name, N rows per expert, K, x per slot?)
    for (pi_, (nm, n, k, per_slot)) in [("egu", N_EGU, D, false), ("edn", N_EDN, INTER, true)]
        .into_iter()
        .enumerate()
    {
        let (nc, ng) = (k / 32, k / 128);
        let f = fmts[pi_];
        let f = if f.is_s4d() { vars[0] } else { f };
        let (rows, pn) = (f.rows(nc), f.pn());
        let (mut p, mut d3): (Vec<u32>, Vec<u16>) = (
            (0..ne * rows * n).map(|_| rnd() as u32).collect(),
            (0..ne * ng * n)
                .map(|_| 0x1000 + (rnd() % 0x800) as u16)
                .collect(),
        ); // d ~2^-11 .. 2^-9
        if let Some(r) = &real {
            // the loader's layout: egu = per expert [gate | up] rows, down as exported (S4D IL: uint2 rows, F3::sections)
            let cast32 = |b: &[u8]| -> Vec<u32> {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let cast16 = |b: &[u8]| -> Vec<u16> {
                b.chunks_exact(2)
                    .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let parts: Vec<(&str, usize)> = if per_slot {
                vec![("down_proj", N_EDN)]
            } else {
                vec![("gate_proj", INTER), ("up_proj", INTER)]
            };
            for (pi, (m, r0)) in parts.iter().enumerate() {
                let (sp, sd) = (cast32(r.bytes(&rn(m, pn))), cast16(r.bytes(&rn(m, f.sx()))));
                assert_eq!(sp.len(), ne * rows * r0);
                assert_eq!(sd.len(), ne * ng * r0);
                for e in 0..ne {
                    f3_cat_expert(
                        f,
                        nc,
                        &sp[e * rows * r0..(e + 1) * rows * r0],
                        &mut p[e * rows * n..(e + 1) * rows * n],
                        *r0,
                        n,
                        pi,
                    );
                }
                for e in 0..ne {
                    for gi in 0..ng {
                        let dst = (e * ng + gi) * n + pi * r0;
                        d3[dst..dst + r0].copy_from_slice(&sd[(e * ng + gi) * r0..][..*r0]);
                    }
                }
            }
        }
        if let Some((ab, egu, ed)) = &ldm {
            let m = if per_slot { ed } else { egu };
            let base = ab.contents() as *const u8;
            let (lp, ld3) = unsafe {
                (
                    std::slice::from_raw_parts(base.add(m.q as usize) as *const u32, p.len()),
                    std::slice::from_raw_parts(base.add(m.sb as usize) as *const u16, d3.len()),
                )
            };
            let mut bad = lp.iter().zip(&p).filter(|(a, b)| a != b).count()
                + ld3.iter().zip(&d3).filter(|(a, b)| a != b).count();
            let mut tot = p.len() + d3.len();
            if f.is_s4d() {
                // the LUT right after the sign vector (Loader::moe3: sg + 4 K)
                let l = lut_of(f);
                let ll = unsafe {
                    std::slice::from_raw_parts(
                        base.add((m.sg + 4 * k as u64) as usize) as *const u16,
                        l.len(),
                    )
                };
                bad += ll.iter().zip(&l).filter(|(a, b)| a != b).count();
                tot += l.len();
            }
            println!("moe3chk {nm} Loader::moe3 arena vs check layout: {bad} differing words of {tot} {}", if bad == 0 { "PASS" } else { "FAIL" });
            ok &= bad == 0;
        }
        let nx = if per_slot { TOPK * k } else { k };
        let mut x: Vec<f32> = (0..nx)
            .map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 2.0)
            .collect();
        // R71 testvec mode (the real store holds __tv_x_<K> f32 [K] and __tv_y_<proj> f32 [rows]): x = the probe in every slot,
        // GPU y vs the exporter's y_ref (every expert of the tv store is the same testvec expert); not for S4D (its __tv_* are
        // expert 0 of a real layer: Q38_S4D_TV instead)
        let tv: Option<Vec<f32>> = real
            .as_ref()
            .filter(|r| !f.is_s4d() && r.t.contains_key(&format!("__tv_x_{k}")))
            .map(|r| {
                let xp = f32s(r.bytes(&format!("__tv_x_{k}")));
                for s in 0..nx / k {
                    x[s * k..(s + 1) * k].copy_from_slice(&xp);
                }
                if per_slot {
                    f32s(r.bytes("__tv_y_down_proj"))
                } else {
                    [
                        f32s(r.bytes("__tv_y_gate_proj")),
                        f32s(r.bytes("__tv_y_up_proj")),
                    ]
                    .concat()
                }
            });
        let tv4: Option<Vec<f64>> = s4tv.as_ref().map(|d| {
            let xp = f32s(&rdf(d.join(if per_slot {
                "x_640_10.bin"
            } else {
                "x_2560.bin"
            })));
            assert_eq!(xp.len(), nx);
            x.copy_from_slice(&xp);
            let y: Vec<f64> = rdf(d.join(if per_slot {
                "y_edn_10e_f64.bin"
            } else {
                "y_egu_10e_f64.bin"
            }))
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
            assert_eq!(y.len(), TOPK * n);
            y
        });
        let sg: Vec<f32> = match &real {
            Some(r) => {
                assert_eq!(
                    i32::from_le_bytes(r.bytes(&format!("__xf_{k}"))[..4].try_into().unwrap()),
                    128
                );
                r.bytes(&format!("__sign_{k}"))
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            }
            None => (0..k)
                .map(|_| if rnd() & 1 == 0 { 1.0 } else { -1.0 })
                .collect(),
        };
        let (pb, db, xb, eb, gb) = (
            bb(p.as_ptr() as _, 4 * p.len()),
            bb(d3.as_ptr() as _, 2 * d3.len()),
            bb(x.as_ptr() as _, 4 * x.len()),
            bb(eid.as_ptr() as _, 4 * TOPK),
            bb(sg.as_ptr() as _, 4 * k),
        );
        let ks = if per_slot { 1 } else { gc.ks };
        let (tgs, nt) = if per_slot {
            (dc.tgs(), dc.threads())
        } else {
            (gc.tgs(), gc.threads())
        };
        // this projection's kernels: (format, pipeline, LUT buffer) per variant (one entry unless S4D)
        let kv: Vec<(F3, &ComputePipelineState, Option<Buffer>)> = if f.is_s4d() {
            vars.iter()
        } else {
            vars[..1].iter()
        }
        .map(|&v| {
            let fx = fv(v, pi_);
            (
                fx,
                &psos[&kname(v, pi_)],
                fx.is_s4d().then(|| {
                    let l = lut_of(fx);
                    bb(l.as_ptr() as _, 2 * l.len())
                }),
            )
        })
        .collect();
        let bind = |e: &ComputeCommandEncoderRef,
                    kx: &(F3, &ComputePipelineState, Option<Buffer>),
                    yb: &Buffer| {
            e.set_compute_pipeline_state(kx.1);
            for (i, b) in [&pb, &db, &xb, yb, &eb, &gb].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            if let Some(l) = &kx.2 {
                e.set_buffer(6, Some(l), 0);
            }
        };
        let run1 = |kx: &(F3, &ComputePipelineState, Option<Buffer>)| -> Buffer {
            let yb = dev.new_buffer((4 * ks * TOPK * n) as u64, sh);
            unsafe {
                std::ptr::write_bytes(yb.contents() as *mut f32, 0xff, ks * TOPK * n);
            } // NaN prefill
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            bind(e, kx, &yb);
            e.dispatch_thread_groups(
                MTLSize::new(tgs as u64, 1, 1),
                MTLSize::new(nt as u64, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            yb
        };
        let yb = run1(&kv[0]);
        let y = unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, ks * TOPK * n) };
        let (mut e_rot, mut e_org, mut ymax, mut e_tv, mut tvmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for slot in 0..TOPK {
            let ex = eid[slot] as usize;
            let xs = &x[if per_slot { slot * k } else { 0 }..][..k];
            let mut xr: Vec<f64> = (0..k).map(|i| xs[i] as f64 * sg[i] as f64).collect();
            for blk in xr.chunks_mut(128) {
                fwht(blk);
            }
            for r in 0..n {
                let mut w = vec![0f64; k];
                let eb0 = ex * rows * n;
                let bit = |b: usize, c: usize, i: usize| (p[eb0 + (b * nc + c) * n + r] >> i) & 1;
                for kk in 0..k {
                    let (c, i) = (kk / 32, kk % 32);
                    let dv = f16v(d3[(ex * ng + kk / 128) * n + r]);
                    w[kk] = if f.is_s4d() {
                        // R76 S4D contract: S [nc][n] | IL uint2 [nc][n] | IH [nc/2][n] (word offsets in the expert); w' = sc s C[idx][i % 4]
                        let v = i / 4;
                        let sw = p[eb0 + c * n + r];
                        let il = p[eb0 + nc * n + 2 * (c * n + r) + v / 4];
                        let ih = p[eb0 + 3 * nc * n + (c / 2) * n + r] >> (16 * (c & 1));
                        let idx = ((il >> (8 * (v & 3))) & 255) | ((ih >> (2 * v)) & 3) << 8;
                        let cv = f16v(luts.as_ref().unwrap().1[idx as usize * 4 + i % 4]);
                        dv * if (sw >> i) & 1 == 1 { -cv } else { cv }
                    } else if f == F3::E8p && dpa().is_some_and(|(dr, _)| slot >= dr as usize) {
                        // DPA 2-plane slot: plane 0 dropped, b0 and the coset offset at their means
                        dpa().unwrap().1 as f64
                            * dv
                            * ((bit(1, c, i) << 1 | bit(2, c, i) << 2) as f64 - 3.0)
                    } else if let F3::Zn(zp) = f {
                        // R71 E8P5 / R74 E8P4 contract: u = zp plane bits, w' = sc (u - (2^zp - 1) / 2 +- 1/4), + when the 8-block's
                        // plane-0 byte has odd parity (15.5 | 7.5)
                        let b8 = i & !7;
                        let u = (0..zp).fold(0u32, |a, b| a | bit(b, c, i) << b) as f64;
                        let par = (0..8).map(|j| bit(0, c, b8 + j)).sum::<u32>() & 1;
                        dv * (u - ((1u32 << zp) - 1) as f64 / 2.0
                            + if par == 1 { 0.25 } else { -0.25 })
                    } else if f == F3::E8p {
                        // main_r58.rs e8p contract: h = plane-0 bit 8b+7, u7 lsb = parity of plane-0 bits 8b..8b+6, w' = sc (u + off)
                        let b8 = i & !7;
                        let h = bit(0, c, b8 + 7);
                        let l = if i % 8 == 7 {
                            (0..7).map(|j| bit(0, c, b8 + j)).sum::<u32>() & 1
                        } else {
                            bit(0, c, i)
                        };
                        let u = (l | bit(1, c, i) << 1 | bit(2, c, i) << 2) as f64;
                        dv * (u + if h == 1 { -3.25 } else { -3.75 })
                    } else {
                        let code = (0..3).fold(0u32, |a, b| a | bit(b, c, i) << b);
                        36.0 * dv * (code as f64 - 3.5)
                    };
                }
                let yr: f64 = (0..k).map(|i| w[i] * xr[i]).sum();
                for blk in w.chunks_mut(128) {
                    fwht(blk);
                } // W = W' H (H symmetric), then diag(sgn)
                let yo: f64 = (0..k).map(|i| w[i] * sg[i] as f64 * xs[i] as f64).sum();
                let g: f64 = (0..ks).map(|s| y[(s * TOPK + slot) * n + r] as f64).sum();
                e_rot = e_rot.max((g - yr).abs());
                e_org = e_org.max((g - yo).abs());
                ymax = ymax.max(yr.abs());
                if let Some(t) = &tv {
                    e_tv = e_tv.max((g - t[r] as f64).abs());
                }
                if let Some(t) = &tv4 {
                    let yt = t[slot * n + r];
                    e_tv = e_tv.max((g - yt).abs());
                    tvmax = tvmax.max(yt.abs());
                }
            }
        }
        let tol = 1e-5 * ymax.max(1.0);
        // R72: every output row must have been written (a dispatch that never ran left the NaN prefill: was a false PASS)
        let fin = (0..ks * TOPK * n).all(|i| y[i].is_finite());
        if !fin {
            println!("moe3chk {nm}: non-finite output (dispatch not run?)");
        }
        let mut pass = e_rot <= tol && e_org <= tol && fin;
        if tv.is_some() {
            println!("moe3chk {nm} testvec: max |GPU y - exporter y_ref| {e_tv:.3e} (x = probe, every slot)");
        }
        if tv4.is_some() {
            let t4 = 1e-5 * tvmax;
            println!("moe3chk {nm} S4D testvec: max |GPU y - exporter y_f64| {e_tv:.3e}  max|y_ref| {tvmax:.4e}  tol {t4:.1e}  {}", if e_tv <= t4 { "PASS" } else { "FAIL" });
            pass &= e_tv <= t4;
        }
        // R76: the other S4D variants bitwise vs the checked one (same codes and LUT values, same fma order)
        for kx in &kv[1..] {
            let yb2 = run1(kx);
            let y2 =
                unsafe { std::slice::from_raw_parts(yb2.contents() as *const u32, ks * TOPK * n) };
            let y1 =
                unsafe { std::slice::from_raw_parts(yb.contents() as *const u32, ks * TOPK * n) };
            let d = y1.iter().zip(y2).filter(|(a, b)| a != b).count();
            let fin2 = (0..ks * TOPK * n).all(|i| f32::from_bits(y2[i]).is_finite());
            println!(
                "moe3chk {nm} variant {} vs {}: bitwise diffs {d}/{} finite {fin2} {}",
                kx.0.tag(),
                kv[0].0.tag(),
                ks * TOPK * n,
                if d == 0 && fin2 { "PASS" } else { "FAIL" }
            );
            pass &= d == 0 && fin2;
        }
        ok &= pass;
        println!("moe3chk {nm} [{}] (E = {ne}, eid {eid:?}): max|y| {ymax:.4e}  max err vs W'x' {e_rot:.3e}  vs Wx {e_org:.3e}  tol {tol:.1e}  {}",
            match (f, dpa()) { (F3::S4d { .. }, _) => f.tag().to_string(), (F3::Zn(5), _) => "e8p5".to_string(), (F3::Zn(4), _) => "e8p4".to_string(), (F3::E8p, Some((r, g))) => format!("e8p dpa r={r} g={g}"), (F3::E8p, None) => "e8p".into(), _ => "frt3".into() }, if pass { "PASS" } else { "FAIL" });
        // Q38_MOE3_BENCH=N: N timed dispatches; eid sets rotate over all E experts (cold DRAM when E is large) vs fixed (SLC warm)
        if let Ok(nb) = std::env::var("Q38_MOE3_BENCH") {
            let nb: usize = nb.parse().unwrap();
            assert!(nb <= 1000, "Q38_MOE3_BENCH={nb}: <= 1000 (AGX safety)");
            let sets: Vec<Vec<u32>> = (0..nb)
                .map(|i| (0..TOPK).map(|j| ((i * TOPK + j) % ne) as u32).collect())
                .collect();
            let ebs: Vec<_> = sets.iter().map(|v| bb(v.as_ptr() as _, 4 * TOPK)).collect();
            let mb = (TOPK * (rows * n * 4 + ng * n * 2)) as f64 / 1e6;
            for kx in &kv {
                let yb = dev.new_buffer((4 * ks * TOPK * n) as u64, sh);
                for (mode, rot) in [
                    ("ramp", true),
                    ("warm", false),
                    ("cold", true),
                    ("warm", false),
                    ("cold", true),
                ] {
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    bind(e, kx, &yb);
                    for i in 0..nb {
                        if rot {
                            e.set_buffer(4, Some(&ebs[i]), 0);
                        }
                        e.dispatch_thread_groups(
                            MTLSize::new(tgs as u64, 1, 1),
                            MTLSize::new(nt as u64, 1, 1),
                        );
                    }
                    e.end_encoding();
                    let t0 = std::time::Instant::now();
                    cb.commit();
                    cb.wait_until_completed();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / nb as f64;
                    println!("moe3bench {nm} {} {mode}: {us:.2} us/dispatch  ({mb:.3} MB weights -> {:.0} GB/s)", kx.0.tag(), mb * 1e3 / us);
                }
            }
            // Q38_MOE3_MT=2,3: fused mt-token egu (all tokens on the same experts: the dedup upper bound) vs mt single dispatches
            if let (false, Ok(mts)) = (per_slot, std::env::var("Q38_MOE3_MT")) {
                let pg = kv[0].1;
                for mt in mts.split(',').map(|v| v.parse::<usize>().unwrap()) {
                    let l2 = dev
                        .new_library_with_source(
                            &format!(
                                "#include <metal_stdlib>\nusing namespace metal;\n{}",
                                gen_egu_f3_mt(&gc, mt)
                            ),
                            &opts,
                        )
                        .unwrap_or_else(|e| panic!("mt MSL: {e}"));
                    let pf = dev
                        .new_compute_pipeline_state_with_function(
                            &l2.get_function(&format!("k_egu_f3_mt{mt}"), None).unwrap(),
                        )
                        .unwrap();
                    println!(
                        "moe3mt mt={mt}: TG mem {} B (single {} B)",
                        pf.static_threadgroup_memory_length(),
                        pg.static_threadgroup_memory_length()
                    );
                    let xm: Vec<f32> = (0..mt * k)
                        .map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 2.0)
                        .collect();
                    let xmb = bb(xm.as_ptr() as _, 4 * xm.len());
                    let per = ks * TOPK * n;
                    let (yf, ys) = (
                        dev.new_buffer((4 * mt * per) as u64, sh),
                        dev.new_buffer((4 * mt * per) as u64, sh),
                    );
                    let go = |fused: bool, nb: usize| -> f64 {
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        for (i, b) in [&pb, &db, &gb].iter().enumerate() {
                            e.set_buffer([0u64, 1, 5][i], Some(b), 0);
                        }
                        for i in 0..nb {
                            e.set_buffer(4, Some(&ebs[i % ebs.len()]), 0);
                            if fused {
                                e.set_compute_pipeline_state(&pf);
                                e.set_buffer(2, Some(&xmb), 0);
                                e.set_buffer(3, Some(&yf), 0);
                                e.dispatch_thread_groups(
                                    MTLSize::new(tgs as u64, 1, 1),
                                    MTLSize::new(nt as u64, 1, 1),
                                );
                            } else {
                                e.set_compute_pipeline_state(pg);
                                for t in 0..mt {
                                    e.set_buffer(2, Some(&xmb), (4 * t * k) as u64);
                                    e.set_buffer(3, Some(&ys), (4 * t * per) as u64);
                                    e.dispatch_thread_groups(
                                        MTLSize::new(tgs as u64, 1, 1),
                                        MTLSize::new(nt as u64, 1, 1),
                                    );
                                }
                            }
                        }
                        e.end_encoding();
                        let t0 = std::time::Instant::now();
                        cb.commit();
                        cb.wait_until_completed();
                        t0.elapsed().as_secs_f64() * 1e6 / nb as f64
                    };
                    go(true, 1);
                    go(false, 1);
                    let (a, b) = unsafe {
                        (
                            std::slice::from_raw_parts(yf.contents() as *const u32, mt * per),
                            std::slice::from_raw_parts(ys.contents() as *const u32, mt * per),
                        )
                    };
                    let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    let mut r = vec![];
                    for _ in 0..3 {
                        go(false, nb);
                        r.push((go(true, nb), go(false, nb)));
                    }
                    let (f, sgl) = r
                        .iter()
                        .fold((f64::MAX, f64::MAX), |a, b| (a.0.min(b.0), a.1.min(b.1)));
                    println!("moe3mt mt={mt}: fused {f:.2} us vs {mt} x single {sgl:.2} us ({:+.1}%), bitwise diffs {diff}/{}", (f / sgl - 1.0) * 100.0, mt * per);
                }
            }
        }
    }
    assert!(ok, "moe3chk FAIL");
}
