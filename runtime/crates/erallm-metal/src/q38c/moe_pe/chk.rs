use super::*;

pub(super) struct ChkCfg {
    pub(super) nm: String,
    pub(super) fm: Vec<u8>,
    pub(super) p: metal::Buffer,
    pub(super) s16: metal::Buffer,
    pub(super) s8: metal::Buffer,
    pub(super) s8v: Vec<u8>,
    pub(super) em: metal::Buffer,
    pub(super) eb: [u32; 2],
}

// ---------------------------------------------------------------- q38c moe3chk Q38_MOE3_PE=1 (Gate-0 / Gate-1)
/// f64 w' of row r of one expert in format f (its single-format words `pe`, K = 32 nc, N = n), scale of group g = sc(g)
fn wrow(
    f: u8,
    pe: &[u32],
    nc: usize,
    n: usize,
    r: usize,
    sc: &dyn Fn(usize) -> f64,
    w: &mut [f64],
) {
    let bit = |b: usize, c: usize, i: usize| (pe[(b * nc + c) * n + r] >> i) & 1;
    for kk in 0..32 * nc {
        let (c, i, b8) = (kk / 32, kk % 32, kk % 32 & !7);
        let dv = sc(kk / 128);
        w[kk] = if f == 3 {
            // main_r58.rs e8p contract: h = plane-0 bit 8b+7, u7 lsb = parity of plane-0 bits 8b..8b+6, w' = sc (u + off)
            let h = bit(0, c, b8 + 7);
            let l = if i % 8 == 7 {
                (0..7).map(|j| bit(0, c, b8 + j)).sum::<u32>() & 1
            } else {
                bit(0, c, i)
            };
            dv * ((l | bit(1, c, i) << 1 | bit(2, c, i) << 2) as f64
                + if h == 1 { -3.25 } else { -3.75 })
        } else {
            // R71 / R74 Zn contract: w' = sc (u - (2^np - 1) / 2 +- 1/4), + for odd parity of the block's plane-0 byte
            let zp = f as usize;
            let u = (0..zp).fold(0u32, |a, b| a | bit(b, c, i) << b) as f64;
            let par = (0..8).map(|j| bit(0, c, b8 + j)).sum::<u32>() & 1;
            dv * (u - ((1u32 << zp) - 1) as f64 / 2.0 + if par == 1 { 0.25 } else { -0.25 })
        };
    }
}
fn f16v(b: u16) -> f64 {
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
}
fn mix_dirs() -> Option<std::collections::BTreeMap<usize, std::path::PathBuf>> {
    std::env::var("Q38_MIX_DIRS").ok().map(|v| {
        v.split(',')
            .map(|kv| {
                let (k, d) = kv.split_once('=').unwrap();
                (k.parse().unwrap(), std::path::PathBuf::from(d))
            })
            .collect()
    })
}
pub fn chk() {
    use metal::*;
    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(d)
    };
    let l = envu("Q38_MOE3_L", 18);
    let dirs = mix_dirs();
    let stores: Option<std::collections::BTreeMap<usize, crate::st::Store>> =
        dirs.as_ref().map(|d| {
            [3usize, 4, 5]
                .into_iter()
                .map(|p| {
                    let f = crate::moe_frt::mix_file(&d[&p], l, p);
                    (
                        p,
                        crate::st::Store::open_filtered(&d[&p], vec![f], &|_, _| true),
                    )
                })
                .collect()
        });
    let sgst = dirs.as_ref().map(|d| {
        let f = d[&3].join("signs.safetensors");
        crate::st::Store::open_filtered(&d[&3], vec![f], &|_, _| true)
    });
    let rn = |m: &str, t: &str| format!("language_model.model.layers.{l}.mlp.switch_mlp.{m}.{t}");
    let ne = match &stores {
        Some(s) => s[&3].info(&rn("gate_proj", "p3")).shape[0],
        None => envu("Q38_MOE3_E", 32),
    };
    assert!(ne >= TOPK);
    let mut z = 0x9E3779B97F4A7C15u64 ^ envu("Q38_PE_SEED", 0) as u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    // the mixed tiers of layer l: Q38_PE_MAN (S4-W1A pe_manifest) or random
    let tiers: [Vec<u8>; 2] = match std::env::var("Q38_PE_MAN") {
        Ok(f) => {
            let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
            let t = |k: &str| -> Vec<u8> {
                j[k][l]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u8)
                    .collect()
            };
            [t("tier_egu_48x512"), t("tier_ed_48x512")]
        }
        Err(_) => {
            let mut g = || (0..ne).map(|_| 3 + (rnd() % 3) as u8).collect::<Vec<u8>>();
            [g(), g()]
        }
    };
    assert!(tiers.iter().all(|t| t.len() == ne));
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let (gc, dc) = (crate::moe_frt::egu_f3_cfg(), crate::moe_frt::edn_f3_cfg());
    let refs = [F3::E8p, F3::Zn(4), F3::Zn(5)];
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    for f in refs {
        src += &crate::moe_frt::gen_egu_f3_as(&gc, f, &crate::moe_frt::egu_f3_name_as(&gc, f));
        src += &crate::moe_frt::gen_edn_f3_as(&dc, f, &crate::moe_frt::edn_f3_name_as(&dc, f));
    }
    // R80 variants: "" (base), n = nz8 (UE4M4 only), z = z3, nz
    let vars: [(&str, PeVar); 4] = [
        ("", PeVar::default()),
        (
            "n",
            PeVar {
                nz8: true,
                z3: false,
            },
        ),
        (
            "z",
            PeVar {
                nz8: false,
                z3: true,
            },
        ),
        (
            "nz",
            PeVar {
                nz8: true,
                z3: true,
            },
        ),
    ];
    for sc8 in [false, true] {
        for (_, v) in vars.iter().filter(|(_, v)| sc8 || !v.nz8) {
            src += &gen_egu_pe_v(&gc, sc8, *v);
            src += &gen_edn_pe_v(&dc, sc8, *v);
        }
    }
    if let Ok(f) = std::env::var("Q38_MOE3_MSL") {
        std::fs::write(&f, &src).unwrap();
    }
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("PE MSL: {e}"));
    let pso = |n: &str| {
        let p = dev
            .new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap();
        println!(
            "pechk {n}: max threads {} TG mem {} B",
            p.max_total_threads_per_threadgroup(),
            p.static_threadgroup_memory_length()
        );
        p
    };
    let sh = MTLResourceOptions::StorageModeShared;
    // a shared buffer of n elements of T (contents as a mutable slice)
    fn nbuf<T>(dev: &metal::Device, n: usize) -> (metal::Buffer, &'static mut [T]) {
        let b = dev.new_buffer(
            (n * std::mem::size_of::<T>()).max(16) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let s = unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut T, n) };
        (b, s)
    }
    // Q38_PE_COPY=1: re-create a filled buffer through new_buffer_with_data (the moe_frt::chk3 allocation path)
    fn recopy<T>(dev: &metal::Device, b: metal::Buffer) -> (metal::Buffer, &'static mut [T]) {
        let b = if std::env::var("Q38_PE_COPY").is_ok_and(|v| v != "0") {
            dev.new_buffer_with_data(
                b.contents() as *const _,
                b.length(),
                metal::MTLResourceOptions::StorageModeShared,
            )
        } else {
            b
        };
        let n = b.length() as usize / std::mem::size_of::<T>();
        let s = unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut T, n) };
        (b, s)
    }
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
    // Q38_MOE_PE + Q38_MOE_MIX + Q38_MODEL: the engine's Loader path (load_pe) of layer l vs this check's mix pack
    let ldm = pe_man().filter(|_| pe_layer(l)).map(|_| {
        let cap = pe_bytes(l, ne) + 4096;
        let mut a = crate::eng::Arena::new(&dev, cap);
        let (egu, ed, pl) = load_pe(
            &mut a,
            &format!("language_model.model.layers.{l}.mlp."),
            l,
            ne,
        );
        (a.into_buf(), egu, ed, pl)
    });
    let mut ok = true;
    let nb = envu("Q38_MOE3_BENCH", 0);
    assert!(nb <= 1000, "Q38_MOE3_BENCH={nb}: <= 1000 (AGX safety)");
    let rtbw: f64 = std::env::var("Q38_PE_RTBW")
        .map(|v| v.parse().unwrap())
        .unwrap_or(4.241);
    let rep = envu("Q38_MOE3_REP", 0);
    let mut summ = vec![];
    for (pi_, (nm, n, k, per_slot)) in [("egu", N_EGU, D, false), ("edn", N_EDN, INTER, true)]
        .into_iter()
        .enumerate()
    {
        let (nc, ng) = (k / 32, k / 128);
        let parts: Vec<(&str, usize)> = if per_slot {
            vec![("down_proj", N_EDN)]
        } else {
            vec![("gate_proj", INTER), ("up_proj", INTER)]
        };
        let r0 = parts[0].1;
        let part = |i: usize| if (i % n) >= r0 { 1usize } else { 0 };
        // the single-format arrays (the ref kernels' buffers): P_f [E][rows_f][N], SC_f [E][ng][N]
        let mut pf: std::collections::BTreeMap<u8, (Buffer, &'static mut [u32])> =
            Default::default();
        let mut sf: std::collections::BTreeMap<u8, (Buffer, &'static mut [u16])> =
            Default::default();
        for f in [3u8, 4, 5] {
            let f3 = F3::of_planes(f as usize);
            let rows = f3.rows(nc);
            let (pb, p) = nbuf::<u32>(&dev, ne * rows * n);
            let (sb, s) = nbuf::<u16>(&dev, ne * ng * n);
            match &stores {
                Some(st) => {
                    let st = &st[&(f as usize)];
                    for (pi, (m, r0)) in parts.iter().enumerate() {
                        let sp = st.bytes(&rn(m, f3.pn()));
                        let sp = unsafe {
                            std::slice::from_raw_parts(sp.as_ptr() as *const u32, sp.len() / 4)
                        };
                        let sd = st.bytes(&rn(m, "sc"));
                        let sd = unsafe {
                            std::slice::from_raw_parts(sd.as_ptr() as *const u16, sd.len() / 2)
                        };
                        assert_eq!((sp.len(), sd.len()), (ne * rows * r0, ne * ng * r0));
                        for e in 0..ne {
                            crate::moe_frt::f3_cat_expert(
                                f3,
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
                                s[dst..dst + r0].copy_from_slice(&sd[(e * ng + gi) * r0..][..*r0]);
                            }
                        }
                    }
                }
                None => {
                    for w in p.iter_mut() {
                        *w = rnd() as u32;
                    }
                    for h in s.iter_mut() {
                        *h = 0x1000 + (rnd() % 0x800) as u16;
                    }
                }
            }
            let (pb, p) = recopy(&dev, pb);
            let (sb, s) = recopy(&dev, sb);
            pf.insert(f, (pb, p));
            sf.insert(f, (sb, s));
        }
        let sg: Vec<f32> = match &sgst {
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
        let nx = if per_slot { TOPK * k } else { k };
        let x: Vec<f32> = (0..nx)
            .map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 2.0)
            .collect();
        let (xb, gb) = (
            dev.new_buffer_with_data(x.as_ptr() as _, 4 * nx as u64, sh),
            dev.new_buffer_with_data(sg.as_ptr() as _, 4 * k as u64, sh),
        );
        let ks = if per_slot { 1 } else { gc.ks };
        let (tgs, nt) = if per_slot {
            (dc.tgs(), dc.threads())
        } else {
            (gc.tgs(), gc.threads())
        };
        let refn = |f: F3| {
            if per_slot {
                crate::moe_frt::edn_f3_name_as(&dc, f)
            } else {
                crate::moe_frt::egu_f3_name_as(&gc, f)
            }
        };
        let pen = |sc8: bool, v: PeVar| {
            if per_slot {
                edn_pe_name_v(&dc, sc8, v)
            } else {
                egu_pe_name_v(&gc, sc8, v)
            }
        };
        let ps_ref: Vec<ComputePipelineState> = refs.iter().map(|&f| pso(&refn(f))).collect();
        let ps_pe = [
            pso(&pen(false, PeVar::default())),
            pso(&pen(true, PeVar::default())),
        ];
        // R80 variant pipelines: (arm prefix, pso, sc8)
        let ps_var: Vec<(String, ComputePipelineState, bool)> = [false, true]
            .into_iter()
            .flat_map(|sc8| {
                vars.iter()
                    .filter(move |(t, v)| !t.is_empty() && (sc8 || !v.nz8))
                    .map(move |(t, v)| (sc8, *t, *v))
            })
            .map(|(sc8, t, v)| {
                (
                    format!("pe{}{t}", if sc8 { 8 } else { 16 }),
                    pso(&pen(sc8, v)),
                    sc8,
                )
            })
            .collect();
        // configs: all-3 / all-4 / all-5 (P / SC = the single-format buffers) and the mix (packed)
        let mut cfgs: Vec<ChkCfg> = vec![];
        let mk_em = |fm: &[u8], eb: [u32; 2]| {
            let v = pe_em(fm, nc, n, ng, eb);
            dev.new_buffer_with_data(v.as_ptr() as _, 4 * v.len() as u64, sh)
        };
        let enc8 = |s: &[u16]| -> ([u32; 2], Vec<u8>) {
            let col = |pi: usize| -> Vec<u16> {
                s.chunks_exact(n)
                    .flat_map(|rw| rw[pi * r0..(pi + 1) * r0].to_vec())
                    .collect()
            };
            let e0 = ue4m4_eb(&col(0));
            let eb = [
                e0,
                if parts.len() == 2 {
                    ue4m4_eb(&col(1))
                } else {
                    e0
                },
            ];
            (
                eb,
                s.iter()
                    .enumerate()
                    .map(|(i, &h)| ue4m4_enc(h, eb[part(i)]))
                    .collect(),
            )
        };
        for f in [3u8, 4, 5] {
            let fm = vec![f; ne];
            let (eb, v8) = enc8(&sf[&f].1);
            cfgs.push(ChkCfg {
                nm: format!("all{f}"),
                em: mk_em(&fm, eb),
                fm,
                p: pf[&f].0.clone(),
                s16: sf[&f].0.clone(),
                s8: dev.new_buffer_with_data(v8.as_ptr() as _, v8.len() as u64, sh),
                s8v: v8,
                eb,
            });
        }
        {
            let fm = tiers[pi_].clone();
            let (pb, p) = nbuf::<u32>(&dev, pe_words(&fm, nc, n));
            let (sb, s) = nbuf::<u16>(&dev, ne * ng * n);
            let mut off = 0;
            for e in 0..ne {
                let f = fm[e];
                let w = F3::of_planes(f as usize).rows(nc) * n;
                p[off..off + w].copy_from_slice(&pf[&f].1[e * w..(e + 1) * w]);
                off += w;
                s[e * ng * n..(e + 1) * ng * n]
                    .copy_from_slice(&sf[&f].1[e * ng * n..(e + 1) * ng * n]);
            }
            let (pb, p) = recopy::<u32>(&dev, pb);
            let (sb, s) = recopy::<u16>(&dev, sb);
            let (eb, v8) = enc8(s);
            println!("pechk {nm} mix tiers E8P3 / E8P4 / E8P5 = {} / {} / {} (storage {:.3} b/w), UE4M4 eb {eb:?}", fm.iter().filter(|&&v| v == 3).count(), fm.iter().filter(|&&v| v == 4).count(), fm.iter().filter(|&&v| v == 5).count(), fm.iter().map(|&v| v as f64 + 0.125).sum::<f64>() / ne as f64);
            // UE4M4 vs FP16 scale error (the quantisation of the scales themselves)
            let (mut mx, mut se) = (0f64, 0f64);
            for (i, &h) in s.iter().enumerate() {
                let (a, b) = (f16v(h), f16v(ue4m4_dec(v8[i], eb[part(i)])));
                let r = (b - a).abs() / a;
                mx = mx.max(r);
                se += r * r;
            }
            println!(
                "pechk {nm} UE4M4 scale rel err: max {mx:.4e} rms {:.4e} ({} scales)",
                (se / s.len() as f64).sqrt(),
                s.len()
            );
            // R78 arena check: the engine Loader (load_pe) layout of this layer vs this pack, word for word
            if let Some((ab, egu, ed, pl)) = &ldm {
                let mm = if per_slot { ed } else { egu };
                let base = ab.contents() as *const u8;
                let em = pe_em(&fm, nc, n, ng, if pl.sc8 { eb } else { [0, 0] });
                let lp = unsafe {
                    std::slice::from_raw_parts(base.add(mm.q as usize) as *const u32, p.len())
                };
                let le = unsafe {
                    std::slice::from_raw_parts(
                        base.add(if per_slot { pl.em_d } else { pl.em_g } as usize) as *const u32,
                        em.len(),
                    )
                };
                let mut bad = lp.iter().zip(p.iter()).filter(|(a, b)| a != b).count()
                    + le.iter().zip(&em).filter(|(a, b)| a != b).count();
                let mut tot = p.len() + em.len();
                if pl.sc8 {
                    let ls =
                        unsafe { std::slice::from_raw_parts(base.add(mm.sb as usize), v8.len()) };
                    bad += ls.iter().zip(&v8).filter(|(a, b)| a != b).count();
                    tot += v8.len();
                } else {
                    let ls = unsafe {
                        std::slice::from_raw_parts(base.add(mm.sb as usize) as *const u16, s.len())
                    };
                    bad += ls.iter().zip(s.iter()).filter(|(a, b)| a != b).count();
                    tot += s.len();
                }
                let lg = unsafe {
                    std::slice::from_raw_parts(base.add(mm.sg as usize) as *const f32, k)
                };
                bad += lg
                    .iter()
                    .zip(&sg)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                tot += k;
                println!("pechk {nm} Loader load_pe arena vs check pack ({}): {bad} differing words of {tot} {}", if pl.sc8 { "UE4M4" } else { "FP16" }, if bad == 0 { "PASS" } else { "FAIL" });
                ok &= bad == 0;
            }
            cfgs.push(ChkCfg {
                nm: "mix".into(),
                em: mk_em(&fm, eb),
                fm,
                p: pb,
                s16: sb,
                s8: dev.new_buffer_with_data(v8.as_ptr() as _, v8.len() as u64, sh),
                s8v: v8,
                eb,
            });
        }
        let run1 = |ps: &ComputePipelineState,
                    p: &Buffer,
                    s: &Buffer,
                    em: Option<&Buffer>,
                    eb: &Buffer|
         -> Buffer {
            let yb = dev.new_buffer((4 * ks * TOPK * n) as u64, sh);
            unsafe {
                std::ptr::write_bytes(yb.contents() as *mut f32, 0xff, ks * TOPK * n);
            } // NaN prefill
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(ps);
            for (i, b) in [p, s, &xb, &yb, eb, &gb].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            if let Some(m) = em {
                e.set_buffer(6, Some(m), 0);
            }
            e.dispatch_thread_groups(
                MTLSize::new(tgs as u64, 1, 1),
                MTLSize::new(nt as u64, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            yb
        };
        let slots = |yb: &Buffer| -> Vec<Vec<f64>> {
            let y =
                unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, ks * TOPK * n) };
            (0..TOPK)
                .map(|sl| {
                    (0..n)
                        .map(|r| (0..ks).map(|s| y[(s * TOPK + sl) * n + r] as f64).sum())
                        .collect()
                })
                .collect()
        };
        // ---- Gate-0: every config x {FP16, UE4M4} vs the f64 reference of the single-format exports
        // Q38_PE_G0=0 (bench probes): skip the f64 checks
        let g0 = std::env::var("Q38_PE_G0").map(|v| v != "0").unwrap_or(true);
        for c in cfgs.iter().filter(|_| g0) {
            // eid: the last expert first, then (mix) one expert of every format, then random distinct
            let mut eid: Vec<u32> = vec![ne as u32 - 1];
            for f in [3u8, 4, 5] {
                if let Some(e) = c.fm.iter().position(|&v| v == f) {
                    if !eid.contains(&(e as u32)) {
                        eid.push(e as u32);
                    }
                }
            }
            while eid.len() < TOPK {
                let e = (rnd() % ne as u64) as u32;
                if !eid.contains(&e) {
                    eid.push(e);
                }
            }
            let ebuf = dev.new_buffer_with_data(eid.as_ptr() as _, 4 * TOPK as u64, sh);
            for sc8 in [false, true] {
                let yb = run1(
                    &ps_pe[sc8 as usize],
                    &c.p,
                    if sc8 { &c.s8 } else { &c.s16 },
                    Some(&c.em),
                    &ebuf,
                );
                let fin = unsafe {
                    std::slice::from_raw_parts(yb.contents() as *const f32, ks * TOPK * n)
                }
                .iter()
                .all(|v| v.is_finite());
                let g = slots(&yb);
                // per slot in parallel: (max err rot, max err org, max |y|)
                let res: Vec<(f64, f64, f64)> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..TOPK)
                        .map(|slot| {
                            let (ex, g, x, sg, pf, sf, fm, s8v, eb) = (
                                eid[slot] as usize,
                                &g[slot],
                                &x,
                                &sg,
                                &pf,
                                &sf,
                                &c.fm,
                                &c.s8v,
                                c.eb,
                            );
                            sc.spawn(move || {
                                let f = fm[ex];
                                let rows = F3::of_planes(f as usize).rows(nc);
                                let pe = &pf[&f].1[ex * rows * n..(ex + 1) * rows * n];
                                let sv = &sf[&f].1;
                                let xs = &x[if per_slot { slot * k } else { 0 }..][..k];
                                let mut xr: Vec<f64> =
                                    (0..k).map(|i| xs[i] as f64 * sg[i] as f64).collect();
                                for blk in xr.chunks_mut(128) {
                                    fwht(blk);
                                }
                                let (mut er, mut eo, mut ym) = (0f64, 0f64, 0f64);
                                let mut w = vec![0f64; k];
                                for r in 0..n {
                                    let scf = |gi: usize| {
                                        let i = (ex * ng + gi) * n + r;
                                        if sc8 {
                                            f16v(ue4m4_dec(s8v[i], eb[part(i)]))
                                        } else {
                                            f16v(sv[i])
                                        }
                                    };
                                    wrow(f, pe, nc, n, r, &scf, &mut w);
                                    let yr: f64 = (0..k).map(|i| w[i] * xr[i]).sum();
                                    for blk in w.chunks_mut(128) {
                                        fwht(blk);
                                    }
                                    let yo: f64 =
                                        (0..k).map(|i| w[i] * sg[i] as f64 * xs[i] as f64).sum();
                                    er = er.max((g[r] - yr).abs());
                                    eo = eo.max((g[r] - yo).abs());
                                    ym = ym.max(yr.abs());
                                }
                                (er, eo, ym)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let (er, eo, ym) = res.iter().fold((0f64, 0f64, 0f64), |a, b| {
                    (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2))
                });
                let tol = 1e-5 * ym;
                let pass = er <= tol && eo <= tol && fin;
                println!("pechk {nm} {} {} (E = {ne}, eid {eid:?}, fmts {:?}): max|y| {ym:.4e}  max err vs W'x' {er:.3e}  vs Wx {eo:.3e}  rel tol {tol:.1e}  abs<=1e-6 {}  finite {fin}  {}",
                    c.nm, if sc8 { "UE4M4" } else { "FP16" }, eid.iter().map(|&e| c.fm[e as usize]).collect::<Vec<_>>(), er <= 1e-6 && eo <= 1e-6, if pass { "PASS" } else { "FAIL" });
                ok &= pass;
                // R80 nz8: branchless UE4M4 decode, bitwise the base pe8 kernel when the codes have no 0 byte
                if sc8 {
                    let z = c.s8v.iter().filter(|&&b| b == 0).count();
                    let psn = &ps_var.iter().find(|x| x.0 == "pe8n").unwrap().1;
                    let yn = run1(psn, &c.p, &c.s8, Some(&c.em), &ebuf);
                    let (y1, y2) = unsafe {
                        (
                            std::slice::from_raw_parts(yb.contents() as *const u32, ks * TOPK * n),
                            std::slice::from_raw_parts(yn.contents() as *const u32, ks * TOPK * n),
                        )
                    };
                    let nd = y1.iter().zip(y2).filter(|(a, b)| a != b).count();
                    println!("pechk {nm} {} UE4M4 nz8 vs base: bitwise diffs {nd}/{} (zero codes {z}) {}", c.nm, ks * TOPK * n, if z > 0 { "n/a" } else if nd == 0 { "PASS" } else { "FAIL" });
                    ok &= z > 0 || nd == 0;
                }
                // all-k FP16: the fused kernel vs the single-format kernel (same codes / scales; T fold location differs)
                if !sc8 && c.nm != "mix" {
                    let fi = c.fm[0] as usize - 3;
                    let yr = run1(&ps_ref[fi], &c.p, &c.s16, None, &ebuf);
                    let gr = slots(&yr);
                    let d = g
                        .iter()
                        .flatten()
                        .zip(gr.iter().flatten())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f64, f64::max);
                    let (y1, y2) = unsafe {
                        (
                            std::slice::from_raw_parts(yb.contents() as *const u32, ks * TOPK * n),
                            std::slice::from_raw_parts(yr.contents() as *const u32, ks * TOPK * n),
                        )
                    };
                    let nd = y1.iter().zip(y2).filter(|(a, b)| a != b).count();
                    println!("pechk {nm} {} fused vs single-format {}: max |dy| {d:.3e}, bitwise diffs {nd}/{} (fold {})", c.nm, refn(refs[fi]), ks * TOPK * n, pe_fold_of(per_slot));
                }
            }
        }
        // ---- Gate-1 bench: same-job arms, cold (eid sets rotating over the experts) forward then reverse, warm (fixed set) once
        if nb > 0 {
            chk_bench::run_gate1_bench(
                &dev, &q, nm, n, nc, ng, ne, ks, tgs, nt, nb, rtbw, rep, &xb, &gb, &ps_ref, &ps_pe,
                &ps_var, &cfgs, &mut rnd, &mut summ,
            );
        }
    }
    for (nm, f, r, p16, p8) in &summ {
        println!("pesum {nm} all{f} ref {r:.2} pe16 {p16:.2} pe8 {p8:.2}");
    }
    assert!(ok, "pechk FAIL");
    println!("pechk PASS");
}
