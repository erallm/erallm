use super::*;

/// Q38_MOE_PE=<json> (S4-W1A pe_manifest format: tier_egu_48x512 / tier_ed_48x512, values 3 / 4 / 5) with Q38_MOE_MIX +
/// Q38_MIX_DIRS (the 3 / 4 / 5 export dirs; layers outside Q38_PE_LAYERS keep the Q38_MOE_MIX per-layer formats);
/// Q38_PE_LAYERS=a,b,.. (default: all 48); Q38_PE_SC8=1: UE4M4 scales (the export's .sc8 + .sc8_eb when present, else .sc
/// converted at load with eb per tensor)
pub struct PeMan {
    pub egu: Vec<Vec<u8>>,
    pub ed: Vec<Vec<u8>>,
    pub layers: Vec<usize>,
}
pub fn pe_man() -> Option<&'static PeMan> {
    static V: std::sync::OnceLock<Option<PeMan>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let f = std::env::var("Q38_MOE_PE").ok()?;
        assert!(
            crate::moe_frt::moe_mix().is_some(),
            "Q38_MOE_PE needs Q38_MOE_MIX + Q38_MIX_DIRS"
        );
        let j: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&f).unwrap_or_else(|e| panic!("Q38_MOE_PE={f}: {e}")),
        )
        .unwrap();
        let t = |k: &str| -> Vec<Vec<u8>> {
            j[k].as_array()
                .unwrap_or_else(|| panic!("Q38_MOE_PE: no {k}"))
                .iter()
                .map(|r| {
                    r.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| {
                            let v = v.as_u64().unwrap() as u8;
                            assert!((3..=5).contains(&v));
                            v
                        })
                        .collect()
                })
                .collect()
        };
        let (egu, ed) = (t("tier_egu_48x512"), t("tier_ed_48x512"));
        let layers: Vec<usize> = match std::env::var("Q38_PE_LAYERS") {
            Ok(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
            Err(_) => (0..egu.len()).collect(),
        };
        println!(
            "Q38_MOE_PE {f}: per-expert layers {layers:?}, scales {}",
            if pe_sc8() { "UE4M4" } else { "FP16" }
        );
        Some(PeMan { egu, ed, layers })
    })
    .as_ref()
}
pub fn pe_sc8() -> bool {
    std::env::var("Q38_PE_SC8").is_ok_and(|v| v != "0")
}
pub fn pe_layer(l: usize) -> bool {
    pe_man().is_some_and(|m| m.layers.contains(&l))
}
/// arena offsets of a PE layer's meta tables
#[derive(Clone, Copy)]
pub struct PeL {
    pub em_g: u64,
    pub em_d: u64,
    pub sc8: bool,
}
/// arena bytes of PE layer l (P + SC + EM + sign per projection, 256 B alignment each)
pub fn pe_bytes(l: usize, ne: usize) -> usize {
    let m = pe_man().unwrap();
    let scb = if pe_sc8() { 1 } else { 2 };
    let one = |f: &[u8], nc: usize, n: usize, k: usize| {
        4 * pe_words(f, nc, n) + ne * (k / 128) * n * scb + 16 * (1 + ne) + 4 * k + 4 * 256
    };
    one(&m.egu[l], 80, N_EGU, D) + one(&m.ed[l], 20, N_EDN, INTER)
}
struct Src {
    st: crate::st::Store,
    f: std::fs::File,
}
impl Src {
    fn read(&self, name: &str, off: usize, dst: &mut [u8]) {
        use std::os::unix::fs::FileExt;
        let i = self.st.info(name);
        assert!(
            off + dst.len() <= i.end - i.start,
            "{name}: read past the end"
        );
        self.f.read_exact_at(dst, (i.start + off) as u64).unwrap();
    }
    fn has(&self, name: &str) -> bool {
        self.st.t.contains_key(name)
    }
}
fn src_of(l: usize, p: usize) -> Src {
    let d = &crate::moe_frt::moe_mix().unwrap().dirs[&p];
    let f = crate::moe_frt::mix_file(d, l, p);
    Src {
        st: crate::st::Store::open_filtered_staged(d, vec![f.clone()], &|_, _| true),
        f: crate::eng::nocache_open(&f),
    }
}
fn as_u8<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
/// R78 Loader path of a Q38_MOE_PE layer (main-layer mlp prefix m, layer l): (egu, ed, meta) in the packing contract above
pub(crate) fn load_pe(
    a: &mut crate::eng::Arena,
    m: &str,
    l: usize,
    ne: usize,
) -> (crate::eng::M, crate::eng::M, PeL) {
    let man = pe_man().unwrap();
    // only the formats this layer uses (E8P4 exports exist for a few layers only)
    let srcs: std::collections::BTreeMap<usize, Src> = [3usize, 4, 5]
        .into_iter()
        .filter(|&p| {
            man.egu[l]
                .iter()
                .chain(&man.ed[l])
                .any(|&x| x as usize == p)
        })
        .map(|p| (p, src_of(l, p)))
        .collect();
    let sc8 = pe_sc8();
    let sg = &crate::moe_frt::moe_mix().unwrap().dirs[&3].join("signs.safetensors");
    let sgs = Src {
        st: crate::st::Store::open_filtered_staged(
            sg.parent().unwrap(),
            vec![sg.clone()],
            &|_, _| true,
        ),
        f: crate::eng::nocache_open(sg),
    };
    let mut out = vec![];
    let mut ems = vec![];
    // (fmts, parts (tensor, rows), K, N)
    for (fm, parts, k, n) in [
        (
            &man.egu[l],
            vec![("gate_proj", INTER), ("up_proj", INTER)],
            D,
            N_EGU,
        ),
        (&man.ed[l], vec![("down_proj", N_EDN)], INTER, N_EDN),
    ] {
        assert_eq!(
            fm.len(),
            ne,
            "Q38_MOE_PE layer {l}: {} experts, model {ne}",
            fm.len()
        );
        let (nc, ng) = (k / 32, k / 128);
        let cnt = |f: u8| fm.iter().filter(|&&x| x == f).count();
        println!(
            "moe3 PE {m} {}: E8P3 / E8P4 / E8P5 experts {} / {} / {}, scales {}",
            parts[0].0,
            cnt(3),
            cnt(4),
            cnt(5),
            if sc8 { "UE4M4" } else { "FP16" }
        );
        let (qo, qd) = a.alloc(4 * pe_words(fm, nc, n));
        let qd =
            unsafe { std::slice::from_raw_parts_mut(qd.as_mut_ptr() as *mut u32, qd.len() / 4) };
        let mut sc16 = vec![0u16; ne * ng * n];
        // UE4M4 from the exports (.sc8 + .sc8_eb in every format's file) or converted from .sc with eb per part
        let has8 = sc8
            && parts.iter().all(|(t, _)| {
                srcs.values()
                    .all(|s| s.has(&format!("{m}switch_mlp.{t}.sc8")))
            });
        let eb_of = |p: usize, t: &str| -> u32 {
            let mut x = [0u8; 4];
            srcs[&p].read(&format!("{m}switch_mlp.{t}.sc8_eb"), 0, &mut x);
            u32::from_le_bytes(x)
        };
        let mut v8 = if has8 { vec![0u8; ne * ng * n] } else { vec![] };
        let mut off = 0usize;
        let (mut w, mut buf, mut b8) = (vec![], vec![], vec![]);
        for e in 0..ne {
            let f3 = F3::of_planes(fm[e] as usize);
            let src = &srcs[&(fm[e] as usize)];
            let rows = f3.rows(nc);
            let dst = &mut qd[off..off + rows * n];
            for (pi, (t, r0)) in parts.iter().enumerate() {
                w.resize(rows * r0, 0u32);
                src.read(
                    &format!("{m}switch_mlp.{t}.{}", f3.pn()),
                    e * rows * r0 * 4,
                    as_u8(&mut w),
                );
                if parts.len() == 1 {
                    dst.copy_from_slice(&w);
                } else {
                    crate::moe_frt::f3_cat_expert(f3, nc, &w, dst, *r0, n, pi);
                }
                buf.resize(ng * r0, 0u16);
                src.read(
                    &format!("{m}switch_mlp.{t}.sc"),
                    e * ng * r0 * 2,
                    as_u8(&mut buf),
                );
                for gi in 0..ng {
                    let d0 = (e * ng + gi) * n + pi * r0;
                    sc16[d0..d0 + r0].copy_from_slice(&buf[gi * r0..(gi + 1) * r0]);
                }
                if has8 {
                    // rebase to the packed part's bias (the E8P3 file's): b' = b + 16 (eb_f - eb_3)
                    let dl = 16 * (eb_of(fm[e] as usize, t) as i64 - eb_of(3, t) as i64);
                    b8.resize(ng * r0, 0u8);
                    src.read(&format!("{m}switch_mlp.{t}.sc8"), e * ng * r0, &mut b8);
                    for gi in 0..ng {
                        for j in 0..*r0 {
                            let b = b8[gi * r0 + j] as i64;
                            let nb = if b == 0 { 0 } else { b + dl };
                            assert!(b == 0 || (1..=255).contains(&nb), "UE4M4 rebase overflow");
                            v8[(e * ng + gi) * n + pi * r0 + j] = nb as u8;
                        }
                    }
                }
            }
            off += rows * n;
        }
        let r0 = parts[0].1;
        let part = |i: usize| if (i % n) >= r0 { 1 } else { 0 };
        let ebs: [u32; 2] = if !sc8 {
            [0, 0]
        } else if has8 {
            let e0 = eb_of(3, parts[0].0);
            [
                e0,
                if parts.len() == 2 {
                    eb_of(3, parts[1].0)
                } else {
                    e0
                },
            ]
        } else {
            let col = |pi: usize| -> Vec<u16> {
                sc16.chunks_exact(n)
                    .flat_map(|rw| rw[pi * r0..(pi + 1) * r0].to_vec())
                    .collect()
            };
            let e0 = ue4m4_eb(&col(0));
            [
                e0,
                if parts.len() == 2 {
                    ue4m4_eb(&col(1))
                } else {
                    e0
                },
            ]
        };
        let so = if sc8 {
            let (so, sd) = a.alloc(ne * ng * n);
            if has8 {
                sd.copy_from_slice(&v8);
            } else {
                for (i, &h) in sc16.iter().enumerate() {
                    sd[i] = ue4m4_enc(h, ebs[part(i)]);
                }
            }
            // R80 Q38_PE_NZ8: the branchless decode maps byte 0 to 2^(eb - 15), not 0
            let nz = sd.iter().filter(|&&b| b == 0).count();
            assert!(
                nz == 0 || !PeVar::env().nz8,
                "Q38_PE_NZ8=1: layer {l} {}: {nz} zero UE4M4 bytes (run with Q38_PE_NZ8=0)",
                parts[0].0
            );
            if nz > 0 {
                println!("moe3 PE {m} {}: {nz} zero UE4M4 bytes", parts[0].0);
            }
            so
        } else {
            let (so, sd) = a.alloc(2 * sc16.len());
            sd.copy_from_slice(unsafe {
                std::slice::from_raw_parts(sc16.as_ptr() as *const u8, 2 * sc16.len())
            });
            so
        };
        let em = pe_em(fm, nc, n, ng, ebs);
        let (eo, ed_) = a.alloc(4 * em.len());
        ed_.copy_from_slice(unsafe {
            std::slice::from_raw_parts(em.as_ptr() as *const u8, 4 * em.len())
        });
        let (go, gd) = a.alloc(4 * k);
        sgs.read(&format!("__sign_{k}"), 0, gd);
        let mut xf = [0u8; 4];
        sgs.read(&format!("__xf_{k}"), 0, &mut xf);
        assert_eq!(i32::from_le_bytes(xf), 128, "__xf_{k}: Hadamard block 128");
        if sc8 {
            println!(
                "moe3 PE {m} {}: UE4M4 eb {ebs:?}{}",
                parts[0].0,
                if has8 {
                    " (export .sc8)"
                } else {
                    " (converted from .sc)"
                }
            );
        }
        out.push(crate::eng::M {
            q: qo,
            sb: so,
            n: ne * n,
            k,
            bits: 3,
            gs: 128,
            sg: go,
            fr: true,
        });
        ems.push(eo);
    }
    let ed = out.pop().unwrap();
    let egu = out.pop().unwrap();
    (
        egu,
        ed,
        PeL {
            em_g: ems[0],
            em_d: ems[1],
            sc8,
        },
    )
}
