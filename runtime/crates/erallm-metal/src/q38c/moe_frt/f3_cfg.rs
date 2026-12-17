use super::*;

/// egu: N = 1280 = [gate 640 | up 640] of the expert (the loader concatenates the gate / up exports), K = 2560;
/// edn: N = 2560, K = 640. Same grid / partial layout as the SEP egu / edn (k_frsum_act unchanged); x rotated in the TG.
/// Q38_EGU3_ET / Q38_EGU3_RG / Q38_EDN3_RG: work split only (experts per TG, row simdgroups per TG); the per-row summation
/// order (ks, kb, sgk) is unchanged, so outputs stay bit-identical
fn envu(k: &str) -> Option<usize> {
    std::env::var(k).ok().map(|v| v.parse().unwrap())
}
pub fn egu_f3_cfg() -> EguCfg {
    let b = egu_cfg();
    EguCfg {
        dyn_p: false,
        e_tg: envu("Q38_EGU3_ET").unwrap_or(b.e_tg),
        rg: envu("Q38_EGU3_RG").unwrap_or(b.rg),
        ..b
    }
}
pub fn edn_f3_cfg() -> EdnCfg {
    let b = edn_cfg();
    EdnCfg {
        dyn_p: false,
        rg: envu("Q38_EDN3_RG").unwrap_or(b.rg),
        ..b
    }
}
pub fn egu_f3_name(c: &EguCfg) -> String {
    c.name().replacen("k_egu_sp", "k_egu_f3", 1)
}
pub fn edn_f3_name(c: &EdnCfg) -> String {
    c.name().replacen("k_edn_sp", "k_edn_f3", 1)
}

/// E8P v3 (q38c_e8p_3plane_v3, factory/bench_e8/main_r58.rs k_e8p_m1): the FRT3 3-plane layout with the E8 coset bit h stored in
/// plane-0 bit 8b+7 of every 8-block (u7's lsb = parity of the block's other 7 plane-0 bits); w' = sc (u + (h ? -3.25 : -3.75)),
/// sc = the .sc tensor as is (FRT3: 36 d3). The LUT dot of the stored codes is corrected per 8-block by
/// (par - h) x'_7 + (h ? +0.25 : -0.25) sum8(x'). Q38_E8P=1/0 forces it; default: on when the Q38_DENSE3 (or moe3chk
/// Q38_MOE3_REAL) dir holds *_e8p.safetensors. One format per process (the f3 kernels are compiled for one of the two).
pub fn e8p_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_E8P") {
        Ok(v) => v != "0",
        Err(_) => ["Q38_DENSE3", "Q38_MOE3_REAL"]
            .iter()
            .filter_map(|k| std::env::var(k).ok())
            .any(|d| {
                std::fs::read_dir(&d)
                    .map(|r| {
                        r.flatten().any(|f| {
                            f.file_name()
                                .to_string_lossy()
                                .ends_with("_e8p.safetensors")
                        })
                    })
                    .unwrap_or(false)
            }),
    })
}

/// R71 E8P5 (q38c_e8p5_5plane_v1, p2_wave4 export; .p5 u32 [E][5][K/32][N] + .sc f16 [E][K/128][N], group 128):
/// plane b = bit b of the 5-bit code u (LSB first), word c bit i = weight 32c + i (the FRT3 / E8P plane layout with 5 planes);
/// w' = sc (u - 15.5 + δ), δ = +1/4 when the 8-block's sum of codes is odd (= parity of its plane-0 byte), else -1/4 (the E8
/// D8 / D8 + 1/2 coset, no stored bit); W = (W' blockdiag(H_128 / sqrt 128)) diag(sgn), the v3 __sign_<K> vectors.
/// T tables: sum_b 2^b T[nib_b] = sum u x' - 31/2 S4' (the 15.5 centring for free); -1/4 S8' folded into T (each entry of a
/// 4-group gets -S4'/124), + 1/2 S8' of every odd-parity 8-block (SWAR byte parity of p0).
/// Q38_E8P5=1/0 forces it; default: on when the Q38_DENSE3 (or moe3chk Q38_MOE3_REAL) dir holds *_e8p5.safetensors
pub fn e8p5_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_E8P5") {
        Ok(v) => v != "0",
        Err(_) => ["Q38_DENSE3", "Q38_MOE3_REAL"]
            .iter()
            .filter_map(|k| std::env::var(k).ok())
            .any(|d| {
                std::fs::read_dir(&d)
                    .map(|r| {
                        r.flatten().any(|f| {
                            f.file_name()
                                .to_string_lossy()
                                .ends_with("_e8p5.safetensors")
                        })
                    })
                    .unwrap_or(false)
            }),
    })
}
/// R74 E8P4 (q38c_e8p4_4plane_ste_v1, p2_wave9 export; .p4 u32 [E][4][K/32][N] + .sc f16 [E][K/128][N]): the E8P5 contract
/// with 4 planes, w' = sc (u - 7.5 + δ), δ = +1/4 for an odd-parity 8-block (sum of codes), else -1/4.
/// Q38_E8P4=1/0 forces it; default: on when the Q38_DENSE3 (or moe3chk Q38_MOE3_REAL) dir holds *_e8p4.safetensors
pub fn e8p4_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_E8P4") {
        Ok(v) => v != "0",
        Err(_) => ["Q38_DENSE3", "Q38_MOE3_REAL"]
            .iter()
            .filter_map(|k| std::env::var(k).ok())
            .any(|d| {
                std::fs::read_dir(&d)
                    .map(|r| {
                        r.flatten().any(|f| {
                            f.file_name()
                                .to_string_lossy()
                                .ends_with("_e8p4.safetensors")
                        })
                    })
                    .unwrap_or(false)
            }),
    })
}
/// routed-expert code format of one f3 kernel: FRT3 (.p3 + .d3), E8P v3 (.p3 + .sc, stored coset bit), or Zn(np) = the
/// zero-entropy np-plane E8P family (.p4 / .p5 + .sc, implicit coset = block parity of plane 0: E8P4 / E8P5)
/// R76 S4D_14b (q38c_s4d14_z4_v1, S3-W2A export): .s4p u32 [E][K*7/64][N] = per expert S [K/32][N] (sign bit i = weight
/// 32c + i) | IL uint2 [K/32][N] (low 8 index bits of the 8 4-vectors of a chunk) | IH [K/64][N] (2 high bits, chunk 2p in bits
/// 0..15, 2p + 1 in 16..31) + .sc f16 [E][K/128][N]; w'_(4v+k) = sc s_(4v+k) C[lo | hi << 8][k], C = __lut_s4d14 half4 [1024]
/// = roll(__lut_s4d14z [256], r = hi) (r = 1 -> .wxyz). full: the kernel reads the materialised 8 KB LUT, else the 2 KB Z4 base
/// + 2 selects; cst: the LUT in the constant address space, else staged into threadgroup memory. 3.625 b/w, no coset term
/// Q38_S4D=1/0 forces it; default: on when the Q38_DENSE3 (or moe3chk Q38_MOE3_REAL) dir holds *_s4d14.safetensors
pub fn s4d_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_S4D") {
        Ok(v) => v != "0",
        Err(_) => ["Q38_DENSE3", "Q38_MOE3_REAL"]
            .iter()
            .filter_map(|k| std::env::var(k).ok())
            .any(|d| {
                std::fs::read_dir(&d)
                    .map(|r| {
                        r.flatten().any(|f| {
                            f.file_name()
                                .to_string_lossy()
                                .ends_with("_s4d14.safetensors")
                        })
                    })
                    .unwrap_or(false)
            }),
    })
}
/// the S4D kernel variant of the process: Q38_S4D_FULL=1 -> (a) 8 KB materialised LUT (default (b) 2 KB Z4),
/// Q38_S4D_AS=const -> LUT in constant space (default tg = threadgroup)
pub fn s4d_fmt() -> F3 {
    let full = std::env::var("Q38_S4D_FULL").is_ok_and(|v| v != "0");
    let cst = match std::env::var("Q38_S4D_AS").as_deref() {
        Ok("const") => true,
        Ok("tg") | Err(_) => false,
        Ok(v) => panic!("Q38_S4D_AS={v}: tg | const"),
    };
    F3::S4d { full, cst }
}
/// all four S4D kernel variants ((a) / (b) x tg / const)
pub const S4D_VARIANTS: [F3; 4] = [
    F3::S4d {
        full: true,
        cst: false,
    },
    F3::S4d {
        full: false,
        cst: false,
    },
    F3::S4d {
        full: true,
        cst: true,
    },
    F3::S4d {
        full: false,
        cst: true,
    },
];
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum F3 {
    Frt3,
    E8p,
    Zn(usize),
    S4d { full: bool, cst: bool },
}
impl F3 {
    pub fn np(self) -> usize {
        match self {
            F3::Zn(n) => n,
            F3::S4d { .. } => panic!("S4D has no bit planes (F3::rows)"),
            _ => 3,
        }
    }
    /// u32 rows ([..][N]) per expert of a K = 32 nc projection: np nc planes | S4D 3.5 nc (S nc + IL 2 nc + IH nc / 2)
    pub fn rows(self, nc: usize) -> usize {
        match self {
            F3::S4d { .. } => {
                assert!(nc % 2 == 0);
                nc * 7 / 2
            }
            _ => self.np() * nc,
        }
    }
    /// the per-expert sections (u32 rows, words per output row) of a projection: an output-row concatenation (egu = gate | up)
    /// copies `mult` words per row and section row (S4D IL is uint2 [nc][N])
    pub fn sections(self, nc: usize) -> Vec<(usize, usize)> {
        match self {
            F3::S4d { .. } => vec![(nc, 1), (nc, 2), (nc / 2, 1)],
            _ => vec![(self.np() * nc, 1)],
        }
    }
    pub fn pn(self) -> &'static str {
        match self {
            F3::Zn(4) => "p4",
            F3::Zn(5) => "p5",
            F3::Zn(n) => panic!("Zn({n})"),
            F3::S4d { .. } => "s4p",
            _ => "p3",
        }
    }
    pub fn sx(self) -> &'static str {
        if self == F3::Frt3 {
            "d3"
        } else {
            "sc"
        }
    }
    pub fn tag(self) -> &'static str {
        match self {
            F3::Frt3 => "frt3",
            F3::E8p => "v3",
            F3::Zn(4) => "z4",
            F3::Zn(5) => "z5",
            F3::Zn(n) => panic!("Zn({n})"),
            F3::S4d {
                full: false,
                cst: false,
            } => "s4z",
            F3::S4d {
                full: true,
                cst: false,
            } => "s4f",
            F3::S4d {
                full: false,
                cst: true,
            } => "s4zc",
            F3::S4d {
                full: true,
                cst: true,
            } => "s4fc",
        }
    }
    pub fn is_s4d(self) -> bool {
        matches!(self, F3::S4d { .. })
    }
    /// the S4D LUT: (tensor, half4 entries)
    pub fn lut(self) -> Option<(&'static str, usize)> {
        match self {
            F3::S4d { full: true, .. } => Some(("__lut_s4d14", 1024)),
            F3::S4d { full: false, .. } => Some(("__lut_s4d14z", 256)),
            _ => None,
        }
    }
    /// the mixed-layer format of an export with `np` planes (3 = E8P v3; 14 = S4D_14b, variant per s4d_fmt)
    pub fn of_planes(np: usize) -> F3 {
        match np {
            3 => F3::E8p,
            4 | 5 => F3::Zn(np),
            14 => s4d_fmt(),
            _ => panic!("{np} planes: 3 | 4 | 5 | 14"),
        }
    }
}
/// the process-wide f3 format (one compiled kernel pair) when no Q38_MOE_MIX manifest is set
pub fn f3_fmt() -> F3 {
    let on = [e8p_on(), e8p4_on(), e8p5_on(), s4d_on()];
    assert!(
        on.iter().filter(|&&v| v).count() <= 1,
        "E8P v3 / E8P4 / E8P5 / S4D experts in one process: use Q38_MOE_MIX"
    );
    if s4d_on() {
        s4d_fmt()
    } else if e8p5_on() {
        F3::Zn(5)
    } else if e8p4_on() {
        F3::Zn(4)
    } else if e8p_on() {
        F3::E8p
    } else {
        F3::Frt3
    }
}
/// copy one part's expert e (`src`: its rows of width r0 words) into the concatenated layout (`dst`: rows of width n words) at
/// output-row offset pi * r0 per section (word units; u32 or any 4-byte element)
pub fn f3_cat_expert<T: Copy>(
    f: F3,
    nc: usize,
    src: &[T],
    dst: &mut [T],
    r0: usize,
    n: usize,
    pi: usize,
) {
    let (mut so, mut dof) = (0, 0);
    for (rows, mult) in f.sections(nc) {
        for j in 0..rows {
            let d = dof + j * mult * n + pi * mult * r0;
            dst[d..d + mult * r0].copy_from_slice(&src[so + j * mult * r0..][..mult * r0]);
        }
        so += rows * mult * r0;
        dof += rows * mult * n;
    }
    assert_eq!(so, f.rows(nc) * r0);
}
/// bit planes per routed-expert code: 5 (E8P5) | 4 (E8P4) | 3 (FRT3 / E8P v3)
pub fn f3_np() -> usize {
    f3_fmt().np()
}
/// .p5 / .p4 / .p3 tensor suffix of the routed experts
pub fn f3_pn() -> &'static str {
    f3_fmt().pn()
}

/// R74 Q38_MOE_MIX=<manifest.json> (runs/p2_wave15/fg_routing_manifest.json format: "layers": {"<l>": {"egu": p, "ed": p}},
/// p in {3, 4, 5}) + Q38_MIX_DIRS=3=<q38_e8p dir>,4=<q38_e8p4 dir>,5=<q38_e8p5 dir>: per layer and projection, the routed
/// experts come from the p-plane export (gate / up = egu, down = ed); kernels for all three formats are compiled (F3 tags v3 / z4 / z5)
pub struct MoeMix {
    pub layers: Vec<(usize, usize)>,
    pub dirs: std::collections::BTreeMap<usize, std::path::PathBuf>,
}
pub fn moe_mix() -> Option<&'static MoeMix> {
    static V: std::sync::OnceLock<Option<MoeMix>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let f = std::env::var("Q38_MOE_MIX").ok()?;
        let j: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&f).unwrap_or_else(|e| panic!("Q38_MOE_MIX={f}: {e}")),
        )
        .unwrap();
        let lo = j["layers"]
            .as_object()
            .expect("Q38_MOE_MIX: no \"layers\" object");
        let layers: Vec<(usize, usize)> = (0..lo.len())
            .map(|l| {
                let e = &lo[&l.to_string()];
                (
                    e["egu"].as_u64().unwrap() as usize,
                    e["ed"].as_u64().unwrap() as usize,
                )
            })
            .collect();
        let dirs = std::env::var("Q38_MIX_DIRS")
            .expect("Q38_MOE_MIX needs Q38_MIX_DIRS=3=<dir>,4=<dir>,5=<dir>")
            .split(',')
            .map(|kv| {
                let (k, v) = kv.split_once('=').unwrap();
                (k.parse::<usize>().unwrap(), std::path::PathBuf::from(v))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        for &(g, d) in &layers {
            for p in [g, d] {
                F3::of_planes(p);
                assert!(dirs.contains_key(&p), "Q38_MIX_DIRS: no {p}-plane dir");
            }
        }
        Some(MoeMix { layers, dirs })
    })
    .as_ref()
}
/// the safetensors file of layer l's p-plane export in a Q38_MIX_DIRS dir
pub fn mix_file(d: &std::path::Path, l: usize, p: usize) -> std::path::PathBuf {
    d.join(format!(
        "layer_{l:02}_{}.safetensors",
        match p {
            3 => "e8p",
            4 => "e8p4",
            14 => "s4d14",
            _ => "e8p5",
        }
    ))
}
/// the Q38_MOE_MIX overlay store (layer `only`, or all): per layer the egu export's gate / up tensors and the ed export's down
/// tensors + signs.safetensors; the exports' own BF16 routers are dropped (the checkpoint's router file serves, Loader::rtr16)
pub fn mix_store(m: &MoeMix, only: Option<usize>) -> crate::st::Store {
    let mut files = vec![];
    for (l, &(g, d)) in m.layers.iter().enumerate() {
        if only.is_some_and(|o| o != l) {
            continue;
        }
        for p in [g, d] {
            let f = mix_file(&m.dirs[&p], l, p);
            if !files.contains(&f) {
                files.push(f);
            }
        }
    }
    let d0 = m.dirs.values().next().unwrap().clone();
    let sg = d0.join("signs.safetensors");
    for d in m.dirs.values() {
        assert_eq!(
            std::fs::read(d.join("signs.safetensors")).unwrap(),
            std::fs::read(&sg).unwrap(),
            "Q38_MIX_DIRS: {} signs differ",
            d.display()
        );
    }
    // R76: the S4D LUTs (__lut_s4d14 / __lut_s4d14z, one codebook) from the first S4D layer file only
    let lut0 = files
        .iter()
        .find(|f| f.to_string_lossy().ends_with("_s4d14.safetensors"))
        .cloned();
    files.push(sg);
    let keep = |f: &std::path::Path, k: &str| -> bool {
        let n = f.file_name().unwrap().to_string_lossy();
        if n == "signs.safetensors" {
            return true;
        }
        let p = match n.rsplit('_').next().unwrap() {
            "e8p.safetensors" => 3,
            "e8p4.safetensors" => 4,
            "e8p5.safetensors" => 5,
            "s4d14.safetensors" => 14,
            x => panic!("{n}: {x}"),
        };
        if k.starts_with("__lut_s4d14") {
            return lut0.as_deref() == Some(f);
        }
        let l: usize = n.strip_prefix("layer_").unwrap()[..2].parse().unwrap();
        let (g, d) = m.layers[l];
        if k.contains("switch_mlp.gate_proj.") || k.contains("switch_mlp.up_proj.") {
            p == g
        } else if k.contains("switch_mlp.down_proj.") {
            p == d
        } else {
            false
        }
    };
    crate::st::Store::open_filtered_staged(&d0, files, &keep)
}
/// mixed-mode f3 formats (compiled kernels): E8P v3 / E8P4 / E8P5 + the process S4D variant (s4d_fmt)
pub fn mix_fmts() -> [F3; 4] {
    [F3::E8p, F3::Zn(4), F3::Zn(5), s4d_fmt()]
}
pub fn egu_f3_name_as(c: &EguCfg, f: F3) -> String {
    format!("{}_{}", egu_f3_name(c), f.tag())
}
pub fn edn_f3_name_as(c: &EdnCfg, f: F3) -> String {
    format!("{}_{}", edn_f3_name(c), f.tag())
}
/// the Q38_MOE_MIX kernels (all formats, egu + edn)
pub fn mix_msl() -> String {
    let (gc, dc) = (egu_f3_cfg(), edn_f3_cfg());
    mix_fmts()
        .iter()
        .map(|&f| {
            gen_egu_f3_as(&gc, f, &egu_f3_name_as(&gc, f))
                + &gen_edn_f3_as(&dc, f, &edn_f3_name_as(&dc, f))
        })
        .collect()
}
pub fn mix_names() -> Vec<String> {
    let (gc, dc) = (egu_f3_cfg(), edn_f3_cfg());
    mix_fmts()
        .iter()
        .flat_map(|&f| [egu_f3_name_as(&gc, f), edn_f3_name_as(&dc, f)])
        .collect()
}
