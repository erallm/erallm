#![warn(dead_code)]
use super::*;

const KARGS: &str = "uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsgt [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]";
const WARGS: &str = "device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]]";
/// wrapper: plain GEMV over all rows
pub fn w_plain(k: &str, body: &str, rows: usize) -> String {
    format!("kernel void {k}({WARGS}, {KARGS}) {{ {body}(qs, sb, x, y, {rows}u, tg * nsgt + sg, ntg * nsgt, lane); }}\n")
}
/// wrapper: NS K-slices (layout kslices) on disjoint simdgroup sets; M tokens (body with M = m): x K-sliced [s][t][w],
/// partials y[s][t][rows]
pub fn w_kslice(
    k: &str,
    body: &str,
    ns: usize,
    rows: usize,
    w: usize,
    bits: usize,
    gs: usize,
    m: usize,
) -> String {
    format!("kernel void {k}({WARGS}, {KARGS}) {{ const uint g = tg * nsgt + sg, per = (ntg * nsgt) / {ns}u, s = g / per;\n  if (s < {ns}u) {body}(qs + s * {}u, sb + s * {}u, x + s * {}u, y + s * {}u, {rows}u, g - s * per, per, lane); }}\n", rows * w * bits / 8, rows * w / gs, m * w, m * rows)
}

/// gathered expert bodies: gate|up rows per expert block (R=1), down slices (Q38_EDN_R, default 4)
pub fn gather_opts() -> (AOpts, AOpts) {
    let cfg = crate::model_cfg::global_cfg();
    let (d, inter) = (cfg.d, cfg.inter);
    let gu_n = 2 * inter;
    let rd: usize = std::env::var("Q38_EDN_R")
        .map(|v| v.parse().unwrap())
        .unwrap_or(4);
    (
        AOpts {
            rows: 1,
            gs: 64,
            gather: Some((gu_n, gu_n * (d / 2), gu_n * (d / 64))),
        },
        AOpts {
            rows: rd,
            gs: 64,
            gather: Some((d, d * (inter / 2), d * (inter / 64))),
        },
    )
}

/// R77 Q38_BF16_MTOK (default 1; 0 = the R71 per-token path): BF16-router layers run the router and the 8-bit shared gate|up
/// once per step for all M tokens (k_rtr_bf16_m{M} + k_shgu{_mM}). The R71 path loops M times over k_rtr_bf16 and k_rsh, and its
/// k_rsh wrapper computes rsh() = NE + 1280 rows of a 1280-row matrix (512 rows past its end, stored over the next token's slot)
pub fn bf16_mtok() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_BF16_MTOK")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// R77 token chunks (t0, m) of the BF16-layer shared gate|up at M = mt: Q38_BF16_SHCH = the largest chunk (default 2: the
/// metalkern M >= 3 bodies run slower than M = 2 chunks; all chunk sizes are per token bitwise the M = 1 body)
pub fn shgu_chunks(mt: usize) -> Vec<(usize, usize)> {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let c = (*V.get_or_init(|| {
        std::env::var("Q38_BF16_SHCH")
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(2)
    }))
    .clamp(1, MMAX);
    (0..mt).step_by(c).map(|t0| (t0, c.min(mt - t0))).collect()
}
/// the BF16-layer shared gate|up kernel at M tokens
pub fn shgu_name(m: usize) -> String {
    if m == 1 {
        "k_shgu".into()
    } else {
        format!("k_shgu_m{m}")
    }
}
/// R77 kernels: k_shgu{_mM} = the k_rsh{_mM} body (same body and options at every M, so the same per-row arithmetic) on 1280
/// rows with the token stride rsh() (y = s.rs + NE); k_rtr_bf16_m{M} = k_rtr_bf16's fma chain per token on one weight read
fn bf16_mtok_msl(o1: &AOpts, o1m: &AOpts, m2r: usize) -> String {
    let cfg = crate::model_cfg::global_cfg();
    let (d, sh_rows, df4) = (cfg.d, 2 * cfg.sh_inter, cfg.h_f4());
    let ys = rsh();
    let restride = |src: &str, nm: &str, m: usize, r: usize| -> (String, String) {
        let nn = format!("{nm}_ys{ys}");
        let mut s = src.replacen(
            &format!("inline void {nm}("),
            &format!("inline void {nn}("),
            1,
        );
        assert!(
            s.contains(&format!("inline void {nn}(")),
            "R77: body {nm} not found"
        );
        for t in 0..m {
            let a = format!("y[{t} * rows + ");
            assert_eq!(
                s.matches(&a).count(),
                r,
                "R77: {nm} store lines of token {t}"
            );
            s = s.replace(&a, &format!("y[{t} * {ys}u + "));
        }
        (nn, s)
    };
    let mut out = String::new();
    let m2q = std::env::var("Q38_M2_BODY")
        .map(|v| v != "mk")
        .unwrap_or(true);
    assert!(
        std::env::var("Q38_M3_BODY")
            .map(|v| v != "q38")
            .unwrap_or(true),
        "R77: Q38_M3_BODY=q38 not mirrored by k_shgu_m3"
    );
    for m in 1..=MMAX {
        if m == 2 && m2q {
            let xu = Some(
                std::env::var("Q38_M2_XU")
                    .map(|v| v.parse().unwrap())
                    .unwrap_or(0),
            );
            let (bn, bs) = crate::m2body::body(d, 2, m2r, xu);
            let (nn, s) = restride(&bs, &bn, 2, m2r);
            out += &s;
            out += &crate::m2body::wrapper(&shgu_name(2), &nn, d, 2, sh_rows);
        } else {
            let o = if m == 2 { o1m } else { o1 };
            let nm = body_name(Aff::A8, d, m, o);
            let (nn, s) = restride(&bodies_source(&[Aff::A8], &[d], &[m], o), &nm, m, o.rows);
            out += &s;
            out += &w_plain(&shgu_name(m), &nn, sh_rows);
        }
    }
    for m in 2..=MMAX {
        out += &format!("kernel void k_rtr_bf16_m{m}(device const ushort4* W [[buffer(0)]], device const float4* x [[buffer(1)]], device float* y [[buffer(2)]],\n  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{\n  const uint r = tg * 8u + sg; device const ushort4* w = W + r * {df4}u;\n");
        out += &format!(
            "  float {};\n",
            (0..m)
                .map(|t| format!("a{t} = 0.0f"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        out += &format!(
            "  for (uint i = lane; i < {df4}u; i += 32u) {{ const uint4 u = uint4(w[i]) << 16u;\n"
        );
        for t in 0..m {
            out += &format!("    {{ const float4 xv = x[{}u + i]; a{t} = fma(as_type<float>(u.x), xv.x, fma(as_type<float>(u.y), xv.y, fma(as_type<float>(u.z), xv.z, fma(as_type<float>(u.w), xv.w, a{t})))); }}\n", df4 * t);
        }
        out += "  }\n";
        for t in 0..m {
            out += &format!(
                "  {{ const float v = simd_sum(a{t}); if (lane == 0u) y[{}u + r] = v; }}\n",
                ys * t
            );
        }
        out += "}\n";
    }
    out
}

/// rows per simdgroup iteration of every GEMV body (Q38_R, default 1; out_proj always >= 2)
pub fn gemv_r() -> usize {
    std::env::var("Q38_R")
        .map(|v| v.parse().unwrap())
        .unwrap_or(1)
}

static ROPE_CFG: std::sync::RwLock<Option<crate::stq::RopeConfig>> = std::sync::RwLock::new(None);
pub fn set_rope_cfg(cfg: crate::stq::RopeConfig) {
    *ROPE_CFG.write().unwrap() = Some(cfg);
}
pub fn rope_cfg() -> crate::stq::RopeConfig {
    ROPE_CFG
        .read()
        .unwrap()
        .clone()
        .unwrap_or_else(crate::stq::RopeConfig::default_qwen4)
}

static STQ_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_stq_on(v: bool) {
    STQ_ON.store(v, std::sync::atomic::Ordering::Relaxed);
}
pub fn stq_on() -> bool {
    STQ_ON.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn is_stq_store(st: &Store) -> bool {
    st.t.contains_key("language_model.lm_head.trellis")
        || st.t.keys().any(|k| k.ends_with(".trellis"))
}

static PLE_BF16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static Q4PLES1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PLE_WSCALE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(1.0f32.to_bits());
pub fn set_ple_bf16(v: bool) {
    PLE_BF16.store(v, std::sync::atomic::Ordering::Relaxed);
}
pub fn ple_bf16() -> bool {
    PLE_BF16.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn set_q4ples1(v: bool) {
    Q4PLES1.store(v, std::sync::atomic::Ordering::Relaxed);
}
pub fn q4ples1() -> bool {
    Q4PLES1.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn ple_slot_bytes() -> usize {
    let cfg = crate::model_cfg::global_cfg();
    if q4ples1() {
        ple::SLOT_TRELLIS_IDS
    } else if ple_bf16() {
        ple::slot_bf16_for(cfg.ple_head_dim)
    } else {
        ple::slot_4bit_for(cfg.ple_head_dim)
    }
}
pub fn set_ple_weight_scale(s: f32) {
    PLE_WSCALE.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
}
pub fn ple_weight_scale() -> f32 {
    f32::from_bits(PLE_WSCALE.load(std::sync::atomic::Ordering::Relaxed))
}

pub fn library_src() -> String {
    let cfg = crate::model_cfg::global_cfg();
    let (d, h, hc_lr, inter, sh_i, vocab) = (
        cfg.d,
        cfg.h(),
        cfg.hc_lr,
        cfg.inter,
        cfg.sh_inter,
        cfg.vocab,
    );
    let (df4, gdn_proj, gdn_ab, out_nsl) = (
        cfg.h_f4(),
        cfg.gdn_proj(),
        2 * cfg.gdn_vh,
        cfg.gdn_out_nsl(),
    );
    let rope = rope_cfg();
    let r = gemv_r();
    let o1 = AOpts {
        rows: r,
        gs: 64,
        gather: None,
    };
    let o2 = AOpts {
        rows: r.max(2),
        gs: 64,
        gather: None,
    };
    let b = |a: Aff, k: usize, o: &AOpts| body_name(a, k, 1, o);
    let mut src = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
    );
    // K-sliced activation layout for M tokens (inputs of the K-sliced GEMVs): element k of token t
    src += "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n";
    src += &bodies_source(&[Aff::A8], &[d, 1024, hc_lr, sh_i], &[1], &o1);
    if o2.rows != o1.rows {
        src += &bodies_source(&[Aff::A8], &[1024], &[1], &o2);
    }
    let m2_xres = XresPolicy::from_override_str(std::env::var("Q38_M2_XRES").ok().as_deref());
    let m2r: usize = std::env::var("Q38_M2_R")
        .map(|v| v.parse().unwrap())
        .unwrap_or(1);
    let o1m = AOpts { rows: m2r, ..o1 };
    let o2m = AOpts {
        rows: m2r.max(2),
        ..o2
    };
    src += &bodies_source_with(&[Aff::A8], &[d, 1024, hc_lr, sh_i], &[2], &o1m, m2_xres);
    if o2m.rows != o1m.rows {
        src += &bodies_source_with(&[Aff::A8], &[1024], &[2], &o2m, m2_xres);
    }
    let a4x = std::env::var("Q38_A4_XRES").ok();
    if a4x.is_some() {
        src += &bodies_source(&[Aff::A4], &[sh_i], &[1], &o1);
    } else {
        src += &bodies_source(&[Aff::A4], &[d, sh_i], &[1], &o1);
    }
    src += &gdn::gdn_msl(cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, cfg.eps);
    src += &hcmoe::hcmoe_msl(d, cfg.hc, hc_lr, ne(), cfg.topk, inter, cfg.eps);
    src += &attn::attn_msl_rope(
        cfg.qsa_qh,
        cfg.qsa_kvh,
        cfg.qsa_hd,
        cfg.qsa_rot,
        &rope,
        cfg.eps,
        tmax(),
    );
    src += &ple::ple_msl_cfg(d, cfg.hc, cfg.ple_head_dim, vocab, cfg.eps, nslot());
    let a4_xres = XresPolicy::from_override_str(a4x.as_deref());
    src += &bodies_source_with(&[Aff::A4], &[1024, hc_lr], &[1, 2], &o1, a4_xres);
    src += &bodies_source_with(&[Aff::A4], &[d, sh_i], &[2], &o1, a4_xres);
    if o2.rows != o1.rows {
        src += &bodies_source_with(&[Aff::A4], &[1024], &[1, 2], &o2, a4_xres);
    }
    if a4x.is_some() {
        src += &bodies_source_with(&[Aff::A4], &[d], &[1], &o1, a4_xres);
    }
    let m3up: Vec<usize> = (3..=MMAX).collect();
    if MMAX >= 3 {
        src += &bodies_source(&[Aff::A8], &[d, 1024, hc_lr], &m3up, &o1);
        if o2.rows != o1.rows {
            src += &bodies_source(&[Aff::A8], &[1024], &m3up, &o2);
        }
    }
    for m in 1..=MMAX {
        for (da, dbits) in [(Aff::A8, 8usize), (Aff::A4, 4)] {
            if m >= 3 && dbits == 4 {
                continue;
            }
            let n = |k: &str| dname(k, dbits, m);
            let (p1, p2) = if m == 1 || m >= 3 || dbits == 4 {
                (o1, o2)
            } else {
                (o1m, o2m)
            };
            let bm = |a: Aff, k: usize, o: &AOpts| body_name(a, k, m, o);
            src += &w_kslice(
                &n("k_hcdown"),
                &bm(da, 1024, &p1),
                cfg.hc_nsl(),
                hc_lr,
                1024,
                dbits,
                64,
                m,
            );
            src += &w_plain(&n("k_hcup"), &bm(da, hc_lr, &p1), h);
            src += &w_kslice(
                &n("k_out6"),
                &bm(da, 1024, &p2),
                out_nsl,
                d,
                1024,
                dbits,
                64,
                m,
            );
            let kd_rows = [
                ("k_gin", gdn_proj),
                ("k_ain", cfg.qsa_astr()),
                ("k_plekv", (cfg.hc + 1) * d),
                ("k_rsh", rsh()),
            ];
            let rs = |kn: &str, rows: usize| {
                if kn == "k_rsh" && dbits == 4 {
                    2 * sh_i
                } else {
                    rows
                }
            };
            let m3q = m == 3
                && std::env::var("Q38_M3_BODY")
                    .map(|v| v == "q38")
                    .unwrap_or(false);
            if (m == 2 || m3q)
                && dbits == 8
                && std::env::var("Q38_M2_BODY")
                    .map(|v| v != "mk")
                    .unwrap_or(true)
            {
                let xu = Some(
                    std::env::var(if m == 2 { "Q38_M2_XU" } else { "Q38_M3_XU" })
                        .map(|v| v.parse().unwrap())
                        .unwrap_or(0),
                );
                let mr = if m == 2 {
                    m2r
                } else {
                    std::env::var("Q38_M3_R")
                        .map(|v| v.parse().unwrap())
                        .unwrap_or(2)
                };
                let (bn, bsrc) = crate::m2body::body(d, m, mr, xu);
                src += &bsrc;
                for (kn, rows) in kd_rows {
                    src += &crate::m2body::wrapper(&n(kn), &bn, d, m, rows);
                }
            } else {
                for (kn, rows) in kd_rows {
                    src += &w_plain(&n(kn), &bm(da, d, &p1), rs(kn, rows));
                }
            }
        }
    }
    for m in (MMAX + 1..=bmax()).filter(|&m| m <= 8 || m == bmax()) {
        src += &bodies_source(&[Aff::A8], &[1024, hc_lr], &[m], &o1);
        src += &w_kslice(
            &dname("k_hcdown", 8, m),
            &body_name(Aff::A8, 1024, m, &o1),
            cfg.hc_nsl(),
            hc_lr,
            1024,
            8,
            64,
            m,
        );
        src += &w_plain(
            &dname("k_hcup", 8, m),
            &body_name(Aff::A8, hc_lr, m, &o1),
            h,
        );
    }
    src += &attn::step_kernel_b();
    src += &attn::step_kernel_bb();
    src += &crate::qsa::qsa_msl_rope_cfg(
        tmax(),
        &rope,
        d,
        cfg.idx_nh,
        cfg.idx_kvh,
        cfg.idx_hd,
        cfg.idx_cr,
    );
    src += &crate::qsa::topk3_msl();
    src += &crate::qsa::attn_kernel_qsa();
    src += &crate::qsa::attn_kernel_qsa_sk();
    src += &crate::qsa::qsa_comb_msl();
    src += &crate::qsa::attn_kernel_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
    src += &crate::qsa::attn_prefill_msl_for(cfg.qsa_qh, cfg.qsa_kvh);
    src += &crate::qsa::attn_kernel_qsa_bm(2);
    src += &attn::attn_kb_msl();
    src += &crate::qsa::ix_post_bm(2);
    if cfg.is_125b_legacy() {
        src += &crate::moe_frt::gen_egu_frt(&crate::moe_frt::egu_cfg());
        src += &crate::moe_frt::gen_edn_frt(&crate::moe_frt::edn_cfg());
        if moe3_kernels() {
            src += &crate::moe_frt::gen_egu_f3(&crate::moe_frt::egu_f3_cfg());
            src += &crate::moe_frt::gen_edn_f3(&crate::moe_frt::edn_f3_cfg());
            if !crate::moe_frt::f3_fmt().is_s4d() {
                src += &crate::moe_f3d::msl();
            }
        }
        if crate::moe_frt::moe_mix().is_some() {
            src += &crate::moe_frt::mix_msl();
        }
        if crate::moe_pe::pe_man().is_some() {
            src += &crate::moe_pe::msl();
        }
        src += &crate::moe_frt::frsum_act(crate::moe_frt::egu_cfg().ks);
        {
            let m = crate::moe_frt::frsum_act_m(crate::moe_frt::egu_cfg().ks);
            assert!(m.contains("k_frsum_act_m("));
            src += &m;
        }
        if crate::moe_bpu::bpu_on() {
            for mt in 1..=MMAX {
                src += &crate::moe_bpu::egu(&crate::moe_bpu::egu_cfg(mt));
                src += &crate::moe_bpu::edn(&crate::moe_bpu::edn_cfg(mt));
            }
        }
        src += &crate::t10::msl();
        src += &crate::t10::rtr_topk_msl();
        for m in 2..=mscr() {
            src += &crate::t10::rtr_m_msl(m);
        }
    }
    src += &w_plain("k_gab", &b(Aff::A8, d, &o1), gdn_ab);
    for m in 2..=mscr() {
        src += &format!("kernel void k_gab_m{m}({WARGS}, {KARGS}) {{ for (uint t = 0u; t < {m}u; t++) {}(qs, sb, x + t * {d}u, y + t * {gdn_proj}u, {gdn_ab}u, tg * nsgt + sg, ntg * nsgt, lane); }}\n", b(Aff::A8, d, &o1));
    }
    src += &w_plain("k_rtr", &b(Aff::A8, d, &o1), ne());
    src += &format!("kernel void k_rtr_bf16(device const ushort4* W [[buffer(0)]], device const float4* x [[buffer(1)]], device float* y [[buffer(2)]],\n  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{\n  const uint r = tg * 8u + sg; device const ushort4* w = W + r * {df4}u; float a = 0.0f;\n  for (uint i = lane; i < {df4}u; i += 32u) {{ const uint4 u = uint4(w[i]) << 16u; a = fma(as_type<float>(u.x), x[i].x, fma(as_type<float>(u.y), x[i].y, fma(as_type<float>(u.z), x[i].z, fma(as_type<float>(u.w), x[i].w, a)))); }}\n  a = simd_sum(a); if (lane == 0u) y[r] = a;\n}}\n");
    src += &bf16_mtok_msl(&o1, &o1m, m2r);
    src += &w_plain("k_lm", &b(Aff::A8, d, &o1), vocab);
    src += "kernel void k_cp32(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (i < n) b[i] = a[i]; }\n";
    src += &format!("kernel void k_sum6(device const float* part [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {{ if (i < {d}u) {{ float a = 0.0f; for (uint s = 0; s < {out_nsl}u; s++) a += part[s * {d}u + i]; y[i] = a; }} }}\n");
    let (og, od) = gather_opts();
    src += &bodies_source(&[Aff::A4], &[d], &[1], &og);
    src += &bodies_source(&[Aff::A4], &[inter], &[1], &od);
    let egu_rows = cfg.topk * 2 * inter;
    src += &format!("kernel void k_egu({WARGS}, device const uint* eid [[buffer(4)]], {KARGS}) {{ {}(qs, sb, eid, x, y, {egu_rows}u, tg * nsgt + sg, ntg * nsgt, lane); }}\n", body_name(Aff::A4, d, 1, &og));
    src += &format!("kernel void k_edn({WARGS}, device const uint* eid [[buffer(4)]], {KARGS}) {{ const uint g = tg * nsgt + sg, per = (ntg * nsgt) / {}u, s = g / per;\n  if (s < {}u) {}(qs, sb, eid + s, x + s * {inter}u, y + s * {d}u, {d}u, g - s * per, per, lane); }}\n", cfg.topk, cfg.topk, body_name(Aff::A4, inter, 1, &od));
    src += &w_plain("k_sdn", &b(Aff::A8, sh_i, &o1), d);
    src += &w_plain(
        "k_fce",
        &b(
            Aff::A8,
            d,
            &AOpts {
                rows: 1,
                gs: 64,
                gather: None,
            },
        ),
        d,
    );
    if o1m.rows != 1 {
        src += &bodies_source(
            &[Aff::A8],
            &[d],
            &[2],
            &AOpts {
                rows: 1,
                gs: 64,
                gather: None,
            },
        );
    }
    src += &w_plain(
        "k_fce_m2",
        &body_name(
            Aff::A8,
            d,
            2,
            &AOpts {
                rows: 1,
                gs: 64,
                gather: None,
            },
        ),
        d,
    );
    src += &w_plain(
        "k_fch",
        &body_name(
            Aff::A8,
            d,
            2,
            &AOpts {
                rows: 1,
                gs: 64,
                gather: None,
            },
        ),
        d,
    );
    src += &crate::mtp::mtp_msl(cfg.eps);
    src += &fuse::fuse_msl_cfg_probit(
        d,
        cfg.hc,
        cfg.topk,
        inter,
        out_nsl,
        cfg.eps,
        &body_name(Aff::A4, inter, 1, &od),
        &b(Aff::A8, sh_i, &o1),
        cfg.probit.is_some(),
    );
    src += &fuse::edn_sdn(
        "k_edn_sdn_a4",
        &body_name(Aff::A4, inter, 1, &od),
        &b(Aff::A4, sh_i, &o1),
    );
    src
}

#[cfg(test)]
mod tests {
    use super::library_src;
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    use std::process::Command;

    #[test]
    fn msl_has_no_process_env_mutations() {
        let src = include_str!("msl.rs");
        let prod = &src[..src.find("#[cfg(test)]").expect("test module marker")];
        assert!(
            !prod.contains("set_var(") && !prod.contains("remove_var("),
            "msl.rs must not mutate process-wide environment variables"
        );
    }

    #[test]
    #[ignore]
    fn xres_unwind_isolation_child() {
        let mode = std::env::var("ERALLM_TEST_XRES_MODE").expect("ERALLM_TEST_XRES_MODE");
        match mode.as_str() {
            "panic_preserve_val" => {
                let res = std::panic::catch_unwind(library_src);
                assert!(res.is_err(), "Q38_M2_R=notanint must panic");
                assert_eq!(
                    std::env::var_os("PGEMV_XRES"),
                    Some(OsString::from("sentinel"))
                );
            }
            "panic_preserve_unset" => {
                let res = std::panic::catch_unwind(library_src);
                assert!(res.is_err(), "Q38_M2_R=notanint must panic");
                assert_eq!(std::env::var_os("PGEMV_XRES"), None);
            }
            "preserve_non_unicode" => {
                let expected = OsString::from_vec(vec![0xff, b'x']);
                assert_eq!(std::env::var_os("PGEMV_XRES").as_ref(), Some(&expected));
                let src = library_src();
                assert!(!src.is_empty());
                assert_eq!(std::env::var_os("PGEMV_XRES").as_ref(), Some(&expected));
            }
            "override_over_ambient_zero" => {
                let src = library_src();
                assert_eq!(std::env::var_os("PGEMV_XRES"), Some(OsString::from("0")));
                // M1 inherits PGEMV_XRES=0 (no _u0), while M2 overrides with Q38_M2_XRES=1 (has _u0).
                let m1_start = src
                    .find("inline void apgemv_a8_k1024_g64_m1_r1(")
                    .expect("m1 body");
                let m1_end = src[m1_start..].find("\n}\n").expect("m1 end") + m1_start;
                assert!(!src[m1_start..m1_end].contains("_u0"));
                let m2_start = src
                    .find("inline void apgemv_a8_k1024_g64_m2_r1(")
                    .expect("m2 body");
                let m2_end = src[m2_start..].find("\n}\n").expect("m2 end") + m2_start;
                assert!(src[m2_start..m2_end].contains("_u0"));
            }
            other => panic!("unknown child mode: {other}"),
        }
    }

    #[test]
    fn xres_override_unwind_leaves_pgemv_xres_untouched() {
        let exe = std::env::current_exe().expect("current test binary");
        let run_child = |mode: &str, mut cmd: Command| {
            let out = cmd
                .arg("--exact")
                .arg("q38c::eng::msl::tests::xres_unwind_isolation_child")
                .arg("--ignored")
                .arg("--nocapture")
                .env("Q38_R", "1")
                .env("ERALLM_TEST_XRES_MODE", mode)
                .output()
                .expect("spawn child test");
            assert!(
                out.status.success(),
                "child mode {mode} failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        };

        let mut c1 = Command::new(&exe);
        c1.env("PGEMV_XRES", "sentinel")
            .env("Q38_M2_XRES", "0")
            .env("Q38_M2_R", "notanint");
        run_child("panic_preserve_val", c1);

        let mut c2 = Command::new(&exe);
        c2.env_remove("PGEMV_XRES")
            .env("Q38_M2_XRES", "0")
            .env("Q38_M2_R", "notanint");
        run_child("panic_preserve_unset", c2);

        let mut c3 = Command::new(&exe);
        c3.env("PGEMV_XRES", OsString::from_vec(vec![0xff, b'x']))
            .env("Q38_M2_XRES", "0")
            .env("Q38_A4_XRES", "0")
            .env_remove("Q38_M2_R");
        run_child("preserve_non_unicode", c3);

        let mut c4 = Command::new(&exe);
        c4.env("PGEMV_XRES", "0")
            .env("Q38_M2_XRES", "1")
            .env("Q38_A4_XRES", "1")
            .env_remove("Q38_M2_R");
        run_child("override_over_ambient_zero", c4);
    }
}
