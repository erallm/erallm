use super::*;

/// q38c bmtp Phase 2a (Q38_BMK): k_attn_step_qsa_bm{m} = k_attn_step_qsa (same text, bit for bit) for token j = bt.x of every
/// request in one dispatch, grid (NQ, B): threadgroup (h, rq) on request rq's caches and ctl (gpuAddress table row
/// atab[rq] = {kc, vc, ctl, ring, ik} (64 B), ctl block bt.w), its token rq m + j (proj row, og column nsl(rq m + j, k, bt.y));
/// bt = (j, B m, tt = j, c). Tokens j in order (one dispatch per j: token 1 reads token 0's K / V rows). Dense positions only
pub fn attn_kernel_qsa_bm(m: usize) -> String {
    let k = attn_kernel_qsa();
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "qsa_bm: {a}");
        s.replace(a, b)
    };
    let k = r(k, "kernel void k_attn_step_qsa(", &format!("struct ATB {{ device KVT* k; device KVT* v; device const uint* c; device float* r; device float* ik; ulong p0, p1, p2; }};\nkernel void k_attn_step_qsa_bm{m}("));
    let k = r(
        k,
        "device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]],",
        "device const ATB* atab [[buffer(3)]],",
    );
    let k = r(k, "device const uint* ctl [[buffer(6)]],", "");
    let k = r(
        k,
        "uint h [[threadgroup_position_in_grid]]",
        "uint2 hb [[threadgroup_position_in_grid]]",
    );
    let k = r(k, "  const uint kh = h / (NQ / NKV);", &format!("  const uint h = hb.x, rq = hb.y, tq = rq * {m}u + bt.x;\n  device KVT* kc = atab[rq].k; device KVT* vc = atab[rq].v; device const uint* ctl = atab[rq].c + {}u * bt.w;\n  proj += tq * ASTR;\n  const uint kh = h / (NQ / NKV);", crate::eng::CTLW));
    r(
        k,
        "og[nsl(bt.x, h * HD + i, bt.y)]",
        "og[nsl(tq, h * HD + i, bt.y)]",
    )
}
/// q38c bmtp Phase 2a: k_ix_post_bm{m} = k_ix_post (same text) for token j = bt.x of every request, grid B threadgroups
/// (rq): ixo / iq rows rq m + j, request rq's key ring / pooled keys / ctl (table row atab[rq], ctl block bt.w)
pub fn ix_post_bm(m: usize) -> String {
    let all = qsa_msl(crate::eng::tmax());
    let a = all.find("kernel void k_ix_post(").expect("k_ix_post");
    let b = a + all[a..].find("// S[b] =").expect("k_ix_post end");
    let k = all[a..b].to_string();
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "ix_post_bm: {a}");
        s.replace(a, b)
    };
    let k = r(k, "kernel void k_ix_post(", &format!("struct IXB {{ ulong k, v; device const uint* c; device float* r; device float* ik; ulong p0, p1, p2; }};\nkernel void k_ix_post_bm{m}("));
    let k = r(k, "device float* ring [[buffer(4)]], device float* ik [[buffer(5)]], device const uint* ctl [[buffer(6)]],\n    constant uint& tt [[buffer(7)]],",
        "device const IXB* atab [[buffer(4)]],\n    constant uint4& bt [[buffer(7)]], uint rq [[threadgroup_position_in_grid]],");
    r(k, "  const uint pos = ctl[0] + tt;", &format!("  const uint tt = bt.x, tq = rq * {m}u + bt.x;\n  device float* ring = atab[rq].r; device float* ik = atab[rq].ik; device const uint* ctl = atab[rq].c + {}u * bt.w;\n  ixo += tq * 640u; iq += tq * 512u;\n  const uint pos = ctl[0] + tt;", crate::eng::CTLW))
}
/// R71 Q38_QSA_SPLIT=S (2 ..= 16; unset / 0 / 1: off): split-KV sparse attention for single-stream sparse tokens.
/// k_attn_step_qsa_sk, grid (24, S): TG (h, s) = k_attn_step_qsa's prologue (cache write only at s = 0) and the online
/// softmax over key slots ii = 8 s + sg, + 8 S, ..; it writes its 8-simdgroup merge (m, z, o[HD]) to qsp row h S + s, and
/// k_qsa_comb (grid 24) merges the S rows in order and applies the gate (not bit-identical to k_attn_step_qsa: the key
/// partition differs; plain and MTP both use it at sparse positions, so they stay identical to each other)
pub fn qsa_split() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let s = std::env::var("Q38_QSA_SPLIT")
            .map(|v| v.parse().expect("Q38_QSA_SPLIT"))
            .unwrap_or(0);
        assert!(s <= 16, "Q38_QSA_SPLIT <= 16");
        if s > 1 {
            s
        } else {
            0
        }
    })
}
pub fn attn_kernel_qsa_sk() -> String {
    let s = qsa_split();
    if s == 0 {
        return String::new();
    }
    let k = attn_kernel_qsa();
    let r = |x: String, a: &str, b: &str| {
        assert_eq!(x.matches(a).count(), 1, "qsa_sk: {a}");
        x.replace(a, b)
    };
    let k = r(
        k,
        "kernel void k_attn_step_qsa(",
        "kernel void k_attn_step_qsa_sk(",
    );
    let k = r(
        k,
        "device const uint* sel [[buffer(8)]],",
        "device const uint* sel [[buffer(8)]], device float* qsp [[buffer(9)]],",
    );
    let k = r(
        k,
        "uint h [[threadgroup_position_in_grid]]",
        "uint2 hs [[threadgroup_position_in_grid]]",
    );
    let k = r(
        k,
        "constexpr uint M = 1;",
        &format!("constexpr uint M = 1, QSPLIT = {s}; const uint h = hs.x, sp = hs.y;"),
    );
    let k = r(
        k,
        "const bool kw = h % (NQ / NKV) == 0;",
        "const bool kw = h % (NQ / NKV) == 0 && sp == 0;",
    );
    let k = r(
        k,
        "for (uint ii = sg; ii < nk; ii += 8) {",
        "for (uint ii = 8u * sp + sg; ii < nk; ii += 8u * QSPLIT) {",
    );
    let k = r(
        k,
        "float g = pr[h * 2 * HD + HD + i];",
        "device float* pp = qsp + (h * QSPLIT + sp) * (HD + 2);",
    );
    r(
        k,
        "og[nsl(bt.x, h * HD + i, bt.y)] = (O / Z) * (1.0f / (1.0f + exp(-g)));",
        "pp[2 + i] = O; if (i == 0) { pp[0] = MX; pp[1] = Z; }",
    )
}
pub fn qsa_comb_msl() -> String {
    let s = qsa_split();
    if s == 0 {
        return String::new();
    }
    format!(
        r#"
kernel void k_qsa_comb(device const float* proj [[buffer(0)]], device const float* qsp [[buffer(1)]], device float* og [[buffer(2)]],
    constant uint4& bt [[buffer(3)]], uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {{
  constexpr uint QSPLIT = {s};
  float MX = -INFINITY; for (uint s = 0; s < QSPLIT; s++) MX = max(MX, qsp[(h * QSPLIT + s) * (HD + 2)]);
  float Z = 0.0f, O = 0.0f;
  for (uint s = 0; s < QSPLIT; s++) {{ device const float* pp = qsp + (h * QSPLIT + s) * (HD + 2); float e = (pp[1] > 0.0f) ? exp(pp[0] - MX) : 0.0f; Z += pp[1] * e; O += pp[2 + i] * e; }}
  const float g = proj[h * 2 * HD + HD + i];
  og[nsl(bt.x, h * HD + i, bt.y)] = (O / Z) * (1.0f / (1.0f + exp(-g)));
}}
"#
    )
}
/// sparse k_attn_step for one token (k_attn_step_b + the QSA key list): bt = (token t of the step, M, position offset tt: pos =
/// ctl[0] + tt, 0); sparse positions walk the 2048 keys of the selected blocks (sel) then the tail, dense ones every key <= pos
/// (same arithmetic as k_attn_step otherwise)
pub fn attn_kernel_qsa() -> String {
    let k = crate::attn::step_kernel_b();
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "{a}");
        s.replace(a, b)
    };
    let k = r(
        k,
        "kernel void k_attn_step_b(",
        "kernel void k_attn_step_qsa(",
    );
    let k = r(
        k,
        "constant uint2& bt [[buffer(7)]],",
        "constant uint4& bt [[buffer(7)]], device const uint* sel [[buffer(8)]],",
    );
    let k = r(
        k,
        "const uint pos = ctl[0];",
        "const uint pos = ctl[0] + bt.z;",
    );
    r(k, "for (uint u = sg; u <= last; u += 8) {",
      "const uint qc = (last + 1u) / 4u, tail0 = 4u * qc; const bool qs = qc > IXTOPK; const uint nk = qs ? 4u * IXTOPK + (last + 1u - tail0) : last + 1u;\n    for (uint ii = sg; ii < nk; ii += 8) { const uint u = !qs ? ii : (ii < 4u * IXTOPK ? 4u * sel[ii >> 2] + (ii & 3u) : tail0 + (ii - 4u * IXTOPK));")
}

/// R73-2 Q38_QSA_G=G (1 | 2 | 3 | 4 | 6 | 12; default 2, 0: the per-token k_attn_step_qsa loop): the single-stream fused M-token sparse step in two dispatches
/// instead of M x k_attn_step_qsa: k_qsa_kvput, grid (NKV, M), writes the step's K / V rows (same norm_rope + kv_put),
/// then k_attn_step_qsa_g{G}, grid (NQ / G, M): threadgroup (hg, t) = token t, the G q-heads hg G .. hg G + G - 1 of one
/// kv head; every key row a simdgroup loads (kv_ld8) serves the G heads. Per (t, h) the keys, their simdgroup partition and
/// order, the online-softmax and merge arithmetic are k_attn_step_qsa's; the step's own rows come back from the cache,
/// equal to kv_put's return by construction (kv_defs) -> bit-identical to the per-token path.
/// Masked tokens (R51 S2: t >= bt.w = mask_lo when the step is masked, and t >= the active M of ctl[3]) return at once.
pub fn qsa_g() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let v = QG.load(Relaxed);
    if v != usize::MAX {
        return v;
    }
    let g = std::env::var("Q38_QSA_G")
        .map(|v| v.parse().expect("Q38_QSA_G"))
        .unwrap_or(2);
    assert!(GS.contains(&g), "Q38_QSA_G: 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12");
    QG.store(g, Relaxed);
    g
}
static QG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
pub const GS: [usize; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
/// Current cached `Q38_QSA_G` value (`usize::MAX` if not yet initialized).
pub fn cached_qsa_g() -> usize {
    QG.load(std::sync::atomic::Ordering::Relaxed)
}
/// Fallible, side-effect-free check mirroring [`qsa_g_list_for`]: validates `Q38_KPROF_QSAG` / `Q38_QSA_G`
/// (including GQA divisibility when `qsa_heads = Some((nq, nkv))`, R6-M1) and reports whether `k_qsa_kvput`
/// will be compiled without mutating `QG` or panicking (R5-M1).
pub fn try_qsa_kvput_available(
    get: &impl Fn(&str) -> Result<String, std::env::VarError>,
    cached_qg: usize,
    qsa_heads: Option<(usize, usize)>,
) -> Result<bool, String> {
    let check_g = |var: &str, g: usize| -> Result<(), String> {
        if !GS.contains(&g) {
            return Err(format!("{var}={g} must be in {GS:?}"));
        }
        if let Some((nq, nkv)) = qsa_heads {
            if !qsa_g_valid_for(g, nq, nkv) {
                return Err(format!(
                    "{var}={g} does not divide GQA ratio {nq}/{nkv}={}",
                    nq / nkv.max(1)
                ));
            }
        }
        Ok(())
    };
    let active_qg = if cached_qg != usize::MAX {
        check_g("Q38_QSA_G", cached_qg)?;
        cached_qg
    } else {
        match get("Q38_QSA_G") {
            Err(std::env::VarError::NotPresent) => {
                check_g("Q38_QSA_G", 2)?;
                2
            }
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err("Q38_QSA_G is not valid UTF-8".into());
            }
            Ok(s) => {
                let g: usize = s
                    .parse()
                    .map_err(|e| format!("Q38_QSA_G={s:?} is not a group size: {e}"))?;
                check_g("Q38_QSA_G", g)?;
                g
            }
        }
    };
    match get("Q38_KPROF_QSAG") {
        Ok(l) => {
            let mut any_pos = false;
            for tok in l.split(',') {
                let g: usize = tok
                    .parse()
                    .map_err(|e| format!("Q38_KPROF_QSAG={l:?} invalid entry {tok:?}: {e}"))?;
                check_g("Q38_KPROF_QSAG", g)?;
                if g > 0 {
                    any_pos = true;
                }
            }
            Ok(any_pos)
        }
        Err(std::env::VarError::NotUnicode(_)) => Err("Q38_KPROF_QSAG is not valid UTF-8".into()),
        Err(std::env::VarError::NotPresent) => Ok(active_qg > 0),
    }
}
/// Validate that QSA group tile `g` evenly divides the GQA ratio `nq / nkv` (e.g. `16/2=8` allows `0,1,2,4,8`; `24/2=12` allows `0,1,2,3,4,6,12`).
pub fn qsa_g_valid_for(g: usize, nq: usize, nkv: usize) -> bool {
    if g == 0 {
        return true;
    }
    nkv > 0 && nq % nkv == 0 && GS.contains(&g) && (nq / nkv) % g == 0
}
/// Active QSA group tile validated for `(nq, nkv)`.
pub fn qsa_g_for(nq: usize, nkv: usize) -> usize {
    let g = qsa_g();
    assert!(
        qsa_g_valid_for(g, nq, nkv),
        "Q38_QSA_G={g} does not divide GQA ratio {}/{}={}",
        nq,
        nkv,
        nq / nkv.max(1)
    );
    g
}
/// kprof A/B (Q38_KPROF_QSAG=g0,g1,..): the variant of the next step (must be in qsa_g_list)
pub fn qsa_g_set(g: usize) {
    assert!(
        g == 0 || qsa_g_list().contains(&g),
        "qsa_g_set {g}: not compiled"
    );
    QG.store(g, std::sync::atomic::Ordering::Relaxed)
}
/// the compiled k_attn_step_qsa_g{G} variants: the non-zero entries of Q38_KPROF_QSAG, else Q38_QSA_G when set
pub fn qsa_g_list() -> Vec<usize> {
    let cfg = crate::model_cfg::global_cfg();
    qsa_g_list_for(cfg.qsa_qh, cfg.qsa_kvh)
}
/// Deduplicated positive group tiles from a `Q38_KPROF_QSAG` CSV string validated for `(nq, nkv)` (R7-M1).
pub fn dedup_qsa_g_list_for(l: &str, nq: usize, nkv: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for tok in l.split(',') {
        let g: usize = tok.parse().expect("Q38_KPROF_QSAG");
        assert!(
            qsa_g_valid_for(g, nq, nkv),
            "Q38_KPROF_QSAG {g} invalid for nq={nq} nkv={nkv}"
        );
        if g > 0 && !out.contains(&g) {
            out.push(g);
        }
    }
    out
}
pub fn qsa_g_list_for(nq: usize, nkv: usize) -> Vec<usize> {
    match std::env::var("Q38_KPROF_QSAG") {
        Ok(l) => dedup_qsa_g_list_for(&l, nq, nkv),
        Err(_) => {
            let g = qsa_g_for(nq, nkv);
            if g > 0 {
                vec![g]
            } else {
                vec![]
            }
        }
    }
}
pub fn attn_kernel_qsa_g() -> String {
    let cfg = crate::model_cfg::global_cfg();
    attn_kernel_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh)
}
pub fn attn_kernel_qsa_g_for(nq: usize, nkv: usize) -> String {
    let gl = qsa_g_list_for(nq, nkv);
    attn_kernel_qsa_g_for_list(&gl)
}
pub fn attn_kernel_qsa_g_for_list(gl: &[usize]) -> String {
    if gl.is_empty() {
        return String::new();
    }
    let mm = crate::eng::MMAX;
    let mut s = format!(
        r#"
kernel void k_qsa_kvput(device const float* proj [[buffer(0)]], device const ushort* kn [[buffer(2)]], device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]],
    device const uint* ctl [[buffer(6)]], constant uint4& bt [[buffer(7)]],
    uint2 kt [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint kh = kt.x, t = kt.y;
  if (t >= bt.w && t >= (ctl[3] == 0u ? {mm}u : min(ctl[3], {mm}u))) return;
  threadgroup float buf[HD], red[8], qmm[16];
  const uint pos = ctl[0] + bt.z + t;
  device const float* pr = proj + t * ASTR;
  const float kv = norm_rope(pr[QROWS + kh * HD + i], buf, red, kn, i, lane, sg, float(int(pos) + as_type<int>(ctl[2])));
  const uint kr = kh * TMAX + pos;
  kv_put(kv, kc, kr, true, i, lane, sg, qmm);
  kv_put(pr[QROWS + NKV * HD + kh * HD + i], vc, kr, true, i, lane, sg, qmm);
}}
"#
    );
    for g in gl {
        s += &format!(
            r#"
kernel void k_attn_step_qsa_g{g}(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const KVT* kc [[buffer(3)]], device const KVT* vc [[buffer(4)]],
    device float* og [[buffer(5)]], device const uint* ctl [[buffer(6)]], constant uint4& bt [[buffer(7)]], device const uint* sel0 [[buffer(8)]],
    uint2 ht [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint G = {g};
  const uint h0 = ht.x * G, t = ht.y;
  if (t >= bt.w && t >= (ctl[3] == 0u ? {mm}u : min(ctl[3], {mm}u))) return;
  threadgroup float buf[HD], red[8], qs[HD], fm[8], fz[8], fo[8 * HD];
  const uint kh = h0 / (NQ / NKV);
  const uint pos = ctl[0] + bt.z + t;
  device const uint* sel = sel0 + t * IXTOPK;
  device const float* pr = proj + t * ASTR;
  float4 q0[G], q1[G], o0[G], o1[G]; float m[G], z[G];
  #pragma unroll
  for (uint g = 0; g < G; g++) {{
    qs[i] = norm_rope(pr[(h0 + g) * 2 * HD + i], buf, red, qn, i, lane, sg, float(int(pos) + as_type<int>(ctl[2])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q0[g] = ((threadgroup const float4*)qs)[2 * lane]; q1[g] = ((threadgroup const float4*)qs)[2 * lane + 1];
    m[g] = -INFINITY; z[g] = 0.0f; o0[g] = float4(0.0f); o1[g] = float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  const uint last = pos;
  const uint qc = (last + 1u) / 4u, tail0 = 4u * qc; const bool qsp = qc > IXTOPK; const uint nk = qsp ? 4u * IXTOPK + (last + 1u - tail0) : last + 1u;
  for (uint ii = sg; ii < nk; ii += 8) {{ const uint u = !qsp ? ii : (ii < 4u * IXTOPK ? 4u * sel[ii >> 2] + (ii & 3u) : tail0 + (ii - 4u * IXTOPK));
    float4 k0, k1, v0, v1;
    kv_ld8(kc, kh * TMAX + u, lane, k0, k1); kv_ld8(vc, kh * TMAX + u, lane, v0, v1);
    #pragma unroll
    for (uint g = 0; g < G; g++) {{
      float sc = simd_sum(dot(q0[g], k0) + dot(q1[g], k1)) * SCALE;
      float mn = max(m[g], sc), c = exp(m[g] - mn), p = exp(sc - mn);
      z[g] = z[g] * c + p; o0[g] = o0[g] * c + p * v0; o1[g] = o1[g] * c + p * v1; m[g] = mn;
    }}
  }}
  #pragma unroll
  for (uint g = 0; g < G; g++) {{
    if (lane == 0) {{ fm[sg] = m[g]; fz[sg] = z[g]; }}
    ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane] = o0[g]; ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane + 1] = o1[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float MX = fm[0]; for (uint k = 1; k < 8; k++) MX = max(MX, fm[k]);
    float Z = 0.0f, O = 0.0f;
    for (uint k = 0; k < 8; k++) {{ float e = (fz[k] > 0.0f) ? exp(fm[k] - MX) : 0.0f; Z += fz[k] * e; O += fo[k * HD + i] * e; }}
    float gt = pr[(h0 + g) * 2 * HD + HD + i];
    og[nsl(t, (h0 + g) * HD + i, bt.y)] = (O / Z) * (1.0f / (1.0f + exp(-gt)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#
        );
    }
    s
}
