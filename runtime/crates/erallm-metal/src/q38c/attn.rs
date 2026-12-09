//! Codegen: full-attention decode step (qwen4_exp full_attention layer, plain causal path, <= 2048 keys).
//! Semantics = q4ref.attn_forward: q_proj gives per head [256 q | 256 gate]; q/k RMSNorm(256) with folded scale
//! (= w); partial RoPE on dims 0..63 (half-split pairs i, i+32; inv_freq = theta^(-2j/64); text MRoPE collapses
//! to plain RoPE); GQA 24 q-heads / 2 kv-heads; SDPA scale 1/16; out = attn * sigmoid(gate).
//! RoPE position = ctl.pos + t + ctl[2] (signed decode_rope_delta of a multimodal pfc state; 0 for text, where the KV row
//! index stays ctl.pos + t). Constant folding at compile time: scale, rope inv_freq, head mapping, all strides.

/// KV cache element type (Q38_KV16=1: bf16 rows, round to nearest even; the step's own keys / values, read from
/// threadgroup memory, are rounded the same way so M > 1, bgen and M = 1 see identical key values)
/// kv_put(x, cache, row, wr, ..): the cache value of element i of `row` (every thread of the 256-thread TG calls it, uniform
/// control flow), stored when wr; kv_ld8(cache, row, lane, a, b): elements 8 lane .. 8 lane + 7 of `row`.
/// Q38_KV_Q=int8 | int4 (R69, opt-in): per 64-element group affine codes, row = [codes (256 | 128 B)][4 x half2 (scale, bias)]
/// (272 | 144 B, the 4090 int8_g64 / int4_g64 protocol: scale = (max - min) / (2^b - 1), bias = min, both fp16, code =
/// rint((x - bias) / scale)); the step's own keys / values come back through the same dequant, so M > 1 == M = 1 bit for bit
/// R71 Q38_ATTN_SEP (default on; =0: the shared-pass M > 1 kernels): per-token key passes for single-stream M > 1
/// attention (k_attn_step_m{m} = step_kernel(m), bit-identical to the shared pass; R71 ABBA M = 6: -21..23% per call at
/// context 512 and 2008, the shared kernel's 27.7 KB threadgroup footprint is the cliff)
pub fn attn_sep() -> bool {
    std::env::var("Q38_ATTN_SEP")
        .map(|v| v != "0")
        .unwrap_or(true)
}
pub fn kv_defs() -> String {
    kv_defs_q(crate::eng::kv_q())
}
/// R70 Q38_KV_MTP=bf16: the MTP head layer's single-stream attention kernels (k_attn_step, _m2 .. _mMMAX, _m3o4 .. ,
/// _qsa) again with the bf16 cache helpers, every KV identifier and kernel name suffixed (KVT -> KVB, kv_put -> kv_put_b,
/// k_attn_step_m6 -> k_attn_step_m6_kb); same text otherwise, so the MTP layer computes exactly as under Q38_KV_Q=bf16
pub fn attn_kb_msl() -> String {
    if !crate::eng::kvb_mtp() {
        return String::new();
    }
    let mut k = String::new();
    let sep = attn_sep();
    for m in 1..=crate::eng::MMAX {
        k += &if m == 1 || sep {
            step_kernel(m)
        } else {
            step_kernel_shared(m)
        };
    }
    for mo in 4..=crate::eng::MMAX {
        k += &step_kernel_shared_o(3, mo);
    }
    k += &step_kernel_b();
    k += &crate::qsa::attn_kernel_qsa();
    k += &crate::qsa::attn_kernel_qsa_sk();
    k += &crate::qsa::attn_kernel_qsa_g();
    let cfg = crate::model_cfg::global_cfg();
    k += &crate::qsa::attn_prefill_msl_for(cfg.qsa_qh, cfg.qsa_kvh);
    let mut s = kv_defs_q(0) + &k;
    for (a, b) in [
        ("KVT4", "KVB4"),
        ("KVT", "KVB"),
        ("kvs(", "kvs_b("),
        ("kvr(", "kvr_b("),
        ("kvl(", "kvl_b("),
        ("kv_put(", "kv_put_b("),
        ("kv_ld8(", "kv_ld8_b("),
    ] {
        s = s.replace(a, b);
    }
    let mut o = String::with_capacity(s.len() + 256);
    let mut rest = s.as_str();
    while let Some(i) = rest.find("kernel void ") {
        let j = i + 12 + rest[i + 12..].find('(').expect("kernel name");
        o += &rest[..j];
        o += "_kb";
        rest = &rest[j..];
    }
    o + rest
}
pub fn kv_defs_q(q: u32) -> String {
    let put_bf = "inline float kv_put(float x, device KVT* c, uint row, bool wr, uint i, uint lane, uint sg, threadgroup float* qmm) { if (wr) c[row * HD + i] = kvs(x); return kvr(x); }\n";
    let ld_bf = "inline void kv_ld8(device const KVT* c, uint row, uint lane, thread float4& a, thread float4& b) { device const KVT4* p = (device const KVT4*)(c + row * HD) + 2 * lane; a = kvl(p[0]); b = kvl(p[1]); }\n";
    match q {
        0 if crate::eng::kv16() => format!("typedef ushort KVT; typedef ushort4 KVT4;\ninline ushort kvs(float x) {{ uint u = as_type<uint>(x); u += 0x7fffu + ((u >> 16) & 1u); return ushort(u >> 16); }}\ninline float kvr(float x) {{ return bfa(kvs(x)); }}\ninline float4 kvl(KVT4 v) {{ return as_type<float4>(uint4(v) << 16); }}\n{put_bf}{ld_bf}"),
        0 => format!("typedef float KVT; typedef float4 KVT4;\ninline float kvs(float x) {{ return x; }}\ninline float kvr(float x) {{ return x; }}\ninline float4 kvl(KVT4 v) {{ return v; }}\n{put_bf}{ld_bf}"),
        b => {
            let (rs, cb, qmax) = (if b == 8 { 272 } else { 144 }, if b == 8 { 256 } else { 128 }, (1u32 << b) - 1);
            let mut s = format!("typedef uchar KVT;\nconstant constexpr uint KRS = {rs}u, KCB = {cb}u;\n");
            s += &format!(r#"inline float kv_put(float x, device KVT* c, uint row, bool wr, uint i, uint lane, uint sg, threadgroup float* qmm) {{
  const float smn = simd_min(x), smx = simd_max(x);
  if (lane == 0u) {{ qmm[2u * sg] = smn; qmm[2u * sg + 1u] = smx; }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint s0 = sg & ~1u;
  const float mn = min(qmm[2u * s0], qmm[2u * s0 + 2u]), mx = max(qmm[2u * s0 + 1u], qmm[2u * s0 + 3u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const half hs = half((mx - mn) / {qmax}.0f), hb = half(mn);
  const float sc = float(hs), bi = float(hb);
  const float q = sc > 0.0f ? clamp(rint((x - bi) / sc), 0.0f, {qmax}.0f) : 0.0f;
"#);
            if b == 8 {
                s += "  if (wr) c[row * KRS + i] = uchar(q);\n";
            } else {
                s += "  const float qn = simd_shuffle_down(q, ushort(1));\n  if (wr && (i & 1u) == 0u) c[row * KRS + (i >> 1)] = uchar(uint(q) | (uint(qn) << 4));\n";
            }
            s += "  if (wr && (i & 63u) == 0u) *(device half2*)(c + row * KRS + KCB + 4u * (i >> 6)) = half2(hs, hb);\n  return fma(q, sc, bi);\n}\n";
            s += "inline void kv_ld8(device const KVT* c, uint row, uint lane, thread float4& a, thread float4& b) {\n  device const uchar* r = c + row * KRS;\n  const half2 sb = *(device const half2*)(r + KCB + 4u * (lane >> 3)); const float sc = float(sb.x), bi = float(sb.y);\n";
            if b == 8 {
                s += "  const uchar4 u0 = *(device const uchar4*)(r + 8u * lane), u1 = *(device const uchar4*)(r + 8u * lane + 4u);\n  a = fma(float4(u0), sc, bi); b = fma(float4(u1), sc, bi);\n}\n";
            } else {
                s += "  const uint w = *(device const uint*)(r + 4u * lane);\n  a = fma(float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u)), sc, bi);\n  b = fma(float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float(w >> 28)), sc, bi);\n}\n";
            }
            s
        }
    }
}

pub fn attn_msl(
    nq: usize,
    nkv: usize,
    hd: usize,
    rot: usize,
    theta: f64,
    eps: f32,
    tmax: usize,
) -> String {
    attn_msl_rope(
        nq,
        nkv,
        hd,
        rot,
        &crate::stq::RopeConfig::Default {
            theta,
            rot_dim: rot,
        },
        eps,
        tmax,
    )
}

pub fn attn_msl_rope(
    nq: usize,
    nkv: usize,
    hd: usize,
    rot: usize,
    rope: &crate::stq::RopeConfig,
    eps: f32,
    tmax: usize,
) -> String {
    assert!(hd == 256 && rot == 64 && rope.rot_dim() == rot);
    let qrows = nq * 2 * hd;
    let inv: Vec<String> = rope
        .inv_freq()
        .into_iter()
        .map(|f| format!("{f:e}f"))
        .collect();
    let (mscale_def, rope_cs) = if rope.is_yarn() {
        (
            format!("constant constexpr float ROPE_MSCALE = {:e}f;\n", rope.mscale() as f32),
            "uint j = i % (ROT / 2); float a = pos * INVF[j], c = cos(a) * ROPE_MSCALE, s = sin(a) * ROPE_MSCALE;",
        )
    } else {
        (
            String::new(),
            "uint j = i % (ROT / 2); float a = pos * INVF[j], c = cos(a), s = sin(a);",
        )
    };
    let mut s = format!(
        r#"
constant constexpr uint NQ = {nq}, NKV = {nkv}, HD = {hd}, ROT = {rot}, QROWS = {qrows}, ASTR = QROWS + 2 * NKV * HD, TMAX = {tmax};
constant constexpr float AEPS = {eps:e}f, SCALE = {scale:e}f;
{mscale_def}constant float INVF[{nh}] = {{ {inv} }};
inline float bfa(ushort h) {{ return as_type<float>(uint(h) << 16); }}
{kvdef}// rmsnorm(256, folded w) + partial RoPE of one head vector held one element per thread (256 threads)
inline float norm_rope(float v, threadgroup float* buf, threadgroup float* red, device const ushort* w, uint i, uint lane, uint sg, float pos) {{
  float ss = simd_sum(v * v); if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < 8; k++) t += red[k];
  float n = v * rsqrt(t / float(HD) + AEPS) * bfa(w[i]);
  buf[i] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o = n;
  if (i < ROT) {{
    {rope_cs}
    o = (i < ROT / 2) ? n * c - buf[i + ROT / 2] * s : n * c + buf[i - ROT / 2] * s;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return o;
}}
// 128-thread (4-SG) RMSNorm(256) + partial RoPE(64) helper for k_attn_pf_qsa_g (FP32 reduction reassociation vs 256-thr norm_rope may alter LSBs, which near-cancellation in RoPE can amplify in output ULP distance).
inline void norm_rope_128(device const float* src, threadgroup float* dst, threadgroup float* red, device const ushort* w, uint i, uint lane, uint sg, float pos) {{
  const float v0 = src[i], v1 = src[i + 128u];
  const float ss = simd_sum(v0 * v0 + v1 * v1);
  if (lane == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float t = (red[0] + red[1]) + (red[2] + red[3]);
  const float inv = rsqrt(t / float(HD) + AEPS);
  const float n0 = v0 * inv * bfa(w[i]);
  const float n1 = v1 * inv * bfa(w[i + 128u]);
  dst[i] = n0;
  dst[i + 128u] = n1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o = n0;
  if (i < ROT) {{
    {rope_cs}
    o = (i < ROT / 2u) ? (n0 * c - dst[i + ROT / 2u] * s) : (n0 * c + dst[i - ROT / 2u] * s);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i < ROT) dst[i] = o;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}
"#,
        nh = rot / 2,
        inv = inv.join(", "),
        scale = 1.0 / (hd as f32).sqrt(),
        kvdef = kv_defs()
    );
    // Q38_ATTN_SEP (default on since R71; =0: shared-pass kernels): M > 1 kernels with one key pass per token
    let sep = attn_sep();
    for m in 1..=crate::eng::MMAX {
        s += &if m == 1 || sep {
            step_kernel(m)
        } else {
            step_kernel_shared(m)
        };
    }
    // Q38_DYN_DUAL: k_attn_step_m3o{mo} = the M = 3 kernel writing og in the M = mo K-sliced layout of the M = mo build
    for mo in 4..=crate::eng::MMAX {
        s += &step_kernel_shared_o(3, mo);
    }
    s
}

/// M > 1: one key pass for the M tokens (each key / value row read once, every token keeps its own online-softmax
/// state in registers). Per token the keys arrive in the same order (simdgroup sg: u = sg, sg + 8, .. <= pos + t) with
/// the same update arithmetic as k_attn_step -> bit-identical to M = 1 steps; the cache traffic drops from M passes to 1.
pub(crate) fn step_kernel_shared(m: usize) -> String {
    step_kernel_shared_o(m, m)
}
/// og layout nsl(t, k, mo) (mo = m: the plain kernel)
pub(crate) fn step_kernel_shared_o(m: usize, mo: usize) -> String {
    let name = if mo == m {
        format!("k_attn_step_m{m}")
    } else {
        format!("k_attn_step_m{m}o{mo}")
    };
    format!(
        r#"
kernel void {name}(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const ushort* kn [[buffer(2)]],
    device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]], device float* og [[buffer(5)]], device const uint* ctl [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint M = {m};
  threadgroup float buf[HD], red[8], qmm[16], qs[M * HD], kcur[M * HD], vcur[M * HD], fm[8], fz[8], fo[8 * HD];
  const uint kh = h / (NQ / NKV);
  const uint pos = ctl[0];
  for (uint t = 0; t < M; t++) {{
    device const float* pr = proj + t * ASTR;
    const float kv = norm_rope(pr[QROWS + kh * HD + i], buf, red, kn, i, lane, sg, float(int(pos + t) + as_type<int>(ctl[2])));
    const uint kr = kh * TMAX + pos + t; const bool kw = h % (NQ / NKV) == 0;
    kcur[t * HD + i] = kv_put(kv, kc, kr, kw, i, lane, sg, qmm);
    vcur[t * HD + i] = kv_put(pr[QROWS + NKV * HD + kh * HD + i], vc, kr, kw, i, lane, sg, qmm);
  }}
  for (uint t = 0; t < M; t++) qs[t * HD + i] = norm_rope(proj[t * ASTR + h * 2 * HD + i], buf, red, qn, i, lane, sg, float(int(pos + t) + as_type<int>(ctl[2])));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 q0[M], q1[M], o0[M], o1[M]; float mm[M], z[M];
  #pragma unroll
  for (uint t = 0; t < M; t++) {{
    q0[t] = ((threadgroup const float4*)(qs + t * HD))[2 * lane]; q1[t] = ((threadgroup const float4*)(qs + t * HD))[2 * lane + 1];
    mm[t] = -INFINITY; z[t] = 0.0f; o0[t] = float4(0.0f); o1[t] = float4(0.0f);
  }}
  for (uint u = sg; u <= pos + M - 1; u += 8) {{
    float4 k0, k1, v0, v1;
    if (u >= pos) {{ threadgroup const float4* kp = (threadgroup const float4*)(kcur + (u - pos) * HD) + 2 * lane; k0 = kp[0]; k1 = kp[1];
                    threadgroup const float4* vp = (threadgroup const float4*)(vcur + (u - pos) * HD) + 2 * lane; v0 = vp[0]; v1 = vp[1]; }}
    else {{ kv_ld8(kc, kh * TMAX + u, lane, k0, k1); kv_ld8(vc, kh * TMAX + u, lane, v0, v1); }}
    #pragma unroll
    for (uint t = 0; t < M; t++) {{
      if (u > pos + t) continue;
      float sc = simd_sum(dot(q0[t], k0) + dot(q1[t], k1)) * SCALE;
      float mn = max(mm[t], sc), c = exp(mm[t] - mn), p = exp(sc - mn);
      z[t] = z[t] * c + p; o0[t] = o0[t] * c + p * v0; o1[t] = o1[t] * c + p * v1; mm[t] = mn;
    }}
  }}
  #pragma unroll
  for (uint t = 0; t < M; t++) {{
    if (lane == 0) {{ fm[sg] = mm[t]; fz[sg] = z[t]; }}
    ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane] = o0[t]; ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane + 1] = o1[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float MX = fm[0]; for (uint k = 1; k < 8; k++) MX = max(MX, fm[k]);
    float Z = 0.0f, O = 0.0f;
    for (uint k = 0; k < 8; k++) {{ float e = (fz[k] > 0.0f) ? exp(fm[k] - MX) : 0.0f; Z += fz[k] * e; O += fo[k * HD + i] * e; }}
    float g = proj[t * ASTR + h * 2 * HD + HD + i];
    og[nsl(t, h * HD + i, {mo}u)] = (O / Z) * (1.0f / (1.0f + exp(-g)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#
    )
}

/// k_attn_step (M = 1) / k_attn_step_m2: NQ threadgroups of 256 threads. proj per token = [q|gate per head (QROWS) | k (NKV*HD) | v (NKV*HD)];
/// token t of the step sits at position ctl.pos + t; its k/v go to the caches at that row (a rejected draft's row is
/// simply rewritten by the next step) and are also kept in threadgroup memory, so token t attends to keys
/// 0 .. pos + t with the step's own keys read from there. Same key order and arithmetic as M = 1 steps; og in the
/// K-sliced layout nsl(t, k, M) of the out_proj GEMV.
pub(crate) fn step_kernel(m: usize) -> String {
    let name = if m == 1 {
        "k_attn_step".to_string()
    } else {
        format!("k_attn_step_m{m}")
    };
    format!(
        r#"
kernel void {name}(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const ushort* kn [[buffer(2)]],
    device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]], device float* og [[buffer(5)]], device const uint* ctl [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint M = {m};
  threadgroup float buf[HD], red[8], qmm[16], qs[HD], kcur[M * HD], vcur[M * HD], fm[8], fz[8], fo[8 * HD];
  const uint kh = h / (NQ / NKV);
  const uint pos = ctl[0];
  for (uint t = 0; t < M; t++) {{
    device const float* pr = proj + t * ASTR;
    const float kv = norm_rope(pr[QROWS + kh * HD + i], buf, red, kn, i, lane, sg, float(int(pos + t) + as_type<int>(ctl[2])));
    const uint kr = kh * TMAX + pos + t; const bool kw = h % (NQ / NKV) == 0;
    kcur[t * HD + i] = kv_put(kv, kc, kr, kw, i, lane, sg, qmm);
    vcur[t * HD + i] = kv_put(pr[QROWS + NKV * HD + kh * HD + i], vc, kr, kw, i, lane, sg, qmm);
  }}
  for (uint t = 0; t < M; t++) {{
    device const float* pr = proj + t * ASTR;
    qs[i] = norm_rope(pr[h * 2 * HD + i], buf, red, qn, i, lane, sg, float(int(pos + t) + as_type<int>(ctl[2])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // flash-decoding: simdgroup sg takes keys u = sg, sg + 8, ...; lane owns dims 8*lane .. 8*lane+7
    const float4 q0 = ((threadgroup const float4*)qs)[2 * lane], q1 = ((threadgroup const float4*)qs)[2 * lane + 1];
    float m = -INFINITY, z = 0.0f; float4 o0 = float4(0.0f), o1 = float4(0.0f);
    const uint last = pos + t;
    for (uint u = sg; u <= last; u += 8) {{
      float4 k0, k1, v0, v1;
      if (u >= pos) {{ threadgroup const float4* kp = (threadgroup const float4*)(kcur + (u - pos) * HD) + 2 * lane; k0 = kp[0]; k1 = kp[1];
                      threadgroup const float4* vp = (threadgroup const float4*)(vcur + (u - pos) * HD) + 2 * lane; v0 = vp[0]; v1 = vp[1]; }}
      else {{ kv_ld8(kc, kh * TMAX + u, lane, k0, k1); kv_ld8(vc, kh * TMAX + u, lane, v0, v1); }}
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * SCALE;
      float mn = max(m, sc), c = exp(m - mn), p = exp(sc - mn);
      z = z * c + p; o0 = o0 * c + p * v0; o1 = o1 * c + p * v1; m = mn;
    }}
    if (lane == 0) {{ fm[sg] = m; fz[sg] = z; }}
    ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane] = o0; ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane + 1] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float MX = fm[0]; for (uint k = 1; k < 8; k++) MX = max(MX, fm[k]);
    float Z = 0.0f, O = 0.0f;
    for (uint k = 0; k < 8; k++) {{ float e = (fz[k] > 0.0f) ? exp(fm[k] - MX) : 0.0f; Z += fz[k] * e; O += fo[k * HD + i] * e; }}
    float g = pr[h * 2 * HD + HD + i];
    og[nsl(t, h * HD + i, M)] = (O / Z) * (1.0f / (1.0f + exp(-g)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#
    )
}

/// q38c bgen: k_attn_step (M = 1, same arithmetic) for token bt.x of a batched step of bt.y tokens: each request's own
/// caches (bound per token) and position (ctl), og in the K-sliced layout nsl(bt.x, k, bt.y) of the M = B out_proj
pub(crate) fn step_kernel_b() -> String {
    let k = step_kernel(1);
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "{a}");
        s.replace(a, b)
    };
    let k = r(k, "kernel void k_attn_step(", "kernel void k_attn_step_b(");
    let k = r(
        k,
        "device const uint* ctl [[buffer(6)]],",
        "device const uint* ctl [[buffer(6)]], constant uint2& bt [[buffer(7)]],",
    );
    r(
        k,
        "og[nsl(t, h * HD + i, M)]",
        "og[nsl(bt.x, h * HD + i, bt.y)]",
    )
}

/// q38c bgen Q38_BATTN: all B tokens of a batched step in one dispatch, grid (24, B): threadgroup (h, b) = k_attn_step
/// (M = 1, same arithmetic, bit for bit) of request b on its own caches (gpuAddress table kva[b] = {kc, vc}, made
/// resident with useResources) at its own position (ctl row bq[1 + b]); og in the K-sliced layout nsl(b, k, bq[0] = B)
pub(crate) fn step_kernel_bb() -> String {
    let k = step_kernel(1);
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "{a}");
        s.replace(a, b)
    };
    let k = r(
        k,
        "kernel void k_attn_step(",
        "struct KVP { device KVT* k; device KVT* v; };\nkernel void k_attn_step_bb(",
    );
    let k = r(
        k,
        "device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]],",
        "device const KVP* kva [[buffer(3)]],",
    );
    let k = r(
        k,
        "device const uint* ctl [[buffer(6)]],",
        "device const uint* ctl [[buffer(6)]], constant uint* bq [[buffer(7)]],",
    );
    let k = r(
        k,
        "uint h [[threadgroup_position_in_grid]]",
        "uint2 hb [[threadgroup_position_in_grid]]",
    );
    let k = r(k, "  const uint kh = h / (NQ / NKV);", &format!("  const uint h = hb.x, bb = hb.y;\n  device KVT* kc = kva[bb].k; device KVT* vc = kva[bb].v;\n  proj += bb * ASTR; ctl += {}u * bq[1 + bb];\n  const uint kh = h / (NQ / NKV);", crate::eng::CTLW));
    r(
        k,
        "og[nsl(t, h * HD + i, M)]",
        "og[nsl(bb, h * HD + i, bq[0])]",
    )
}

/// `q38c attnbench [ctx list]`: k_attn_step M = 1 / M-token kernels (per-token key passes vs the shared pass) on random
/// K / V caches at the given positions: time per dispatch (24 threadgroups = one layer) and old == new bit for bit
pub fn bench(ctxs: &[usize]) {
    use metal::*;
    use std::time::Instant;
    let tmax = crate::eng::tmax();
    let cfg = crate::model_cfg::global_cfg();
    let (nq, nkv, hd, rot) = (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot);
    let qout = cfg.qsa_out_dim();
    let astr = cfg.qsa_astr();
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\ninline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n");
    std::env::set_var("Q38_ATTN_SEP", "1");
    src += &attn_msl(nq, nkv, hd, rot, 1e7, cfg.eps, tmax); // k_attn_step, k_attn_step_m{2,3} = per-token passes (old)
    std::env::remove_var("Q38_ATTN_SEP");
    for m in 2..=crate::eng::MMAX {
        src += &step_kernel_shared(m).replace(
            &format!("k_attn_step_m{m}("),
            &format!("k_attn_step_m{m}_sh("),
        );
    }
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        (z % 20001) as f32 / 10000.0 - 1.0
    };
    let mm = crate::eng::MMAX;
    let proj: Vec<f32> = (0..mm * astr).map(|_| rnd()).collect();
    let kv: Vec<f32> = (0..nkv * tmax * hd).map(|_| rnd()).collect();
    let w: Vec<u16> = vec![0x3f80; hd];
    let mk = |v: &[f32]| dev.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, sh);
    let pb = mk(&proj);
    let wb = dev.new_buffer_with_data(w.as_ptr() as *const _, (hd * 2) as u64, sh);
    let (kc, vc, kc2, vc2) = (mk(&kv), mk(&kv), mk(&kv), mk(&kv));
    let (og, og2) = (
        dev.new_buffer((mm * qout * 4) as u64, sh),
        dev.new_buffer((mm * qout * 4) as u64, sh),
    );
    let ctl = dev.new_buffer(64, sh);
    let run = |p: &ComputePipelineState, kc: &Buffer, vc: &Buffer, og: &Buffer, it: usize| -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(p);
        for (i, b) in [&pb, &wb, &wb, kc, vc, og, &ctl].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        for _ in 0..it {
            e.dispatch_thread_groups(MTLSize::new(nq as u64, 1, 1), MTLSize::new(hd as u64, 1, 1));
        }
        e.end_encoding();
        let t = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        t.elapsed().as_secs_f64() / it as f64 * 1e6
    };
    let rd = |b: &Buffer, n: usize| unsafe {
        std::slice::from_raw_parts(b.contents() as *const u32, n).to_vec()
    };
    let p1 = pso("k_attn_step");
    for &ctx in ctxs {
        assert!(ctx + mm <= tmax);
        unsafe {
            *(ctl.contents() as *mut u32) = ctx as u32;
        }
        let t1 = (0..3)
            .map(|_| run(&p1, &kc, &vc, &og, 20))
            .fold(f64::INFINITY, f64::min);
        let mut line = format!("ctx {ctx:5}: M=1 {t1:6.1} us");
        for m in 2..=mm {
            let (po, pn) = (
                pso(&format!("k_attn_step_m{m}")),
                pso(&format!("k_attn_step_m{m}_sh")),
            );
            run(&po, &kc, &vc, &og, 1);
            run(&pn, &kc2, &vc2, &og2, 1);
            let same = rd(&og, m * qout) == rd(&og2, m * qout)
                && rd(&kc, nkv * tmax * hd) == rd(&kc2, nkv * tmax * hd)
                && rd(&vc, nkv * tmax * hd) == rd(&vc2, nkv * tmax * hd);
            let to = (0..3)
                .map(|_| run(&po, &kc, &vc, &og, 20))
                .fold(f64::INFINITY, f64::min);
            let tn = (0..3)
                .map(|_| run(&pn, &kc2, &vc2, &og2, 20))
                .fold(f64::INFINITY, f64::min);
            line += &format!(
                " | M={m} per-token {to:6.1} -> shared {tn:6.1} us ({})",
                if same { "bit-exact" } else { "DIFF" }
            );
        }
        println!("{line}");
    }
}
