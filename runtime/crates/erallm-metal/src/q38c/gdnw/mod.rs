//! q38-q37: GDN fp16 + Golden-Ratio Weyl Dither State Update Kernel (-50% State BW = -113.25 MB/tok)
//! Reference: big/q38c/src/gdn.rs & big/research_radar/RADAR_R8.md (arXiv:2609.39185).
//!
//! Includes BOTH:
//!   - RPW=1 (`1536` TGs/layer, exact q38c/src/gdn.rs grid)
//!   - RPW=4 (`384` TGs/layer) & RPW=8 (`192` TGs/layer) tiled-DV kernels that amortize q/k conv4 + L2-norm
//!     + g/beta + threadgroup_barrier across 4-8 DV rows per simdgroup, unlocking true DRAM-BW saturation
//!     (full ~250-320 us/tok savings on 36 layers!).

pub fn gdn_weyl_msl(hk: usize, hv: usize, dk: usize, dv: usize, _eps: f32) -> String {
    assert!(dk == 128 && dv % 32 == 0);
    let key = hk * dk;
    let ch = 2 * key + hv * dv;
    let qs = 1.0f32 / (dk as f32).sqrt();
    let mut s = format!(
        r#"#include <metal_stdlib>
using namespace metal;

constant constexpr uint HK = {hk}, HV = {hv}, DK = {dk}, DV = {dv}, KEY = {key}, CH = {ch}, GY = HV * DV, GPROJ = CH + GY + 2u * HV, GDN_FT = KEY + GY + 2u * HV;
constant constexpr float QSCALE = {qs:e}f;

inline float bf(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float silu(float v) {{ return v / (1.0f + exp(-v)); }}
inline float softplus(float x) {{ return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }}

inline float conv4(device const ushort* cw, device const float* cs, device const float* qkv, uint c) {{
  return silu(bf(cw[4 * c]) * cs[c] + bf(cw[4 * c + 1]) * cs[CH + c] + bf(cw[4 * c + 2]) * cs[2 * CH + c] + bf(cw[4 * c + 3]) * qkv[c]);
}}
inline float conv4b(device const ushort* cw, device const float* cs, device const float* q0, device const float* q1, uint c) {{
  return silu(bf(cw[4 * c]) * cs[CH + c] + bf(cw[4 * c + 1]) * cs[2 * CH + c] + bf(cw[4 * c + 2]) * q0[c] + bf(cw[4 * c + 3]) * q1[c]);
}}
inline void conv_roll(device const float* cs, device const float* q0, device const float* q1, device float* o, uint c, uint n) {{
  if (n == 1) {{ o[c] = cs[CH + c]; o[CH + c] = cs[2 * CH + c]; o[2 * CH + c] = q0[c]; }}
  else {{ o[c] = cs[2 * CH + c]; o[CH + c] = q0[c]; o[2 * CH + c] = q1[c]; }}
}}

// Exact IEEE-754 fp32 -> fp16 directed Golden-Ratio Weyl Dither rounding for 4 adjacent elements.
// Fast path (normal fp16 |x| >= 2^-14): ONLY 4 uint32 ALU ops (zero floor/float-cvt/fmul!).
// Cold fallback (subnormal |x| < 2^-14): exact ULP 2^-24 directed floor.
inline half4 fp16_weyl4(float4 x, uint base_acc) {{
  uint4 acc = base_acc + uint4(0u, 1u, 2u, 3u) * 2447445414u;
  uint4 d = acc >> 19u;
  float4 xc = clamp(x, -65504.0f, 65504.0f);
  uint4 bx = as_type<uint4>(xc);
  uint4 d_adj = select(d, d ^ 0x1FFFu, (bx & 0x80000000u) != 0u);
  float4 rn = as_type<float4>((bx + d_adj) & 0xFFFFE000u);
  bool4 sub = (bx & 0x7FFFFFFFu) < 0x38800000u;
  if (any(sub)) {{
    float4 u = float4(acc >> 8u) * (1.0f / 16777216.0f);
    float4 rs = floor(xc * 16777216.0f + u) * (1.0f / 16777216.0f);
    rn = select(rn, rs, sub);
  }}
  return half4(rn);
}}
"#
    );

    for &rpw in &[1usize, 4, 8] {
        let suf = if rpw == 1 {
            String::new()
        } else {
            format!("_r{rpw}")
        };
        s += &step_variant(
            &format!("k_gdn_step_fp32{suf}"),
            1,
            rpw,
            "float",
            "float4",
            false,
            false,
        );
        s += &step_variant(
            &format!("k_gdn_step_fp16_rtn{suf}"),
            1,
            rpw,
            "half",
            "half4",
            true,
            false,
        );
        s += &step_variant(
            &format!("k_gdn_step_fp16_weyl{suf}"),
            1,
            rpw,
            "half",
            "half4",
            true,
            true,
        );
    }
    for &rpw in &[1usize, 4, 8] {
        let suf = if rpw == 1 {
            String::new()
        } else {
            format!("_r{rpw}")
        };
        s += &step_variant(
            &format!("k_gdn_step_m2_fp32{suf}"),
            2,
            rpw,
            "float",
            "float4",
            false,
            false,
        );
        s += &step_variant(
            &format!("k_gdn_step_m2_fp16_weyl{suf}"),
            2,
            rpw,
            "half",
            "half4",
            true,
            true,
        );
    }
    s
}

fn step_variant(
    name: &str,
    m: usize,
    rpw: usize,
    st_ty: &str,
    st_vec: &str,
    is_fp16: bool,
    use_weyl: bool,
) -> String {
    let read_expr = if is_fp16 {
        format!("float4(*((device const {st_vec}*)(S + (h * DV + dvr) * DK) + lane))")
    } else {
        format!("*((device const {st_vec}*)(S + (h * DV + dvr) * DK) + lane)")
    };
    let store_ck = if !is_fp16 {
        "*((device float4*)(S_ck + (h * DV + dvr) * DK) + lane) = s;".to_string()
    } else if use_weyl {
        "*((device half4*)(S_ck + (h * DV + dvr) * DK) + lane) = fp16_weyl4(s, base_acc + (layer_step.y + t) * 2654435769u);".to_string()
    } else {
        "*((device half4*)(S_ck + (h * DV + dvr) * DK) + lane) = half4(clamp(s, -65504.0f, 65504.0f));".to_string()
    };
    let store_fin = if !is_fp16 {
        "*((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;".to_string()
    } else if use_weyl {
        format!("*((device half4*)(S_fin + (h * DV + dvr) * DK) + lane) = fp16_weyl4(s, base_acc + (layer_step.y + {}u) * 2654435769u);", m - 1)
    } else {
        "*((device half4*)(S_fin + (h * DV + dvr) * DK) + lane) = half4(clamp(s, -65504.0f, 65504.0f));".to_string()
    };
    let weyl_row_init = if use_weyl {
        "    const uint base_acc = base_h_lane + (dvr + 1u) * 3242174889u;\n"
    } else {
        ""
    };
    let weyl_h_init = if use_weyl {
        "  const uint base_h_lane = (h + 1u) * 1779033704u + (4u * lane + 1u) * 2447445414u + layer_step.x * 530242871u;\n"
    } else {
        ""
    };
    let rows_per_tg = 4 * rpw;
    format!(
        r#"
kernel void {name}(device const float* proj [[buffer(0)]], device const ushort* cw [[buffer(1)]], device const ushort* alog [[buffer(2)]], device const ushort* dtb [[buffer(3)]],
    device const float* cs_ck [[buffer(4)]], device const float* cs_fin [[buffer(5)]], device float* cso_ck [[buffer(6)]], device float* cso_fin [[buffer(7)]],
    device {st_ty}* S_ck [[buffer(8)]], device {st_ty}* S_fin [[buffer(9)]], device float* y [[buffer(10)]], device const uint* ctl [[buffer(11)]],
    constant uint2& layer_step [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint M = {m}, RPW = {rpw};
  threadgroup float qs[M][DK], ks[M][DK], g_t[M], beta_t[M], red[8];
  const bool acc = ctl[1] != 0u;
  device const float* cs = acc ? cs_fin : cs_ck;
  device const {st_ty}* S = acc ? S_fin : S_ck;
  const uint h = tg / (DV / {rows_per_tg}u), blk = tg % (DV / {rows_per_tg}u), kh = h / (HV / HK);
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid;
  device const float* q0 = proj; device const float* q1 = proj + GPROJ;
  // Precompute q, k, g, beta ONCE per TG (amortized across 4*RPW DV rows; zero stack alloca)
  const float ea = exp(bf(alog[h])), dtbh = bf(dtb[h]);
  #pragma unroll
  for (uint t = 0; t < M; t++) {{
    device const float* qkv = proj + t * GPROJ;
    float qv = (t == 0) ? conv4(cw, cs, q0, cq) : conv4b(cw, cs, q0, q1, cq);
    float kv = (t == 0) ? conv4(cw, cs, q0, ck) : conv4b(cw, cs, q0, q1, ck);
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (lane == 0) {{ red[sg] = sq; red[4 + sg] = sk; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]); sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[t][tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
    ks[t][tid] = kv * rsqrt(sk + 1e-6f);
    if (tid == 0u) {{
      const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
      g_t[t] = exp(-ea * softplus(a + dtbh));
      beta_t[t] = 1.0f / (1.0f + exp(-b));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
{weyl_h_init}  // Zero barriers inside the RPW row loop -> pure DRAM-bandwidth streaming!
  #pragma unroll
  for (uint rr = 0; rr < RPW; rr++) {{
    const uint dvr = (blk * RPW + rr) * 4u + sg;
    const uint cvv = 2 * KEY + h * DV + dvr;
    float4 s = {read_expr};
{weyl_row_init}    #pragma unroll
    for (uint t = 0; t < M; t++) {{
      const float4 k4 = ((threadgroup const float4*)ks[t])[lane];
      const float4 q4 = ((threadgroup const float4*)qs[t])[lane];
      float v = (t == 0) ? conv4(cw, cs, q0, cvv) : conv4b(cw, cs, q0, q1, cvv);
      s = s * g_t[t];
      float kvm = simd_sum(dot(s, k4));
      float delta = (v - kvm) * beta_t[t];
      s = s + k4 * delta;
      float o = simd_sum(dot(s, q4));
      if (lane == 0) y[t * GY + h * DV + dvr] = o;
      if (M == 2 && t == 0) {{ {store_ck} }}
    }}
    {store_fin}
    if (lane == 0) {{
      conv_roll(cs, q0, q1, cso_fin, cvv, M);
      if (M == 2) conv_roll(cs, q0, q1, cso_ck, cvv, 1);
    }}
  }}
  const bool qk_owner = (h % (HV / HK) == 0 && blk == 0);
  if (qk_owner) {{
    conv_roll(cs, q0, q1, cso_fin, cq, M);
    conv_roll(cs, q0, q1, cso_fin, ck, M);
    if (M == 2) {{
      conv_roll(cs, q0, q1, cso_ck, cq, 1);
      conv_roll(cs, q0, q1, cso_ck, ck, 1);
    }}
  }}
}}
"#
    )
}

/// q38c M = 3 (chained MTP verify: input token + 2 drafts), fp32 state, RPW rows per simdgroup; appended to the
/// gdn_weyl_msl library (uses its constants / conv4 / conv4b / conv_roll). Per token the arithmetic of the M = 1 / 2
/// kernels (conv window [cs0 cs1 cs2 | q0 q1 q2], same recurrence order). Checkpoints: after token 0 -> S_ck / cso_ck,
/// after token 1 -> S_ck2 / cso_ck2, final -> S_fin / cso_fin. The step resumes from ctl[1]: 0 S_ck (1 token of the
/// previous step kept), 1 S_fin (all kept), 2 S_ck2 (2 of 3 kept). Extra buffers: 13 S_ck2, 14 cs_ck2, 15 cso_ck2.
pub fn gdn_m3_msl(rpw: usize) -> String {
    let (m, rows_per_tg) = (3usize, 4 * rpw);
    format!(
        r#"
inline float conv4c(device const ushort* cw, device const float* cs, device const float* q0, device const float* q1, device const float* q2, uint c) {{
  return silu(bf(cw[4 * c]) * cs[2 * CH + c] + bf(cw[4 * c + 1]) * q0[c] + bf(cw[4 * c + 2]) * q1[c] + bf(cw[4 * c + 3]) * q2[c]);
}}
inline void conv_roll3(device const float* q0, device const float* q1, device const float* q2, device float* o, uint c) {{ o[c] = q0[c]; o[CH + c] = q1[c]; o[2 * CH + c] = q2[c]; }}
kernel void k_gdn_step_m3_fp32_r{rpw}(device const float* proj [[buffer(0)]], device const ushort* cw [[buffer(1)]], device const ushort* alog [[buffer(2)]], device const ushort* dtb [[buffer(3)]],
    device const float* cs_ck [[buffer(4)]], device const float* cs_fin [[buffer(5)]], device float* cso_ck [[buffer(6)]], device float* cso_fin [[buffer(7)]],
    device float* S_ck [[buffer(8)]], device float* S_fin [[buffer(9)]], device float* y [[buffer(10)]], device const uint* ctl [[buffer(11)]],
    constant uint2& layer_step [[buffer(12)]], device float* S_ck2 [[buffer(13)]], device const float* cs_ck2 [[buffer(14)]], device float* cso_ck2 [[buffer(15)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint M = {m}, RPW = {rpw};
  threadgroup float qs[M][DK], ks[M][DK], g_t[M], beta_t[M], red[8];
  const uint sel = ctl[1];
  device const float* cs = sel == 1u ? cs_fin : (sel == 2u ? cs_ck2 : cs_ck);
  device const float* S = sel == 1u ? S_fin : (sel == 2u ? S_ck2 : S_ck);
  const uint h = tg / (DV / {rows_per_tg}u), blk = tg % (DV / {rows_per_tg}u), kh = h / (HV / HK);
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid;
  device const float* q0 = proj; device const float* q1 = proj + GPROJ; device const float* q2 = proj + 2 * GPROJ;
  const float ea = exp(bf(alog[h])), dtbh = bf(dtb[h]);
  #pragma unroll
  for (uint t = 0; t < M; t++) {{
    device const float* qkv = proj + t * GPROJ;
    float qv = (t == 0) ? conv4(cw, cs, q0, cq) : (t == 1) ? conv4b(cw, cs, q0, q1, cq) : conv4c(cw, cs, q0, q1, q2, cq);
    float kv = (t == 0) ? conv4(cw, cs, q0, ck) : (t == 1) ? conv4b(cw, cs, q0, q1, ck) : conv4c(cw, cs, q0, q1, q2, ck);
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (lane == 0) {{ red[sg] = sq; red[4 + sg] = sk; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]); sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[t][tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
    ks[t][tid] = kv * rsqrt(sk + 1e-6f);
    if (tid == 0u) {{
      const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
      g_t[t] = exp(-ea * softplus(a + dtbh));
      beta_t[t] = 1.0f / (1.0f + exp(-b));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  #pragma unroll
  for (uint rr = 0; rr < RPW; rr++) {{
    const uint dvr = (blk * RPW + rr) * 4u + sg;
    const uint cvv = 2 * KEY + h * DV + dvr;
    float4 s = *((device const float4*)(S + (h * DV + dvr) * DK) + lane);
    #pragma unroll
    for (uint t = 0; t < M; t++) {{
      const float4 k4 = ((threadgroup const float4*)ks[t])[lane];
      const float4 q4 = ((threadgroup const float4*)qs[t])[lane];
      float v = (t == 0) ? conv4(cw, cs, q0, cvv) : (t == 1) ? conv4b(cw, cs, q0, q1, cvv) : conv4c(cw, cs, q0, q1, q2, cvv);
      s = s * g_t[t];
      float kvm = simd_sum(dot(s, k4));
      float delta = (v - kvm) * beta_t[t];
      s = s + k4 * delta;
      float o = simd_sum(dot(s, q4));
      if (lane == 0) y[t * GY + h * DV + dvr] = o;
      if (t == 0) *((device float4*)(S_ck + (h * DV + dvr) * DK) + lane) = s;
      if (t == 1) *((device float4*)(S_ck2 + (h * DV + dvr) * DK) + lane) = s;
    }}
    *((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;
    if (lane == 0) {{ conv_roll3(q0, q1, q2, cso_fin, cvv); conv_roll(cs, q0, q1, cso_ck, cvv, 1); conv_roll(cs, q0, q1, cso_ck2, cvv, 2); }}
  }}
  if (h % (HV / HK) == 0 && blk == 0) {{
    conv_roll3(q0, q1, q2, cso_fin, cq); conv_roll3(q0, q1, q2, cso_fin, ck);
    conv_roll(cs, q0, q1, cso_ck, cq, 1); conv_roll(cs, q0, q1, cso_ck, ck, 1);
    conv_roll(cs, q0, q1, cso_ck2, cq, 2); conv_roll(cs, q0, q1, cso_ck2, ck, 2);
  }}
}}
"#
    )
}

/// q38c bmtp Phase 2a (Q38_BMK): k_gdn_step_m2bz_fp32_r{rpw}, the B requests' single-stream M = 2 verify steps in one dispatch.
/// Text of k_gdn_step_m2_fp32_r{rpw} (same arithmetic, bit for bit) with grid z = request rq: its proj / y rows rq M .., and its
/// state from the gpuAddress table row gtab[rq] = {S_ck, S_fin, cs[0..4], ctl} (64 B); lsb = (layer, pos, parity c % 2, c):
/// inputs cs[2 (1 - p)], cs[2 (1 - p) + 1], outputs cs[2 p], cs[2 p + 1] (the host binding of the per-request dispatch)
pub fn gdn_m2bz_msl(rpw: usize) -> String {
    let k = step_variant(
        &format!("k_gdn_step_m2_fp32_r{rpw}"),
        2,
        rpw,
        "float",
        "float4",
        false,
        false,
    );
    let r = |s: String, a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "gdn_m2bz: {a}");
        s.replace(a, b)
    };
    let k = r(k, &format!("kernel void k_gdn_step_m2_fp32_r{rpw}("), &format!("struct GBP {{ device float* sc; device float* sf; device float* c0; device float* c1; device float* c2; device float* c3; device const uint* ctl; ulong pad; }};\nkernel void k_gdn_step_m2bz_fp32_r{rpw}("));
    let k = r(k, "    device const float* cs_ck [[buffer(4)]], device const float* cs_fin [[buffer(5)]], device float* cso_ck [[buffer(6)]], device float* cso_fin [[buffer(7)]],\n    device float* S_ck [[buffer(8)]], device float* S_fin [[buffer(9)]], device float* y [[buffer(10)]], device const uint* ctl [[buffer(11)]],\n    constant uint2& layer_step [[buffer(12)]],\n    uint tg [[threadgroup_position_in_grid]],",
        "    device const GBP* gtab [[buffer(4)]], device float* y [[buffer(10)]], constant uint4& lsb [[buffer(12)]],\n    uint3 tgz [[threadgroup_position_in_grid]],");
    r(k, "  const bool acc = ctl[1] != 0u;", &format!("  const uint tg = tgz.x, rq = tgz.z, par = lsb.z;\n  const uint2 layer_step = lsb.xy; (void)layer_step;\n  device const GBP& gp = gtab[rq];\n  device const float* cs_ck = par ? gp.c0 : gp.c2; device const float* cs_fin = par ? gp.c1 : gp.c3;\n  device float* cso_ck = par ? gp.c2 : gp.c0; device float* cso_fin = par ? gp.c3 : gp.c1;\n  device float* S_ck = gp.sc; device float* S_fin = gp.sf; device const uint* ctl = gp.ctl + {}u * lsb.w;\n  proj += rq * M * GPROJ; y += rq * M * GY;\n  const bool acc = ctl[1] != 0u;", crate::eng::CTLW))
}

/// Q38_GDN_DC (M = 3 chained MTP): delayed commit of the GDN state. S_fin is the committed base; a step first replays the
/// previous step's A accepted tokens from that step's factor buffer (k, v, g, beta: same recurrence expressions on the same
/// values -> bit-identical to the old checkpoints), writes the base once, then verifies its 3 tokens in registers and stores
/// their factors (F [3][FT]: k [HK*DK] | v [HV*DV] | g [HV] | beta [HV]). State traffic per layer 3 MB read + 3 MB write
/// instead of 3 + 9. ctl[1]: 4 / 5 / 6 = A of the previous M = 3 step (1, 2, 3), 1 = in place (after M = 1 steps).
pub fn dc_on() -> bool {
    std::env::var("Q38_GDN_DC")
        .map(|v| v != "0")
        .unwrap_or(true)
}
#[allow(dead_code)]
pub const FT: usize = 16 * 128 + 48 * 128 + 2 * 48;
#[allow(dead_code)]
pub fn ft_for(hk: usize, hv: usize, dk: usize, dv: usize) -> usize {
    hk * dk + hv * dv + 2 * hv
}
pub fn gdn_m3dc_msl(rpw: usize) -> String {
    let src = gdn_m3_msl(rpw);
    let k0 = src.find("kernel void").unwrap();
    let mut k = src[k0..].to_string();
    let rep = |k: &mut String, a: &str, b: &str| {
        assert!(k.contains(a), "gdn_m3dc: {a}");
        *k = k.replacen(a, b, 1);
    };
    rep(
        &mut k,
        &format!("k_gdn_step_m3_fp32_r{rpw}("),
        &format!("k_gdn_step_m3dc_fp32_r{rpw}("),
    );
    rep(
        &mut k,
        "device float* S_ck2 [[buffer(13)]]",
        "device const float* Fp [[buffer(13)]]",
    );
    rep(
        &mut k,
        "device float* cso_ck2 [[buffer(15)]],",
        "device float* cso_ck2 [[buffer(15)]], device float* Fc [[buffer(16)]],",
    );
    rep(
        &mut k,
        "constexpr uint M = 3, RPW",
        "constexpr uint FT = GDN_FT, M = 3, RPW",
    );
    rep(&mut k, "const uint sel = ctl[1];", "const uint code = ctl[1]; const uint R = code >= 4u ? code - 3u : 0u; const uint sel = code == 4u ? 0u : (code == 5u ? 2u : (code == 6u ? 1u : code));");
    rep(
        &mut k,
        "device const float* S = sel == 1u ? S_fin : (sel == 2u ? S_ck2 : S_ck);",
        "device const float* S = S_fin;",
    );
    rep(&mut k, "      beta_t[t] = 1.0f / (1.0f + exp(-b));\n    }\n",
        "      beta_t[t] = 1.0f / (1.0f + exp(-b));\n    }\n    if (blk == 0u && tid == 0u) { Fc[t * FT + (KEY + GY) + h] = g_t[t]; Fc[t * FT + (KEY + GY + HV) + h] = beta_t[t]; }\n    if (h % (HV / HK) == 0u && blk == 0u) Fc[t * FT + kh * DK + tid] = ks[t][tid];\n");
    rep(&mut k, "    float4 s = *((device const float4*)(S + (h * DV + dvr) * DK) + lane);\n",
        "    float4 s = *((device const float4*)(S + (h * DV + dvr) * DK) + lane);\n    for (uint t = 0; t < R; t++) {\n      const float4 k4 = ((device const float4*)(Fp + t * FT + kh * DK))[lane]; const float v = Fp[t * FT + KEY + h * DV + dvr];\n      s = s * Fp[t * FT + (KEY + GY) + h];\n      float kvm = simd_sum(dot(s, k4));\n      float delta = (v - kvm) * Fp[t * FT + (KEY + GY + HV) + h];\n      s = s + k4 * delta;\n    }\n    if (R > 0u) *((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;\n");
    rep(
        &mut k,
        "      if (t == 0) *((device float4*)(S_ck + (h * DV + dvr) * DK) + lane) = s;\n",
        "      if (lane == 0) Fc[t * FT + KEY + h * DV + dvr] = v;\n",
    );
    rep(
        &mut k,
        "      if (t == 1) *((device float4*)(S_ck2 + (h * DV + dvr) * DK) + lane) = s;\n",
        "",
    );
    rep(
        &mut k,
        "    *((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;\n",
        "",
    );
    k
}

/// Extend-Only MTP + PLD (RADAR R51, M = 4 .. mc): delayed-commit GDN step of m = ctl[3] tokens (0 -> mc), the expressions
/// of gdn_m3dc_msl (same conv4 tap order, norms, g / beta, replay, verify) with a 9-row conv window per parity: rows 0..2 =
/// the window the step read, 3..8 = its m inputs, held in the 3-row buffers X = cs[2p] (rows 0..2), Y = cs[2p+1] (3..5), Z =
/// cs[4+p] (6..8) (the m3dc bindings 6 / 7 / 15; previous parity 4 / 5 / 14). The window after A kept tokens = rows A..A+2, so
/// the next step reads from row off = A (ctl[1] = 3 + A) or off = 3 after an M = 1 step (code 1: Y = its cso_fin). Fp / Fc
/// [mc][FT]. Not interleavable with M = 2 / 3 steps (their checkpoint windows use the buffers differently).
/// Q38_GDN_MXC (default on): the M = 4 .. 6 step kernel compiled at MC = M (the run's fixed M; PLD_DYN m <= M and replay
/// A <= M) instead of MC = MMAX; =0: always MMAX
pub fn mx_mc(mt: usize) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| {
        std::env::var("Q38_GDN_MXC")
            .map(|v| v != "0")
            .unwrap_or(true)
    }) {
        mt
    } else {
        crate::eng::MMAX
    }
}
/// the MC = 4 ..= mmax step kernels with one copy of the shared inline helpers
pub fn gdn_mxdc_all(rpw: usize, mmax: usize) -> String {
    (4..=mmax)
        .map(|mc| {
            let k = gdn_mxdc_msl(rpw, mc);
            if mc == 4 {
                k
            } else {
                k[k.find("kernel void").unwrap()..].to_string()
            }
        })
        .collect()
}
pub fn gdn_mxdc_msl(rpw: usize, mc: usize) -> String {
    let rows_per_tg = 4 * rpw;
    format!(
        r#"
inline float cwin6(device const float* X, device const float* Y, device const float* Z, device const float* proj, uint off, uint r, uint c) {{
  if (r >= 3u) return proj[(r - 3u) * GPROJ + c];
  const uint w = off + r;
  return w < 3u ? X[w * CH + c] : (w < 6u ? Y[(w - 3u) * CH + c] : Z[(w - 6u) * CH + c]);
}}
inline float conv4x(device const ushort* cw, device const float* X, device const float* Y, device const float* Z, device const float* proj, uint off, uint t, uint c) {{
  return silu(bf(cw[4 * c]) * cwin6(X, Y, Z, proj, off, t, c) + bf(cw[4 * c + 1]) * cwin6(X, Y, Z, proj, off, t + 1u, c)
            + bf(cw[4 * c + 2]) * cwin6(X, Y, Z, proj, off, t + 2u, c) + bf(cw[4 * c + 3]) * proj[t * GPROJ + c]);
}}
inline void roll9(device const float* X, device const float* Y, device const float* Z, device const float* proj, uint off, uint m,
    device float* Xo, device float* Yo, device float* Zo, uint c) {{
  const float w0 = cwin6(X, Y, Z, proj, off, 0u, c), w1 = cwin6(X, Y, Z, proj, off, 1u, c), w2 = cwin6(X, Y, Z, proj, off, 2u, c);
  Xo[c] = w0; Xo[CH + c] = w1; Xo[2 * CH + c] = w2;
  for (uint j = 0; j < m; j++) {{ const float v = proj[j * GPROJ + c]; if (j < 3u) Yo[j * CH + c] = v; else Zo[(j - 3u) * CH + c] = v; }}
}}
kernel void k_gdn_step_mx{mc}dc_fp32_r{rpw}(device const float* proj [[buffer(0)]], device const ushort* cw [[buffer(1)]], device const ushort* alog [[buffer(2)]], device const ushort* dtb [[buffer(3)]],
    device const float* cX [[buffer(4)]], device const float* cY [[buffer(5)]], device float* oX [[buffer(6)]], device float* oY [[buffer(7)]],
    device float* S_ck [[buffer(8)]], device float* S_fin [[buffer(9)]], device float* y [[buffer(10)]], device const uint* ctl [[buffer(11)]],
    constant uint2& layer_step [[buffer(12)]], device const float* Fp [[buffer(13)]], device const float* cZ [[buffer(14)]], device float* oZ [[buffer(15)]], device float* Fc [[buffer(16)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint FT = GDN_FT, MC = {mc}u, RPW = {rpw}u;
  threadgroup float qs[MC][DK], ks[MC][DK], g_t[MC], beta_t[MC], red[8];
  const uint code = ctl[1]; const uint R = code >= 4u ? min(code - 3u, MC) : 0u; const uint off = code >= 4u ? R : 3u;
  const uint m = ctl[3] == 0u ? MC : min(ctl[3], MC);
  const uint h = tg / (DV / {rows_per_tg}u), blk = tg % (DV / {rows_per_tg}u), kh = h / (HV / HK);
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid;
  const float ea = exp(bf(alog[h])), dtbh = bf(dtb[h]);
  #pragma unroll
  for (uint t = 0; t < MC; t++) {{
    if (t >= m) break;
    device const float* qkv = proj + t * GPROJ;
    float qv = conv4x(cw, cX, cY, cZ, proj, off, t, cq);
    float kv = conv4x(cw, cX, cY, cZ, proj, off, t, ck);
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (lane == 0) {{ red[sg] = sq; red[4 + sg] = sk; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]); sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[t][tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
    ks[t][tid] = kv * rsqrt(sk + 1e-6f);
    if (tid == 0u) {{
      const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
      g_t[t] = exp(-ea * softplus(a + dtbh));
      beta_t[t] = 1.0f / (1.0f + exp(-b));
      if (blk == 0u) {{ Fc[t * FT + (KEY + GY) + h] = g_t[t]; Fc[t * FT + (KEY + GY + HV) + h] = beta_t[t]; }}
    }}
    if (h % (HV / HK) == 0u && blk == 0u) Fc[t * FT + kh * DK + tid] = ks[t][tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  #pragma unroll
  for (uint rr = 0; rr < RPW; rr++) {{
    const uint dvr = (blk * RPW + rr) * 4u + sg;
    const uint cvv = 2 * KEY + h * DV + dvr;
    float4 s = *((device const float4*)(S_fin + (h * DV + dvr) * DK) + lane);
    for (uint t = 0; t < R; t++) {{
      const float4 k4 = ((device const float4*)(Fp + t * FT + kh * DK))[lane]; const float v = Fp[t * FT + KEY + h * DV + dvr];
      s = s * Fp[t * FT + (KEY + GY) + h];
      float kvm = simd_sum(dot(s, k4));
      float delta = (v - kvm) * Fp[t * FT + (KEY + GY + HV) + h];
      s = s + k4 * delta;
    }}
    if (R > 0u) *((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;
    #pragma unroll
    for (uint t = 0; t < MC; t++) {{
      if (t >= m) break;
      const float4 k4 = ((threadgroup const float4*)ks[t])[lane], q4 = ((threadgroup const float4*)qs[t])[lane];
      float v = conv4x(cw, cX, cY, cZ, proj, off, t, cvv);
      s = s * g_t[t];
      float kvm = simd_sum(dot(s, k4));
      float delta = (v - kvm) * beta_t[t];
      s = s + k4 * delta;
      float o = simd_sum(dot(s, q4));
      if (lane == 0) {{ y[t * GY + h * DV + dvr] = o; Fc[t * FT + KEY + h * DV + dvr] = v; }}
    }}
    if (lane == 0) roll9(cX, cY, cZ, proj, off, m, oX, oY, oZ, cvv);
  }}
  if (h % (HV / HK) == 0 && blk == 0) {{ roll9(cX, cY, cZ, proj, off, m, oX, oY, oZ, cq); roll9(cX, cY, cZ, proj, off, m, oX, oY, oZ, ck); }}
}}
"#
    )
}

/// Q38_ADAPT (adaptive M in the MTP loop): the M = 1 fp32 step with the delayed-commit resume of gdn_m3dc_msl: ctl[1] = 3 + A
/// after an M = 3 step (replay the A accepted tokens from Fp = that step's factor buffer, conv window from its checkpoints
/// cs_ck / cs_ck2 / cs_fin), 1 = in place (identical to k_gdn_step_fp32_r{rpw}: same expressions, R = 0). Writes S_fin, cso_fin.
/// Extra buffers: 13 Fp, 14 cs_ck2.
pub fn gdn_m1dc_msl(rpw: usize) -> String {
    let mut k = step_variant(
        &format!("k_gdn_step_m1dc_fp32_r{rpw}"),
        1,
        rpw,
        "float",
        "float4",
        false,
        false,
    );
    let rep = |k: &mut String, a: &str, b: &str| {
        assert!(k.contains(a), "gdn_m1dc: {a}");
        *k = k.replacen(a, b, 1);
    };
    rep(&mut k, "constant uint2& layer_step [[buffer(12)]],", "constant uint2& layer_step [[buffer(12)]], device const float* Fp [[buffer(13)]], device const float* cs_ck2 [[buffer(14)]],");
    rep(
        &mut k,
        "constexpr uint M = 1, RPW",
        "constexpr uint FT = GDN_FT, M = 1, RPW",
    );
    rep(&mut k, "  const bool acc = ctl[1] != 0u;\n  device const float* cs = acc ? cs_fin : cs_ck;\n  device const float* S = acc ? S_fin : S_ck;",
        "  const uint code = ctl[1]; const uint R = code >= 4u ? code - 3u : 0u; const uint sel = code == 4u ? 0u : (code == 5u ? 2u : (code == 6u ? 1u : code));\n  device const float* cs = sel == 1u ? cs_fin : (sel == 2u ? cs_ck2 : cs_ck);\n  device const float* S = S_fin;");
    rep(&mut k, "    float4 s = *((device const float4*)(S + (h * DV + dvr) * DK) + lane);\n",
        "    float4 s = *((device const float4*)(S + (h * DV + dvr) * DK) + lane);\n    for (uint t = 0; t < R; t++) {\n      const float4 k4 = ((device const float4*)(Fp + t * FT + kh * DK))[lane]; const float v = Fp[t * FT + KEY + h * DV + dvr];\n      s = s * Fp[t * FT + (KEY + GY) + h];\n      float kvm = simd_sum(dot(s, k4));\n      float delta = (v - kvm) * Fp[t * FT + (KEY + GY + HV) + h];\n      s = s + k4 * delta;\n    }\n");
    k
}
/// Q38_ADAPT=1: adaptive M (M = 1 steps inside the M = 3 MTP loop when the recent acceptance is low)
pub fn adapt_on() -> bool {
    std::env::var("Q38_ADAPT")
        .map(|v| v != "0")
        .unwrap_or(false)
}

mod prefill;
pub use prefill::gdn_prefill_m32_msl;
