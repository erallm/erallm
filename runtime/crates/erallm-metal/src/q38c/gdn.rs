//! Codegen: Gated DeltaNet decode step (qwen4_exp linear_attention), all shapes compile-time constants.
//! Semantics = mlx_vlm qwen3_5 gated_delta kernel + q4ref.gdn_forward (verified prefill reference):
//!   conv: c_t = silu(sum_j w[c][j] * in_j), in = [conv_state(3), qkv_t]   (depthwise, K = 4)
//!   q, k: L2-normalised per head (eps added to the sum), q *= Dk^-1/2;  k-head = v-head / (Hv / Hk)
//!   g = exp(-exp(A_log) * softplus(a + dt_bias)),  beta = sigmoid(b)
//!   S = g*S;  kv = S k;  delta = (v - kv) * beta;  S += delta k^T;  y = S q      (S: [Hv][Dv][Dk] fp32)
//!   out = rmsnorm(y_head, w) * sigmoid(z)
//! Precompute folded at compile time: Dk^-1/2, the head mapping, all strides.
//!
//! M tokens per step (M = 1, or 2 for MTP verify), processed in order inside one kernel. Rollback support:
//!   state in  = acc ? S_fin : S_ck   (acc = ctl[1]: the previous step's draft was accepted / the step had M = 1)
//!   after token 0 (M = 2 only): S_ck, conv window -> cs_out_ck;   after the last token: S_fin, cs_out_fin
//!   conv state in = acc ? cs_prev_fin : cs_prev_ck   (4 buffers: [checkpoint, final] x step parity)
//! Each lane reads its state float4 before writing it, so S_in may alias S_ck / S_fin.

pub fn gdn_msl(hk: usize, hv: usize, dk: usize, dv: usize, eps: f32) -> String {
    assert!(dk == 128 && dv % 4 == 0);
    let key = hk * dk;
    let ch = 2 * key + hv * dv;
    let mut s = format!(
        r#"
constant constexpr uint HK = {hk}, HV = {hv}, DK = {dk}, DV = {dv}, KEY = {key}, CH = {ch}, GY = HV * DV, GPROJ = CH + GY + 2u * HV;
constant constexpr float QSCALE = {qs:e}f, EPS = {eps:e}f;
inline float bf(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float silu(float v) {{ return v / (1.0f + exp(-v)); }}
inline float softplus(float x) {{ return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }}
inline float conv4(device const ushort* cw, device const float* cs, device const float* qkv, uint c) {{
  return silu(bf(cw[4 * c]) * cs[c] + bf(cw[4 * c + 1]) * cs[CH + c] + bf(cw[4 * c + 2]) * cs[2 * CH + c] + bf(cw[4 * c + 3]) * qkv[c]);
}}
// conv of token 1 of a 2-token step: window = [cs[1], cs[2], qkv0, qkv1]
inline float conv4b(device const ushort* cw, device const float* cs, device const float* q0, device const float* q1, uint c) {{
  return silu(bf(cw[4 * c]) * cs[CH + c] + bf(cw[4 * c + 1]) * cs[2 * CH + c] + bf(cw[4 * c + 2]) * q0[c] + bf(cw[4 * c + 3]) * q1[c]);
}}
// conv window after the step for channel c (n = tokens consumed: 1 -> [cs1, cs2, q0], 2 -> [cs2, q0, q1])
inline void conv_roll(device const float* cs, device const float* q0, device const float* q1, device float* o, uint c, uint n) {{
  if (n == 1) {{ o[c] = cs[CH + c]; o[CH + c] = cs[2 * CH + c]; o[2 * CH + c] = q0[c]; }}
  else {{ o[c] = cs[2 * CH + c]; o[CH + c] = q0[c]; o[2 * CH + c] = q1[c]; }}
}}
// grid: HV threadgroups (head) x DV... per token y = rmsnorm(y_head) * w * sigmoid(z); xo in K-sliced layout [6][M][1024]
kernel void k_gdn_norm(device const float* y [[buffer(0)]], device const float* proj [[buffer(1)]], device const ushort* nw [[buffer(2)]], device float* o [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[DV / 32];
  const uint h = tgp.x, t = tgp.y, M = ntg.y;
  float v = y[t * GY + h * DV + i];
  float ss = simd_sum(v * v); if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tt = 0.0f; for (uint k = 0; k < DV / 32; k++) tt += red[k];
  float zz = proj[t * GPROJ + CH + h * DV + i];
  const uint kk = h * DV + i;
  o[(kk / 1024u) * M * 1024u + t * 1024u + (kk % 1024u)] = v * rsqrt(tt / float(DV) + EPS) * bf(nw[i]) * (1.0f / (1.0f + exp(-zz)));
}}
"#,
        qs = 1.0 / (dk as f32).sqrt()
    );
    for m in [1usize, 2] {
        s += &step_kernel(m);
    }
    s
}

/// k_gdn_step (M = 1) / k_gdn_step_m2: grid HV * (DV / 4) threadgroups of 128 threads (32 lanes over Dk x 4 Dv rows)
fn step_kernel(m: usize) -> String {
    let name = if m == 1 {
        "k_gdn_step".to_string()
    } else {
        format!("k_gdn_step_m{m}")
    };
    format!(
        r#"
kernel void {name}(device const float* proj [[buffer(0)]], device const ushort* cw [[buffer(1)]], device const ushort* alog [[buffer(2)]], device const ushort* dtb [[buffer(3)]],
    device const float* cs_ck [[buffer(4)]], device const float* cs_fin [[buffer(5)]], device float* cso_ck [[buffer(6)]], device float* cso_fin [[buffer(7)]],
    device float* S_ck [[buffer(8)]], device float* S_fin [[buffer(9)]], device float* y [[buffer(10)]], device const uint* ctl [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint M = {m};
  threadgroup float qs[DK], ks[DK], red[8];
  const bool acc = ctl[1] != 0u;
  device const float* cs = acc ? cs_fin : cs_ck;
  device float* S = acc ? S_fin : S_ck;
  const uint h = tg / (DV / 4), blk = tg % (DV / 4), kh = h / (HV / HK), dvr = blk * 4 + sg;
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid, cvv = 2 * KEY + h * DV + dvr;
  device const float* q0 = proj; device const float* q1 = proj + GPROJ;
  device float4* sp = (device float4*)(S + (h * DV + dvr) * DK) + lane;
  float4 s = *sp;
  const float a_ = 0.0f; (void)a_;
  for (uint t = 0; t < M; t++) {{
    device const float* qkv = proj + t * GPROJ;
    float qv = (t == 0) ? conv4(cw, cs, q0, cq) : conv4b(cw, cs, q0, q1, cq);
    float kv = (t == 0) ? conv4(cw, cs, q0, ck) : conv4b(cw, cs, q0, q1, ck);
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (lane == 0) {{ red[sg] = sq; red[4 + sg] = sk; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = (red[0] + red[1]) + (red[2] + red[3]); sk = (red[4] + red[5]) + (red[6] + red[7]);
    qs[tid] = qv * rsqrt(sq + 1e-6f) * QSCALE; ks[tid] = kv * rsqrt(sk + 1e-6f);
    float v = (t == 0) ? conv4(cw, cs, q0, cvv) : conv4b(cw, cs, q0, q1, cvv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
    const float g = exp(-exp(bf(alog[h])) * softplus(a + bf(dtb[h]))), beta = 1.0f / (1.0f + exp(-b));
    s = s * g;
    const float4 k4 = ((threadgroup const float4*)ks)[lane], q4 = ((threadgroup const float4*)qs)[lane];
    float kvm = simd_sum(dot(s, k4));
    float delta = (v - kvm) * beta;
    s = s + k4 * delta;
    float o = simd_sum(dot(s, q4));
    if (lane == 0) y[t * GY + h * DV + dvr] = o;
    if (M == 2 && t == 0) *((device float4*)(S_ck + (h * DV + dvr) * DK) + lane) = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  *((device float4*)(S_fin + (h * DV + dvr) * DK) + lane) = s;
  // conv windows: q/k channels by one threadgroup per k-head, v channels by their owner lane
  const bool qk_owner = (h % (HV / HK) == 0 && blk == 0);
  if (qk_owner) {{ conv_roll(cs, q0, q1, cso_fin, cq, M); conv_roll(cs, q0, q1, cso_fin, ck, M); }}
  if (lane == 0) conv_roll(cs, q0, q1, cso_fin, cvv, M);
  if (M == 2) {{
    if (qk_owner) {{ conv_roll(cs, q0, q1, cso_ck, cq, 1); conv_roll(cs, q0, q1, cso_ck, ck, 1); }}
    if (lane == 0) conv_roll(cs, q0, q1, cso_ck, cvv, 1);
  }}
}}
"#
    )
}
