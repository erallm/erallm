/// PR-C batched M <= 32 prefill GDN kernel (`rpw=4`, FP32 register-resident state `S`).
/// Reads and writes `S` ONCE per <= 32 tokens, tiling `qs`/`ks` in 8-token sub-blocks (8.1 KiB TG memory,
/// zero `alloca`, zero `i64` shifts, peak live float ~36 << 96). Arithmetic and conv4 rolling match
/// `mc` sequential `k_gdn_step_fp32_r4` (`M = 1`) steps bit-for-bit.
pub fn gdn_prefill_m32_msl() -> String {
    r#"
inline float conv4_tap_pf(device const float* cs_in, device const float* proj, int idx, uint c) {
  return (idx < 0) ? cs_in[uint(idx + 3) * CH + c] : proj[uint(idx) * GPROJ + c];
}
inline float conv4_pf(device const ushort* cw, device const float* cs_in, device const float* proj, uint t, uint c) {
  const int ti = int(t);
  return silu(bf(cw[4u * c]) * conv4_tap_pf(cs_in, proj, ti - 3, c)
            + bf(cw[4u * c + 1u]) * conv4_tap_pf(cs_in, proj, ti - 2, c)
            + bf(cw[4u * c + 2u]) * conv4_tap_pf(cs_in, proj, ti - 1, c)
            + bf(cw[4u * c + 3u]) * proj[t * GPROJ + c]);
}
inline void conv_roll_pf(device const float* cs_in, device const float* proj, device float* cs_out, uint mc, uint c) {
  const int mci = int(mc);
  cs_out[c] = conv4_tap_pf(cs_in, proj, mci - 3, c);
  cs_out[CH + c] = conv4_tap_pf(cs_in, proj, mci - 2, c);
  cs_out[2u * CH + c] = conv4_tap_pf(cs_in, proj, mci - 1, c);
}
kernel void k_gdn_prefill_m32_fp32_r4(
    device const float* proj [[buffer(0)]],
    device const ushort* cw [[buffer(1)]],
    device const ushort* alog [[buffer(2)]],
    device const ushort* dtb [[buffer(3)]],
    device const float* cs_in [[buffer(4)]],
    device float* cs_out [[buffer(5)]],
    device float* S [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& mc_in [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint mc = min(mc_in, 32u);
  if (mc == 0u) return;
  threadgroup float qs[8][DK], ks[8][DK], g_s[8], beta_s[8], red[8];
  const uint h = tg / (DV / 16u), blk = tg % (DV / 16u), kh = h / (HV / HK);
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid;
  const uint dvr0 = (blk * 4u + 0u) * 4u + sg;
  const uint dvr1 = (blk * 4u + 1u) * 4u + sg;
  const uint dvr2 = (blk * 4u + 2u) * 4u + sg;
  const uint dvr3 = (blk * 4u + 3u) * 4u + sg;
  const uint cvv0 = 2u * KEY + h * DV + dvr0;
  const uint cvv1 = 2u * KEY + h * DV + dvr1;
  const uint cvv2 = 2u * KEY + h * DV + dvr2;
  const uint cvv3 = 2u * KEY + h * DV + dvr3;
  float4 s0 = *((device const float4*)(S + (h * DV + dvr0) * DK) + lane);
  float4 s1 = *((device const float4*)(S + (h * DV + dvr1) * DK) + lane);
  float4 s2 = *((device const float4*)(S + (h * DV + dvr2) * DK) + lane);
  float4 s3 = *((device const float4*)(S + (h * DV + dvr3) * DK) + lane);
  const float ea = exp(bf(alog[h])), dtbh = bf(dtb[h]);

  for (uint t0 = 0u; t0 < mc; t0 += 8u) {
    const uint tb = min(8u, mc - t0);
    for (uint dt = 0u; dt < tb; dt++) {
      const uint t = t0 + dt;
      device const float* qkv = proj + t * GPROJ;
      const float qv = conv4_pf(cw, cs_in, proj, t, cq);
      const float kv = conv4_pf(cw, cs_in, proj, t, ck);
      float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
      if (lane == 0u) { red[sg] = sq; red[4u + sg] = sk; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sq = (red[0] + red[1]) + (red[2] + red[3]);
      sk = (red[4] + red[5]) + (red[6] + red[7]);
      qs[dt][tid] = qv * rsqrt(sq + 1e-6f) * QSCALE;
      ks[dt][tid] = kv * rsqrt(sk + 1e-6f);
      if (tid == 0u) {
        const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
        g_s[dt] = exp(-ea * softplus(a + dtbh));
        beta_s[dt] = 1.0f / (1.0f + exp(-b));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint dt = 0u; dt < tb; dt++) {
      const uint t = t0 + dt;
      const float4 k4 = ((threadgroup const float4*)ks[dt])[lane];
      const float4 q4 = ((threadgroup const float4*)qs[dt])[lane];
      const float gt = g_s[dt];
      const float bt = beta_s[dt];
      {
        const float v = conv4_pf(cw, cs_in, proj, t, cvv0);
        s0 = s0 * gt;
        s0 = s0 + k4 * ((v - simd_sum(dot(s0, k4))) * bt);
        const float o = simd_sum(dot(s0, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr0] = o;
      }
      {
        const float v = conv4_pf(cw, cs_in, proj, t, cvv1);
        s1 = s1 * gt;
        s1 = s1 + k4 * ((v - simd_sum(dot(s1, k4))) * bt);
        const float o = simd_sum(dot(s1, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr1] = o;
      }
      {
        const float v = conv4_pf(cw, cs_in, proj, t, cvv2);
        s2 = s2 * gt;
        s2 = s2 + k4 * ((v - simd_sum(dot(s2, k4))) * bt);
        const float o = simd_sum(dot(s2, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr2] = o;
      }
      {
        const float v = conv4_pf(cw, cs_in, proj, t, cvv3);
        s3 = s3 * gt;
        s3 = s3 + k4 * ((v - simd_sum(dot(s3, k4))) * bt);
        const float o = simd_sum(dot(s3, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr3] = o;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  *((device float4*)(S + (h * DV + dvr0) * DK) + lane) = s0;
  *((device float4*)(S + (h * DV + dvr1) * DK) + lane) = s1;
  *((device float4*)(S + (h * DV + dvr2) * DK) + lane) = s2;
  *((device float4*)(S + (h * DV + dvr3) * DK) + lane) = s3;
  if (lane == 0u) {
    conv_roll_pf(cs_in, proj, cs_out, mc, cvv0);
    conv_roll_pf(cs_in, proj, cs_out, mc, cvv1);
    conv_roll_pf(cs_in, proj, cs_out, mc, cvv2);
    conv_roll_pf(cs_in, proj, cs_out, mc, cvv3);
  }
  if (h % (HV / HK) == 0u && blk == 0u) {
    conv_roll_pf(cs_in, proj, cs_out, mc, cq);
    conv_roll_pf(cs_in, proj, cs_out, mc, ck);
  }
}

// M2 batched prefill GDN recurrence (`k_gdn_prefill_pf_fp32_r4`, mc <= 256):
// - Reads/writes FP32 state S once per <= 256 tokens (8x fewer S passes than M=32).
// - 4-SG parallel qs/ks conv4 + L2norm (1 barrier per 8 tokens instead of 16).
// - Register shift window for v0..v3 conv4 held on lanes 0..3 + simd_broadcast (128x fewer proj reads).
kernel void k_gdn_prefill_pf_fp32_r4(
    device const float* proj [[buffer(0)]],
    device const ushort* cw [[buffer(1)]],
    device const ushort* alog [[buffer(2)]],
    device const ushort* dtb [[buffer(3)]],
    device const float* cs_in [[buffer(4)]],
    device float* cs_out [[buffer(5)]],
    device float* S [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& mc_in [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint mc = min(mc_in, 256u);
  if (mc == 0u) return;
  threadgroup float4 qs[8][DK / 4u], ks[8][DK / 4u];
  threadgroup float g_s[8], beta_s[8];
  const uint h = tg / (DV / 16u), blk = tg % (DV / 16u), kh = h / (HV / HK);
  const uint cq0 = kh * DK + 4u * lane;
  const uint ck0 = KEY + kh * DK + 4u * lane;
  const uint dvr0 = (blk * 4u + 0u) * 4u + sg;
  const uint dvr1 = (blk * 4u + 1u) * 4u + sg;
  const uint dvr2 = (blk * 4u + 2u) * 4u + sg;
  const uint dvr3 = (blk * 4u + 3u) * 4u + sg;
  const uint cvv0 = 2u * KEY + h * DV + dvr0;
  const uint cvv1 = 2u * KEY + h * DV + dvr1;
  const uint cvv2 = 2u * KEY + h * DV + dvr2;
  const uint cvv3 = 2u * KEY + h * DV + dvr3;
  float4 s0 = *((device const float4*)(S + (h * DV + dvr0) * DK) + lane);
  float4 s1 = *((device const float4*)(S + (h * DV + dvr1) * DK) + lane);
  float4 s2 = *((device const float4*)(S + (h * DV + dvr2) * DK) + lane);
  float4 s3 = *((device const float4*)(S + (h * DV + dvr3) * DK) + lane);
  const float ea = exp(bf(alog[h])), dtbh = bf(dtb[h]);

  // Lanes 0..3 hold the 3-tap conv4 shift register and weights for cvv0..3 respectively.
  const uint my_cvv = (lane == 0u) ? cvv0 : ((lane == 1u) ? cvv1 : ((lane == 2u) ? cvv2 : cvv3));
  float vm3 = 0.0f, vm2 = 0.0f, vm1 = 0.0f;
  float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
  if (lane < 4u) {
    vm3 = cs_in[my_cvv];
    vm2 = cs_in[CH + my_cvv];
    vm1 = cs_in[2u * CH + my_cvv];
    vw0 = bf(cw[4u * my_cvv + 0u]);
    vw1 = bf(cw[4u * my_cvv + 1u]);
    vw2 = bf(cw[4u * my_cvv + 2u]);
    vw3 = bf(cw[4u * my_cvv + 3u]);
  }

  for (uint t0 = 0u; t0 < mc; t0 += 8u) {
    const uint tb = min(8u, mc - t0);
    // 4 SGs normalize up to 8 tokens in parallel (2 tokens/SG, 4 dims/lane -> 0 intra-loop barriers).
    for (uint dt = sg; dt < tb; dt += 4u) {
      const uint t = t0 + dt;
      const float q0 = conv4_pf(cw, cs_in, proj, t, cq0 + 0u);
      const float q1 = conv4_pf(cw, cs_in, proj, t, cq0 + 1u);
      const float q2 = conv4_pf(cw, cs_in, proj, t, cq0 + 2u);
      const float q3 = conv4_pf(cw, cs_in, proj, t, cq0 + 3u);
      const float k0 = conv4_pf(cw, cs_in, proj, t, ck0 + 0u);
      const float k1 = conv4_pf(cw, cs_in, proj, t, ck0 + 1u);
      const float k2 = conv4_pf(cw, cs_in, proj, t, ck0 + 2u);
      const float k3 = conv4_pf(cw, cs_in, proj, t, ck0 + 3u);
      const float sq = simd_sum((q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3));
      const float sk = simd_sum((k0 * k0 + k1 * k1) + (k2 * k2 + k3 * k3));
      const float rq = rsqrt(sq + 1e-6f) * QSCALE;
      const float rk = rsqrt(sk + 1e-6f);
      qs[dt][lane] = float4(q0, q1, q2, q3) * rq;
      ks[dt][lane] = float4(k0, k1, k2, k3) * rk;
      if (lane == 0u) {
        device const float* qkv = proj + t * GPROJ;
        const float a = qkv[CH + GY + h], b = qkv[CH + GY + HV + h];
        g_s[dt] = exp(-ea * softplus(a + dtbh));
        beta_s[dt] = 1.0f / (1.0f + exp(-b));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dt = 0u; dt < tb; dt++) {
      const uint t = t0 + dt;
      const float4 k4 = ks[dt][lane];
      const float4 q4 = qs[dt][lane];
      const float gt = g_s[dt];
      const float bt = beta_s[dt];
      float my_v = 0.0f;
      if (lane < 4u) {
        const float vcur = proj[t * GPROJ + my_cvv];
        my_v = silu(vw0 * vm3 + vw1 * vm2 + vw2 * vm1 + vw3 * vcur);
        vm3 = vm2;
        vm2 = vm1;
        vm1 = vcur;
      }
      const float v0 = simd_broadcast(my_v, ushort(0));
      const float v1 = simd_broadcast(my_v, ushort(1));
      const float v2 = simd_broadcast(my_v, ushort(2));
      const float v3 = simd_broadcast(my_v, ushort(3));
      {
        s0 = s0 * gt;
        s0 = s0 + k4 * ((v0 - simd_sum(dot(s0, k4))) * bt);
        const float o = simd_sum(dot(s0, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr0] = o;
      }
      {
        s1 = s1 * gt;
        s1 = s1 + k4 * ((v1 - simd_sum(dot(s1, k4))) * bt);
        const float o = simd_sum(dot(s1, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr1] = o;
      }
      {
        s2 = s2 * gt;
        s2 = s2 + k4 * ((v2 - simd_sum(dot(s2, k4))) * bt);
        const float o = simd_sum(dot(s2, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr2] = o;
      }
      {
        s3 = s3 * gt;
        s3 = s3 + k4 * ((v3 - simd_sum(dot(s3, k4))) * bt);
        const float o = simd_sum(dot(s3, q4));
        if (lane == 0u) y[t * GY + h * DV + dvr3] = o;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  *((device float4*)(S + (h * DV + dvr0) * DK) + lane) = s0;
  *((device float4*)(S + (h * DV + dvr1) * DK) + lane) = s1;
  *((device float4*)(S + (h * DV + dvr2) * DK) + lane) = s2;
  *((device float4*)(S + (h * DV + dvr3) * DK) + lane) = s3;
  if (lane < 4u) {
    cs_out[my_cvv] = vm3;
    cs_out[CH + my_cvv] = vm2;
    cs_out[2u * CH + my_cvv] = vm1;
  }
  if (h % (HV / HK) == 0u && blk == 0u) {
    conv_roll_pf(cs_in, proj, cs_out, mc, kh * DK + tid);
    conv_roll_pf(cs_in, proj, cs_out, mc, KEY + kh * DK + tid);
  }
}
"#.to_string()
}
