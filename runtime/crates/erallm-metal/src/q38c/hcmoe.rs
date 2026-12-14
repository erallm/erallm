//! Codegen: Hyper-Connections (hc_count = 4 streams of 2560) and the MoE block (288 experts, top-10 + shared expert),
//! semantics = q4ref.hc_forward / hc_write / moe_forward. Small elementwise / reduction kernels; the GEMVs are
//! metalkern::affine bodies behind wrappers generated in main.rs.
//!   HC:  n = grouped RMSNorm(h, w) (folded scale, fp32);  mix = sigmoid(W_up silu(W_down n / 4));
//!        mixed = mean_s(mix_s * n_s);  inj = 2 sigmoid(W_inject n / 4);  write: h_s += branch * inj_s
//!   MoE: p = softmax(W_router x) (fp32);  top-10;  w = p_top / sum p_top;
//!        y = sum_e w_e W_down[e] (silu(W_gate[e] x) * W_up[e] x) + sigmoid(w_sg . x) * W_sd (silu(W_sg x) * W_su x)

pub fn hcmoe_msl(
    d: usize,
    nst: usize,
    low: usize,
    ne: usize,
    topk: usize,
    inter: usize,
    eps: f32,
) -> String {
    crate::model_cfg::norm_msl(hcmoe_msl_tpl(d, nst, low, ne, topk, inter, eps))
}

/// [`hcmoe_msl`] before the RMSNorm convention is applied (gamma reads written `(<gamma> + NORM_OFF)`).
pub(crate) fn hcmoe_msl_tpl(
    d: usize,
    nst: usize,
    low: usize,
    ne: usize,
    topk: usize,
    inter: usize,
    eps: f32,
) -> String {
    format!(
        r#"
constant constexpr uint HD_ = {d}, NST = {nst}, LOW = {low}, NE = {ne}, TOPK = {topk}, INTER = {inter}, RSH = NE + 2 * INTER;
constant constexpr float HEPS = {eps:e}f;
inline float bfh(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float sigm(float v) {{ return 1.0f / (1.0f + exp(-v)); }}
// grouped RMSNorm: NST threadgroups x 256 threads
// M tokens: grid (NST, M); h token-major [M][NST*HD_], n in the K-sliced layout nsl(t, k, M)
kernel void k_hc_norm(device const float* h [[buffer(0)]], device const ushort* w [[buffer(1)]], device float* n [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[8];
  const uint s = tgp.x, tk = tgp.y, M = ntg.y; h += tk * NST * HD_;
  float ss = 0.0f; for (uint i = tid; i < HD_; i += 256) {{ float v = h[s * HD_ + i]; ss += v * v; }}
  ss = simd_sum(ss); if (lane == 0) red[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < 8; k++) t += red[k];
  float r = rsqrt(t / float(HD_) + HEPS);
  for (uint i = tid; i < HD_; i += 256) n[nsl(tk, s * HD_ + i, M)] = h[s * HD_ + i] * r * (bfh(w[s * HD_ + i]) + NORM_OFF);
}}
// rows of a bf16 matrix [nrows][len] dotted with x: one threadgroup (256 threads) per row
kernel void k_bfdot(device const ushort* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]], constant uint& len [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[8];
  float a = 0.0f; for (uint i = tid; i < len; i += 256) a += bfh(w[r * len + i]) * x[i];
  a = simd_sum(a); if (lane == 0) red[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {{ float t = 0.0f; for (uint k = 0; k < 8; k++) t += red[k]; y[r] = t; }}
}}
// mix = silu(sum of K-slice partials / NST). The slice count is a compile-time constant (NST*HD_/1024 K-slices of the
// down GEMV): it used to be a `constant uint&` that the engine never bound, so it read a stale float as the loop bound
// (~1e9 iterations + out-of-bounds reads) and hung the GPU (2026-11-23 WindowServer watchdog panic).
constant constexpr uint HC_NSL = NST * HD_ / 1024;
// M tokens: grid.y = token; part = K-sliced partials [HC_NSL][M][LOW], m [M][LOW]
kernel void k_hc_mid(device const float* part [[buffer(0)]], device float* m [[buffer(1)]], uint2 gid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]]) {{
  const uint i = gid.x, t = gid.y, M = gsz.y;
  if (i < LOW) {{ float a = 0.0f; for (uint s = 0; s < HC_NSL; s++) a += part[(s * M + t) * LOW + i]; a /= float(NST); m[t * LOW + i] = a / (1.0f + exp(-a)); }}
}}
// mixed = mean_s(sigmoid(up_s) * n_s); inj_s = 2 sigmoid(blk_s / NST)
kernel void k_hc_out(device const float* up [[buffer(0)]], device const float* n [[buffer(1)]], device const float* blk [[buffer(2)]],
    device float* mixed [[buffer(3)]], device float* inj [[buffer(4)]], uint2 gid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]]) {{
  const uint j = gid.x, t = gid.y, M = gsz.y; up += t * NST * HD_; blk += t * (NST * (HD_ / 256u) * NST); mixed += t * HD_; inj += t * NST;
  if (j < HD_) {{ float a = 0.0f; for (uint s = 0; s < NST; s++) a += sigm(up[s * HD_ + j]) * n[nsl(t, s * HD_ + j, M)]; mixed[j] = a / float(NST); }}
  if (j < NST) inj[j] = 2.0f * sigm(blk[j] / float(NST));
}}
kernel void k_hc_write(device float* h [[buffer(0)]], device const float* br [[buffer(1)]], device const float* inj [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
  if (i < NST * HD_) h[i] += br[i % HD_] * inj[i / HD_];
}}
// top-K of p[0..NE) by (value desc, index asc), NSGT simdgroups x VPL entries per lane (entry i = tid + u * 32 * NSGT):
// each simdgroup extracts its own top-K by repeated simd argmax (shuffles only, no threadgroup barriers), then
// simdgroup 0 extracts the global top-K from the NSGT*K candidates. Same selection and order as K global rounds.
inline void simd_best(thread float& bv, thread uint& bi) {{
  for (ushort o = 16; o > 0; o >>= 1) {{ float ov = simd_shuffle_xor(bv, o); uint oi = simd_shuffle_xor(bi, o); if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }} }}
}}
template <uint NSGT, uint VPL>
inline void topk_sel(threadgroup const float* p, threadgroup float* cv, threadgroup uint* ci, threadgroup uint* sel, uint tid, uint lane, uint sg) {{
  float v[VPL]; uint ix[VPL];
  for (uint u = 0; u < VPL; u++) {{ uint i = tid + u * 32 * NSGT; ix[u] = i; v[u] = (i < NE) ? p[i] : -1.0f; }}
  for (uint k = 0; k < TOPK; k++) {{
    float bv = v[0]; uint bi = ix[0];
    for (uint u = 1; u < VPL; u++) if (v[u] > bv || (v[u] == bv && ix[u] < bi)) {{ bv = v[u]; bi = ix[u]; }}
    simd_best(bv, bi);
    for (uint u = 0; u < VPL; u++) if (ix[u] == bi) v[u] = -3.0f;
    if (lane == 0) {{ cv[sg * TOPK + k] = bv; ci[sg * TOPK + k] = bi; }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {{
    constexpr uint NC = NSGT * TOPK, CPL = (NC + 31) / 32;
    float w[CPL]; uint wi[CPL];
    for (uint u = 0; u < CPL; u++) {{ uint c = lane + 32 * u; w[u] = (c < NC) ? cv[c] : -4.0f; wi[u] = (c < NC) ? ci[c] : 0xFFFFFFFFu; }}
    for (uint k = 0; k < TOPK; k++) {{
      float bv = w[0]; uint bi = wi[0];
      for (uint u = 1; u < CPL; u++) if (w[u] > bv || (w[u] == bv && wi[u] < bi)) {{ bv = w[u]; bi = wi[u]; }}
      simd_best(bv, bi);
      for (uint u = 0; u < CPL; u++) if (wi[u] == bi) w[u] = -5.0f;
      if (lane == 0) sel[k] = bi;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}
// router: softmax (fp32) over NE, top-K (lowest index on ties), renormalised weights. 1 TG x 512.
// M tokens: grid (1, M); g + t * RSH, eid / ew + t * TOPK
kernel void k_topk(device const float* g [[buffer(0)]], device uint* eid [[buffer(1)]], device float* ew [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float p[NE], rv[16], cv[16 * TOPK]; threadgroup uint ci[16 * TOPK], sel[TOPK];
  g += tgp.y * RSH; eid += tgp.y * TOPK; ew += tgp.y * TOPK;
  float v = (tid < NE) ? g[tid] : -INFINITY;
  float m = simd_max(v); if (lane == 0) rv[sg] = m; threadgroup_barrier(mem_flags::mem_threadgroup);
  m = rv[0]; for (uint k = 1; k < 16; k++) m = max(m, rv[k]); threadgroup_barrier(mem_flags::mem_threadgroup);
  float e = (tid < NE) ? exp(v - m) : 0.0f;
  float z = simd_sum(e); if (lane == 0) rv[sg] = z; threadgroup_barrier(mem_flags::mem_threadgroup);
  z = 0.0f; for (uint k = 0; k < 16; k++) z += rv[k];
  if (tid < NE) p[tid] = e / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  topk_sel<16, 1>(p, cv, ci, sel, tid, lane, sg);
  if (tid == 0) {{ float s = 0.0f; for (uint k = 0; k < TOPK; k++) s += p[sel[k]];
    for (uint k = 0; k < TOPK; k++) {{ eid[k] = sel[k]; ew[k] = p[sel[k]] / s; }} }}
}}
// act = silu(gate) * up for the TOPK experts (gu = per slot [gate INTER | up INTER], the gathered gate|up layout) and the shared expert (sgu = [g | u])
kernel void k_exp_act(device const float* gu [[buffer(0)]], device float* act [[buffer(1)]], device const float* sgu [[buffer(2)]], device float* sact [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {{
  const uint i = gid.x, t = gid.y; gu += t * TOPK * 2 * INTER; act += t * TOPK * INTER; sgu += t * RSH; sact += t * INTER;
  if (i < TOPK * INTER) {{ const uint k = i / INTER, j = i % INTER; float g = gu[k * 2 * INTER + j]; act[i] = g / (1.0f + exp(-g)) * gu[k * 2 * INTER + INTER + j]; }}
  else if (i < (TOPK + 1) * INTER) {{ uint j = i - TOPK * INTER; float g = sgu[j]; sact[j] = g / (1.0f + exp(-g)) * sgu[INTER + j]; }}
}}
// y = sum_k ew_k part_k + sigmoid(sgate) * sdown
kernel void k_moe_out(device const float* part [[buffer(0)]], device const float* ew [[buffer(1)]], device const float* sdown [[buffer(2)]],
    device const float* sgate [[buffer(3)]], device float* y [[buffer(4)]], uint i [[thread_position_in_grid]]) {{
  if (i < HD_) {{ float a = 0.0f; for (uint k = 0; k < TOPK; k++) a += part[k * HD_ + i] * ew[k]; y[i] = a + sigm(sgate[0]) * sdown[i]; }}
}}
"#
    )
}
