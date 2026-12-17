//! Fusion pass 1 (multi-dispatch): fewer dependent dispatches per layer, same arithmetic order except where noted.
//!   k_hc_norm_inj : grouped RMSNorm + the 4 inject dots as per-stream partials (was k_hc_norm + k_bfdot; summation order of
//!                   the inject dot changes: 4 stream partials instead of one 10240-long reduction)
//!   k_hc_out2     : k_hc_out reading the inject partials
//!   k_sum_write   : out_proj K-slice partial sum + HC write (was k_sum6 + k_hc_write; identical arithmetic)
//!   k_moe_write   : shared-expert gate dot (per TG, redundant) + expert combine + HC write (was k_bfdot + k_moe_out + k_hc_write)
//!   k_edn_sdn     : the 10 expert down slices and the shared-expert down (A8, 2 slice units) in one dispatch

#[allow(dead_code)]
pub fn fuse_msl(d: usize, nst: usize, topk: usize, eps: f32, b_edn: &str, b_sdn: &str) -> String {
    fuse_msl_cfg(d, nst, topk, 640, 6, eps, b_edn, b_sdn)
}

#[allow(clippy::too_many_arguments)]
pub fn fuse_msl_cfg(
    d: usize,
    nst: usize,
    topk: usize,
    inter: usize,
    out_nsl: usize,
    eps: f32,
    b_edn: &str,
    b_sdn: &str,
) -> String {
    fuse_msl_cfg_probit(d, nst, topk, inter, out_nsl, eps, b_edn, b_sdn, false)
}

#[allow(clippy::too_many_arguments)]
pub fn fuse_msl_cfg_probit(
    d: usize,
    nst: usize,
    topk: usize,
    inter: usize,
    out_nsl: usize,
    eps: f32,
    b_edn: &str,
    b_sdn: &str,
    probit: bool,
) -> String {
    let combine_loop = if probit {
        "for (uint k = 0; k < FTOPK; k++) { const float w = ew[k]; if (w != 0.0f) a += part[k * FD + i] * w; }"
    } else {
        "for (uint k = 0; k < FTOPK; k++) a += part[k * FD + i] * ew[k];"
    };
    crate::model_cfg::norm_msl(format!(
        r#"
constant constexpr uint FD = {d}, FNST = {nst}, FTOPK = {topk}, FINTER = {inter}, FOUT_NSL = {out_nsl};
constant constexpr float FEPS = {eps:e}f;
inline float bff(ushort h) {{ return as_type<float>(uint(h) << 16); }}
// FNST*NCH threadgroups x 256 (NCH = FD/256 chunks per stream): each TG recomputes its stream's sum of squares (the
// stream is 2560 floats, 10 loads per thread), normalises its own 256-element chunk and writes 4 inject partials
// blkp[tg * FNST + j]; k_hc_out2 sums the FNST*NCH partials. (Was FNST TGs with a 2560-long serial loop each.)
constant constexpr uint NCH = FD / 256;
// token t of M: h + t * FNST * FD, n in the K-sliced layout nsl(t, k, M), blkp + t * 160
inline void hcni40(device const float* h, device const ushort* w, device float* n, device const ushort* wi, device float* blkp,
    uint v, uint tk, uint M, uint tid, uint lane, uint sg, threadgroup float* red, threadgroup float* rj) {{
  const uint s = v / NCH, i = (v % NCH) * 256 + tid;
  h += tk * FNST * FD; blkp += tk * FNST * NCH * FNST;
  float ss = 0.0f; for (uint u = 0; u < NCH; u++) {{ float x = h[s * FD + tid + 256 * u]; ss += x * x; }}
  ss = simd_sum(ss); if (lane == 0) red[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < 8; k++) t += red[k];
  float r = rsqrt(t / float(FD) + FEPS);
  const float x = h[s * FD + i] * r * (bff(w[s * FD + i]) + NORM_OFF); n[nsl(tk, s * FD + i, M)] = x;
  for (uint j = 0; j < FNST; j++) {{ float a = simd_sum(bff(wi[j * FNST * FD + s * FD + i]) * x); if (lane == 0) rj[j * 8 + sg] = a; }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < FNST) {{ float a = 0.0f; for (uint k = 0; k < 8; k++) a += rj[tid * 8 + k]; blkp[v * FNST + tid] = a; }}
}}
kernel void k_hc_norm_inj(device const float* h [[buffer(0)]], device const ushort* w [[buffer(1)]], device float* n [[buffer(2)]],
    device const ushort* wi [[buffer(3)]], device float* blkp [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[8], rj[8 * FNST];
  hcni40(h, w, n, wi, blkp, tgp.x, tgp.y, ntg.y, tid, lane, sg, red, rj);
}}
inline float sgf(float v) {{ return 1.0f / (1.0f + exp(-v)); }}
kernel void k_hc_out2(device const float* up [[buffer(0)]], device const float* n [[buffer(1)]], device const float* blkp [[buffer(2)]],
    device float* mixed [[buffer(3)]], device float* inj [[buffer(4)]], uint2 gid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]]) {{
  const uint j = gid.x, t = gid.y, M = gsz.y; up += t * FNST * FD; blkp += t * FNST * NCH * FNST; mixed += t * FD; inj += t * FNST;
  if (j < FD) {{ float a = 0.0f; for (uint s = 0; s < FNST; s++) a += sgf(up[s * FD + j]) * n[nsl(t, s * FD + j, M)]; mixed[j] = a / float(FNST); }}
  if (j < FNST) {{ float b = 0.0f; for (uint p = 0; p < FNST * NCH; p++) b += blkp[p * FNST + j]; inj[j] = 2.0f * sgf(b / float(FNST)); }}
}}
// M tokens: part = out_proj K-slice partials [6][M][FD]; h + t * FNST * FD
kernel void k_sum_write(device const float* part [[buffer(0)]], device const float* inj [[buffer(1)]], device float* h [[buffer(2)]], uint2 gid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]]) {{
  const uint c = gid.x, t = gid.y, M = gsz.y; h += t * FNST * FD; inj += t * FNST;
  if (c < FNST * FD) {{ const uint i = c % FD; float a = 0.0f; for (uint s = 0; s < FOUT_NSL; s++) a += part[(s * M + t) * FD + i]; h[c] += a * inj[c / FD]; }}
}}
// grid FNST*FD/256 TGs x 256. part = [10 experts | shared down] x FD
kernel void k_moe_write(device const float* part [[buffer(0)]], device const float* ew [[buffer(1)]], device const ushort* sgw [[buffer(2)]],
    device const float* x [[buffer(3)]], device const float* inj [[buffer(4)]], device float* h [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[8];
  const uint c = gid.x, t = gid.y; part += t * (FTOPK + 1) * FD; ew += t * FTOPK; x += t * FD; inj += t * FNST; h += t * FNST * FD;
  float d = 0.0f; for (uint i = tid; i < FD; i += 256) d += bff(sgw[i]) * x[i];
  d = simd_sum(d); if (lane == 0) red[sg] = d; threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0.0f; for (uint k = 0; k < 8; k++) g += red[k];
  if (c < FNST * FD) {{ const uint i = c % FD; float a = 0.0f; {combine_loop}
    h[c] += (a + sgf(g) * part[FTOPK * FD + i]) * inj[c / FD]; }}
}}
"#
    )) + &edn_sdn("k_edn_sdn", b_edn, b_sdn)
}

/// the 10 expert down slices + the shared-expert down (body `b_sdn`: A8, or A4 for the 4-bit dense recompression)
pub fn edn_sdn(name: &str, b_edn: &str, b_sdn: &str) -> String {
    format!(
        r#"
kernel void {name}(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
    device const uint* eid [[buffer(4)]], device const uchar* qs2 [[buffer(7)]], device const uint* sb2 [[buffer(8)]], device const float* x2 [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsgt [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint g = tg * nsgt + sg, per = (ntg * nsgt) / (FTOPK + 2u), s = g / per;
  if (s < FTOPK) {{ const uint e = eid[s];
    {b_edn}(qs, sb, eid + s, x + s * FINTER, y + s * FD, FD, g - s * per, per, lane); (void)e; }}
  else if (s < FTOPK + 2u) {b_sdn}(qs2, sb2, x2, y + FTOPK * FD, FD, g - FTOPK * per, 2u * per, lane);
}}
"#
    )
}
