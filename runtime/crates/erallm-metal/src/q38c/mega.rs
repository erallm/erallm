//! Megakernel pass 1: one persistent dispatch per GDN decoder layer (the PLE layer included) instead of ~21 dependent
//! dispatches. MNTG x 256 threads stay resident; the former kernels become stages separated by a device-wide atomic
//! barrier (iteration-capped: a non-co-resident grid fails safe with st[0] = 1 instead of hanging the GPU).
//! Same arithmetic per stage as the multi-dispatch path (eng.rs, fuse.rs); stages that used other thread counts are
//! remapped onto 256-thread threadgroups (128-thread stages: two virtual threadgroups per real one; k_topk keeps its
//! 16-simdgroup reduction order -> bit-identical; k_ple runs 256-wide -> its 3 reductions sum in a different order).
//! Coherence: no threadgroup ever reads an address that another threadgroup wrote earlier in the same dispatch after
//! having read it itself: every stage output has its own scratch address, h is updated out of place
//! (h -> [h_ple] -> h_mid -> h), so stale L1 lines are never consumed.
//! Weight offsets are compile-time constants (all GDN layers share one arena layout; asserted at build time).
use crate::eng::{self, Layer, Mix, Scr};
use crate::metalkern::affine::{body_name, AOpts, Aff};
use metal::*;
use std::cell::Cell;

pub const MNTG: usize = 80;

/// scratch layout (floats)
const SCR: &[(&str, usize)] = &[
    ("n1", 10240),
    ("blk1", 160),
    ("part1", 3200),
    ("m1", 320),
    ("up1", 10240),
    ("mixed1", 2560),
    ("inj1", 4),
    ("proj", 16480),
    ("y", 6144),
    ("xo", 6144),
    ("part2", 15360),
    ("hmid", 10240),
    ("n2", 10240),
    ("blk2", 160),
    ("part3", 3200),
    ("m2", 320),
    ("up2", 10240),
    ("mixed2", 2560),
    ("inj2", 4),
    ("rs", 1568),
    ("gu", 12800),
    ("act", 6400),
    ("sact", 640),
    ("pd", 28160),
    ("emb", 2560),
    ("pkv", 12800),
    ("hple", 10240),
];
fn scr_offsets() -> (Vec<(&'static str, usize)>, usize) {
    let mut o = 0;
    let mut v = vec![];
    for (n, l) in SCR {
        v.push((*n, o));
        o += l.div_ceil(64) * 64;
    }
    (v, o)
}

/// byte offsets of every weight a GDN(+PLE) layer kernel reads, in a fixed order
fn woffs(ly: &Layer) -> Vec<(&'static str, u64)> {
    let Mix::Gdn {
        inp,
        out,
        cw,
        al,
        dt,
        nw,
        ..
    } = &ly.mix
    else {
        panic!("mega: not a GDN layer")
    };
    let mut v = vec![
        ("ha_norm", ly.ha.norm),
        ("ha_inj", ly.ha.inj),
        ("ha_dq", ly.ha.down.q),
        ("ha_ds", ly.ha.down.sb),
        ("ha_uq", ly.ha.up.q),
        ("ha_us", ly.ha.up.sb),
        ("in_q", inp.q),
        ("in_s", inp.sb),
        ("cw", *cw),
        ("al", *al),
        ("dt", *dt),
        ("nw", *nw),
        ("out_q", out.q),
        ("out_s", out.sb),
        ("hm_norm", ly.hm.norm),
        ("hm_inj", ly.hm.inj),
        ("hm_dq", ly.hm.down.q),
        ("hm_ds", ly.hm.down.sb),
        ("hm_uq", ly.hm.up.q),
        ("hm_us", ly.hm.up.sb),
        ("rsh_q", ly.rsh.q),
        ("rsh_s", ly.rsh.sb),
        ("egu_q", ly.egu.q),
        ("egu_s", ly.egu.sb),
        ("ed_q", ly.ed.q),
        ("ed_s", ly.ed.sb),
        ("sdn_q", ly.sdn.q),
        ("sdn_s", ly.sdn.sb),
        ("sgw", ly.sgw),
    ];
    if let Some(p) = &ly.ple {
        v.extend([
            ("pkv_q", p.kv.q),
            ("pkv_s", p.kv.sb),
            ("p_nk", p.nk),
            ("p_nq", p.nq),
            ("p_nc", p.nc),
            ("p_cw", p.cw),
        ]);
    }
    v
}

/// shared stage functions (appended after eng::library_src, which defines the helpers / constants / GEMV bodies)
const STAGES: &str = r#"
// ===== megakernel pass 1 =====
constant constexpr uint MNTG_ = $MNTG$u, MSG = MNTG_ * 8u, MCAP = 400000u;
inline void gsync(device atomic_uint* bar, thread uint& bi, uint tid, device uint* st) {
  bi += 1u;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_add_explicit(bar, 1u, memory_order_relaxed);
    uint target = bi * MNTG_, spins = 0;
    while (atomic_load_explicit(bar, memory_order_relaxed) < target) { if (++spins > MCAP) { st[0] = 1u; break; } }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}
// = k_hc_mid, element i
inline void m_hcmid(device const float* part, device float* m, uint i) {
  if (i < LOW) { float a = 0.0f; for (uint s = 0; s < HC_NSL; s++) a += part[s * LOW + i]; a /= float(NST); m[i] = a / (1.0f + exp(-a)); }
}
// = k_hc_out2, element j
inline void m_hcout(device const float* up, device const float* n, device const float* blkp, device float* mixed, device float* inj, uint j) {
  if (j < FD) { float a = 0.0f; for (uint s = 0; s < FNST; s++) a += sgf(up[s * FD + j]) * n[s * FD + j]; mixed[j] = a / float(FNST); }
  if (j < FNST) { float b = 0.0f; for (uint p = 0; p < FNST * NCH; p++) b += blkp[p * FNST + j]; inj[j] = 2.0f * sgf(b / float(FNST)); }
}
// = k_gdn_step for virtual threadgroup tg (128 threads: tid < 128, sg < 4)
inline void m_gdnstep(device const float* qkv, device const float* ab, device const ushort* cw, device const ushort* alog, device const ushort* dtb,
    device const float* cs_in, device float* cs_out, device float* S, device float* y, uint tg, uint tid, uint lane, uint sg,
    threadgroup float* qs, threadgroup float* ks, threadgroup float* red) {
  const uint h = tg / (DV / 4), blk = tg % (DV / 4), kh = h / (HV / HK), dvr = blk * 4 + sg;
  const uint cq = kh * DK + tid, ck = KEY + kh * DK + tid;
  float qv = conv4(cw, cs_in, qkv, cq), kv = conv4(cw, cs_in, qkv, ck);
  float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
  if (lane == 0) { red[sg] = sq; red[4 + sg] = sk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sq = (red[0] + red[1]) + (red[2] + red[3]); sk = (red[4] + red[5]) + (red[6] + red[7]);
  qs[tid] = qv * rsqrt(sq + 1e-6f) * QSCALE; ks[tid] = kv * rsqrt(sk + 1e-6f);
  if (h % (HV / HK) == 0 && blk == 0) { cs_out[cq] = cs_in[CH + cq]; cs_out[CH + cq] = cs_in[2 * CH + cq]; cs_out[2 * CH + cq] = qkv[cq];
    cs_out[ck] = cs_in[CH + ck]; cs_out[CH + ck] = cs_in[2 * CH + ck]; cs_out[2 * CH + ck] = qkv[ck]; }
  const uint cvv = 2 * KEY + h * DV + dvr;
  float v = conv4(cw, cs_in, qkv, cvv);
  if (lane == 0) { cs_out[cvv] = cs_in[CH + cvv]; cs_out[CH + cvv] = cs_in[2 * CH + cvv]; cs_out[2 * CH + cvv] = qkv[cvv]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float a = ab[h], b = ab[HV + h];
  const float g = exp(-exp(bf(alog[h])) * softplus(a + bf(dtb[h]))), beta = 1.0f / (1.0f + exp(-b));
  device float4* sp = (device float4*)(S + (h * DV + dvr) * DK) + lane;
  float4 s = *sp * g;
  const float4 k4 = ((threadgroup const float4*)ks)[lane], q4 = ((threadgroup const float4*)qs)[lane];
  float kvm = simd_sum(dot(s, k4));
  float delta = (v - kvm) * beta;
  s = s + k4 * delta;
  *sp = s;
  float o = simd_sum(dot(s, q4));
  if (lane == 0) y[h * DV + dvr] = o;
}
// = k_gdn_norm for head h (DV = 128 threads)
inline void m_gdnnorm(device const float* y, device const float* z, device const ushort* nw, device float* o, uint h, uint i, uint lane, uint sg, threadgroup float* red) {
  float v = y[h * DV + i];
  float ss = simd_sum(v * v); if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < DV / 32; k++) t += red[k];
  float zz = z[h * DV + i];
  o[h * DV + i] = v * rsqrt(t / float(DV) + EPS) * bf(nw[i]) * (1.0f / (1.0f + exp(-zz)));
}
// = k_topk on 256 threads (each thread owns entries tid and tid + 256; the per-simdgroup partials land in the same
// 16 slots as the 512-thread kernel, so every reduction has the same order -> bit-identical)
inline void m_topk(device const float* g, device uint* eid, device float* ew, uint tid, uint lane, uint sg,
    threadgroup float* p, threadgroup float* rv, threadgroup uint* ri, threadgroup uint* sel) {
  const uint t2 = tid + 256;
  float v1 = (tid < NE) ? g[tid] : -INFINITY, v2 = (t2 < NE) ? g[t2] : -INFINITY;
  float m1 = simd_max(v1), m2 = simd_max(v2); if (lane == 0) { rv[sg] = m1; rv[8 + sg] = m2; } threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = rv[0]; for (uint k = 1; k < 16; k++) m = max(m, rv[k]); threadgroup_barrier(mem_flags::mem_threadgroup);
  float e1 = (tid < NE) ? exp(v1 - m) : 0.0f, e2 = (t2 < NE) ? exp(v2 - m) : 0.0f;
  float z1 = simd_sum(e1), z2 = simd_sum(e2); if (lane == 0) { rv[sg] = z1; rv[8 + sg] = z2; } threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f; for (uint k = 0; k < 16; k++) z += rv[k]; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < NE) p[tid] = e1 / z;
  if (t2 < NE) p[t2] = e2 / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  topk_sel<8, 2>(p, rv + 16, ri, sel, tid, lane, sg);
  if (tid == 0) { float s = 0.0f; for (uint k = 0; k < TOPK; k++) s += p[sel[k]];
    for (uint k = 0; k < TOPK; k++) { eid[k] = sel[k]; ew[k] = p[sel[k]] / s; } }
}
// = k_exp_act, element i
inline void m_expact(device const float* gu, device float* act, device const float* sgu, device float* sact, uint i) {
  if (i < TOPK * INTER) { const uint k = i / INTER, j = i % INTER; float g = gu[k * 2 * INTER + j]; act[i] = g / (1.0f + exp(-g)) * gu[k * 2 * INTER + INTER + j]; }
  else if (i < (TOPK + 1) * INTER) { uint j = i - TOPK * INTER; float g = sgu[j]; sact[j] = g / (1.0f + exp(-g)) * sgu[INTER + j]; }
}
// = k_moe_write for threadgroup v (out of place: ho = hm + ...)
inline void m_moewrite(device const float* part, device const float* ew, device const ushort* sgw, device const float* x, device const float* inj,
    device const float* hm, device float* ho, uint v, uint tid, uint lane, uint sg, threadgroup float* red) {
  float d = 0.0f; for (uint i = tid; i < FD; i += 256) d += bff(sgw[i]) * x[i];
  d = simd_sum(d); if (lane == 0) red[sg] = d; threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0.0f; for (uint k = 0; k < 8; k++) g += red[k];
  const uint c = v * 256 + tid;
  if (c < FNST * FD) { const uint i = c % FD; float a = 0.0f; for (uint k = 0; k < FTOPK; k++) a += part[k * FD + i] * ew[k];
    ho[c] = hm[c] + (a + sgf(g) * part[FTOPK * FD + i]) * inj[c / FD]; }
}
// = k_ple for stream s on 256 threads (out of place: hp = h + gated + conv)
inline float tg_sum8(float v, threadgroup float* red, uint lane, uint sg) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < 8; k++) t += red[k];
  return t;
}
inline void m_ple(device const float* h, device float* hp, device const float* kv, device const ushort* nk, device const ushort* nq, device const ushort* nc,
    device const ushort* cw, device float* ring, uint pos, uint s, uint tid, uint lane, uint sg, threadgroup float* red) {
  constexpr uint NI = PD / 256;
  float kk[NI], hh[NI];
  float ssk = 0.0f, ssq = 0.0f;
  for (uint u = 0; u < NI; u++) { uint i = tid + 256 * u; kk[u] = kv[s * PD + i]; hh[u] = h[s * PD + i]; ssk += kk[u] * kk[u]; ssq += hh[u] * hh[u]; }
  ssk = tg_sum8(ssk, red, lane, sg); ssq = tg_sum8(ssq, red, lane, sg);
  const float rk = rsqrt(ssk / float(PD) + PEPS), rq = rsqrt(ssq / float(PD) + PEPS);
  float dt = 0.0f;
  for (uint u = 0; u < NI; u++) { uint i = tid + 256 * u; dt += (kk[u] * rk * bfp(nk[s * PD + i])) * (hh[u] * rq * bfp(nq[s * PD + i])); }
  dt = tg_sum8(dt, red, lane, sg) / sqrt(float(PD));
  const float gt = sign(dt) * sqrt(max(abs(dt), 1e-6f));
  const float sgm = 1.0f / (1.0f + exp(-gt));
  float gd[NI]; float ssg = 0.0f;
  for (uint u = 0; u < NI; u++) { uint i = tid + 256 * u; gd[u] = sgm * kv[PNST * PD + i]; ssg += gd[u] * gd[u]; }
  ssg = tg_sum8(ssg, red, lane, sg);
  const float rg = rsqrt(ssg / float(PD) + PEPS);
  const uint r0 = pos % 9u, r3 = (pos + 6u) % 9u, r6 = (pos + 3u) % 9u;
  for (uint u = 0; u < NI; u++) { uint i = tid + 256 * u;
    const uint c = s * PD + i;
    const float n = gd[u] * rg * bfp(nc[c]);
    const float cv = bfp(cw[4 * c]) * ring[r0 * PNST * PD + c] + bfp(cw[4 * c + 1]) * ring[r6 * PNST * PD + c]
                   + bfp(cw[4 * c + 2]) * ring[r3 * PNST * PD + c] + bfp(cw[4 * c + 3]) * n;
    ring[r0 * PNST * PD + c] = n;
    hp[c] = hh[u] + (gd[u] + cv / (1.0f + exp(-cv)));
  }
}
"#;

/// the kernel body for one GDN layer kind (`ple`: with the PLE block in front)
fn kernel_src(name: &str, w: &[(&str, u64)], ple: bool) -> String {
    let r = eng::gemv_r();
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
    let (so, _) = scr_offsets();
    let mut s = String::new();
    // Q38_MSKIP=name,..: timing ablation (drop a stage's work, keep its barrier); names in STAGE_NAMES order
    let skip: Vec<String> = std::env::var("Q38_MSKIP")
        .map(|v| v.split(',').map(String::from).collect())
        .unwrap_or_default();
    let names = stage_names(ple);
    let mut si = 0usize;
    let mut l = |x: &str| {
        if x.starts_with("  gsync(") {
            si += 1;
            s += x;
            s += "\n";
            return;
        }
        let nm = names.get(si).copied().unwrap_or("moewrite");
        let skipped = skip
            .iter()
            .any(|k| k == "all" || k == nm || (k == "small" && SMALL.contains(&nm)));
        if !(skipped
            && !x.starts_with("  threadgroup")
            && !x.starts_with("  uint bi")
            && !x.starts_with("  if (tg == 0 && tid == 0) atomic_store")
            && !x.starts_with("  device")
            && !x.starts_with("kernel")
            && x != "}")
        {
            s += x;
            s += "\n";
        }
    };
    let args = if ple {
        ", device const uchar* slot [[buffer(11)]], device float* ring [[buffer(12)]], constant uint& pos [[buffer(13)]]"
    } else {
        ""
    };
    l(&format!("kernel void {name}(device const uchar* A [[buffer(0)]], device float* sc [[buffer(1)]], device float* h [[buffer(2)]],
    device float* S [[buffer(3)]], device const float* cs_in [[buffer(4)]], device float* cs_out [[buffer(5)]],
    device atomic_uint* bar [[buffer(6)]], device atomic_uint* bar_next [[buffer(7)]], device uint* st [[buffer(8)]],
    device uint* eid [[buffer(9)]], device float* ew [[buffer(10)]]{args},
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{"));
    l("  threadgroup float4 tgm4[256]; threadgroup float* tgm = (threadgroup float*)tgm4; threadgroup uint tgu[128];");
    l("  uint bi = 0; const uint G = tg * 8u + sg;");
    l("  if (tg == 0 && tid == 0) atomic_store_explicit(bar_next, 0u, memory_order_relaxed);");
    for (n, o) in &so {
        l(&format!("  device float* {n} = sc + {o}u;"));
    }
    for (n, o) in w {
        l(&format!("  device const uchar* W_{n} = A + {o}ul;"));
    }
    let bar = "  gsync(bar, bi, tid, st);";
    let hin = if ple { "hple" } else { "h" };
    if ple {
        // PLE: emb (k_ple_emb) -> W_kv emb (k_plekv) -> k_ple (out of place into hple)
        l("  if (tg < 10u) { const uint i = tg * 256u + tid; const uint j = i / 160, dd = i % 160;
    device const uint* wq = (device const uint*)(slot) + j * 20; device const ushort* scl = (device const ushort*)(slot + 1280) + j * 5; device const ushort* bia = (device const ushort*)(slot + 1440) + j * 5;
    const uint q = (wq[dd / 8] >> (4 * (dd % 8))) & 15u; emb[i] = rbf(bfp(scl[dd / 32]) * float(q) + bfp(bia[dd / 32])); }");
        l(bar);
        l(&format!(
            "  {}(W_pkv_q, (device const uint*)W_pkv_s, emb, pkv, 12800u, G, MSG, lane);",
            b(Aff::A8, 2560, &o1)
        ));
        l(bar);
        l("  if (tg < 4u) m_ple(h, hple, pkv, (device const ushort*)W_p_nk, (device const ushort*)W_p_nq, (device const ushort*)W_p_nc, (device const ushort*)W_p_cw, ring, pos, tg, tid, lane, sg, tgm);");
        l(bar);
    }
    // ---- HC (attn) ----
    let hc = |l: &mut dyn FnMut(&str),
              x: &str,
              p: &str,
              hsrc: &str,
              n: &str,
              blk: &str,
              part: &str,
              m: &str,
              up: &str,
              mixed: &str,
              inj: &str| {
        l(&format!("  if (tg < FNST * NCH) hcni40({hsrc}, (device const ushort*)W_{p}_norm, {n}, (device const ushort*)W_{p}_inj, {blk}, tg, 0u, 1u, tid, lane, sg, tgm, tgm + 8);"));
        l(bar);
        l(&format!("  {{ const uint per = MSG / 10u, s = G / per; if (s < 10u) {}(W_{p}_dq + s * {}u, (device const uint*)W_{p}_ds + s * {}u, {n} + s * 1024u, {part} + s * 320u, 320u, G - s * per, per, lane); }}",
            b(Aff::A8, 1024, &o1), 320 * 1024, 320 * 1024 / 64));
        l(bar);
        l(&format!(
            "  if (tg < 2u) m_hcmid({part}, {m}, tg * 256u + tid);"
        ));
        l(bar);
        l(&format!(
            "  {}(W_{p}_uq, (device const uint*)W_{p}_us, {m}, {up}, 10240u, G, MSG, lane);",
            b(Aff::A8, 320, &o1)
        ));
        l(bar);
        l(&format!(
            "  if (tg < 10u) m_hcout({up}, {n}, {blk}, {mixed}, {inj}, tg * 256u + tid);"
        ));
        l(bar);
        let _ = x;
    };
    hc(
        &mut l, "", "ha", hin, "n1", "blk1", "part1", "m1", "up1", "mixed1", "inj1",
    );
    // ---- GDN mixer ----
    l(&format!(
        "  {}(W_in_q, (device const uint*)W_in_s, mixed1, proj, 16480u, G, MSG, lane);",
        b(Aff::A8, 2560, &o1)
    ));
    l(bar);
    l("  { const uint hf = tid >> 7, lt = tid & 127u, ls = sg & 3u; threadgroup float* base = tgm + hf * 272u;
    for (uint b0 = 2u * tg; b0 < HV * (DV / 4); b0 += 2u * MNTG_) {
      m_gdnstep(proj, proj + 16384, (device const ushort*)W_cw, (device const ushort*)W_al, (device const ushort*)W_dt, cs_in, cs_out, S, y, b0 + hf, lt, lane, ls, base, base + 128, base + 256);
      threadgroup_barrier(mem_flags::mem_threadgroup); } }");
    l(bar);
    l("  { const uint hf = tid >> 7, lt = tid & 127u, ls = sg & 3u;
    for (uint b0 = 2u * tg; b0 < HV; b0 += 2u * MNTG_) m_gdnnorm(y, proj + 10240, (device const ushort*)W_nw, xo, b0 + hf, lt, lane, ls, tgm + hf * 8u); }");
    l(bar);
    l(&format!("  {{ const uint per = MSG / 6u, s = G / per; if (s < 6u) {}(W_out_q + s * {}u, (device const uint*)W_out_s + s * {}u, xo + s * 1024u, part2 + s * 2560u, 2560u, G - s * per, per, lane); }}",
        b(Aff::A8, 1024, &o2), 2560 * 1024, 2560 * 1024 / 64));
    l(bar);
    l(&format!("  if (tg < 40u) {{ const uint c = tg * 256u + tid; const uint i = c % FD; float a = 0.0f; for (uint s = 0; s < 6u; s++) a += part2[s * FD + i]; hmid[c] = {hin}[c] + a * inj1[c / FD]; }}"));
    l(bar);
    // ---- HC (mlp) + MoE ----
    hc(
        &mut l, "", "hm", "hmid", "n2", "blk2", "part3", "m2", "up2", "mixed2", "inj2",
    );
    l(&format!(
        "  {}(W_rsh_q, (device const uint*)W_rsh_s, mixed2, rs, 1568u, G, MSG, lane);",
        b(Aff::A8, 2560, &o1)
    ));
    l(bar);
    l("  if (tg == 0) m_topk(rs, eid, ew, tid, lane, sg, tgm, tgm + 512, tgu, tgu + 96);");
    l(bar);
    let (og, od) = eng::gather_opts();
    l(&format!(
        "  {}(W_egu_q, (device const uint*)W_egu_s, eid, mixed2, gu, 12800u, G, MSG, lane);",
        body_name(Aff::A4, 2560, 1, &og)
    ));
    l(bar);
    l("  if (tg < 28u) m_expact(gu, act, rs + 288, sact, tg * 256u + tid);");
    l(bar);
    l(&format!("  {{ const uint per = MSG / 12u, s = G / per;
    if (s < 10u) {}(W_ed_q, (device const uint*)W_ed_s, eid + s, act + s * 640u, pd + s * FD, FD, G - s * per, per, lane);
    else if (s < 12u) {}(W_sdn_q, (device const uint*)W_sdn_s, sact, pd + 10u * FD, FD, G - 10u * per, 2u * per, lane); }}",
        body_name(Aff::A4, 640, 1, &od), b(Aff::A8, 640, &o1)));
    l(bar);
    l("  if (tg < 40u) m_moewrite(pd, ew, (device const ushort*)W_sgw, mixed2, inj2, hmid, h, tg, tid, lane, sg, tgm);");
    l("}");
    s
}

const SMALL: &[&str] = &[
    "hcni_a", "hcmid_a", "hcout_a", "gdnnorm", "sumwrite", "hcni_m", "hcmid_m", "hcout_m", "topk",
    "expact", "moewrite",
];
fn stage_names(ple: bool) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = if ple {
        vec!["pleemb", "plekv", "ple"]
    } else {
        vec![]
    };
    v.extend([
        "hcni_a", "hcdown_a", "hcmid_a", "hcup_a", "hcout_a", "gin", "gdnstep", "gdnnorm", "out6",
        "sumwrite", "hcni_m", "hcdown_m", "hcmid_m", "hcup_m", "hcout_m", "rsh", "topk", "egu",
        "expact", "edn", "moewrite",
    ]);
    v
}

pub struct Mega {
    gdn: Option<(ComputePipelineState, Vec<(&'static str, u64)>)>,
    ple: Option<(ComputePipelineState, Vec<(&'static str, u64)>)>,
    sc: Buffer,
    bar: Buffer,
    pub st: Buffer,
    cnt: Vec<Cell<u64>>,
}

impl Mega {
    /// compile the layer kernels for the layer kinds present in `layers` (all GDN layers must share one arena layout)
    pub fn new(dev: &Device, layers: &[Layer]) -> Mega {
        assert_eq!(
            crate::eng::ne(),
            288,
            "Q38_MEGA: the megakernel scratch layout (rs 1568) is built for 288 experts"
        );
        let gl: Vec<&Layer> = layers
            .iter()
            .filter(|l| matches!(l.mix, Mix::Gdn { .. }))
            .collect();
        let first_plain = gl.iter().find(|l| l.ple.is_none()).map(|l| woffs(l));
        let first_ple = gl.iter().find(|l| l.ple.is_some()).map(|l| woffs(l));
        for l in &gl {
            let w = woffs(l);
            let want = if l.ple.is_some() {
                first_ple.as_ref()
            } else {
                first_plain.as_ref()
            };
            assert_eq!(Some(&w), want, "mega: layer {} arena layout differs", l.idx);
        }
        let mut src = eng::library_src();
        src += &STAGES.replace("$MNTG$", &MNTG.to_string());
        if let Some(w) = &first_plain {
            src += &kernel_src("k_mgdn", w, false);
        }
        if let Some(w) = &first_ple {
            src += &kernel_src("k_mgdn_ple", w, true);
        }
        if std::env::var("Q38_MEGA_DUMP").is_ok() {
            std::fs::write("target/ref_audit/q38c_mega.metal", &src).unwrap();
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .unwrap_or_else(|e| panic!("mega MSL: {e}"));
        let pso = |n: &str| {
            let p = dev
                .new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
                .unwrap();
            eprintln!(
                "mega: {n} max threads/TG {} (need 256), static TG mem {} B",
                p.max_total_threads_per_threadgroup(),
                p.static_threadgroup_memory_length()
            );
            assert!(
                p.max_total_threads_per_threadgroup() >= 256,
                "mega: {n} cannot run 256-thread threadgroups"
            );
            p
        };
        let gdn = first_plain.map(|w| (pso("k_mgdn"), w));
        let ple = first_ple.map(|w| (pso("k_mgdn_ple"), w));
        let (_, n) = scr_offsets();
        let z = |b: usize| {
            let x = dev.new_buffer(b as u64, MTLResourceOptions::StorageModeShared);
            unsafe { std::ptr::write_bytes(x.contents() as *mut u8, 0, b) };
            x
        };
        Mega {
            gdn,
            ple,
            sc: z(4 * n),
            bar: z(4 * 128),
            st: z(16),
            cnt: (0..64).map(|_| Cell::new(0)).collect(),
        }
    }
    pub fn handles(&self, ly: &Layer) -> bool {
        matches!(ly.mix, Mix::Gdn { .. })
            && if ly.ple.is_some() {
                self.ple.is_some()
            } else {
                self.gdn.is_some()
            }
    }
    /// one GDN layer step as a single persistent dispatch
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        slot: usize,
    ) {
        // M = 1 only, acc = 1: state in place in S_fin, conv window cs[2(1-p)+1] -> cs[2p+1] (eng.rs convention)
        let Mix::Gdn { sf, cs, .. } = &ly.mix else {
            unreachable!()
        };
        let (pso, _) = if ly.ple.is_some() {
            self.ple.as_ref().unwrap()
        } else {
            self.gdn.as_ref().unwrap()
        };
        let c = self.cnt[ly.idx].get();
        self.cnt[ly.idx].set(c + 1);
        let (cur, next) = (
            ((c % 2) * 64) as usize + ly.idx,
            (((c + 1) % 2) * 64) as usize + ly.idx,
        );
        let par = pos % 2;
        e.set_compute_pipeline_state(pso);
        let bufs: [(&BufferRef, u64); 11] = [
            (&*ly.a, 0),
            (&*self.sc, 0),
            (&*s.h, 0),
            (&**sf, 0),
            (&*cs[2 * (1 - par) + 1], 0),
            (&*cs[2 * par + 1], 0),
            (&*self.bar, 4 * cur as u64),
            (&*self.bar, 4 * next as u64),
            (&*self.st, 0),
            (&*s.eid, 0),
            (&*s.ew, 0),
        ];
        for (i, (b, o)) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        if ly.ple.is_some() {
            assert!(
                !crate::eng::ple_bf16(),
                "mega: k_mgdn_ple does not support BF16 PLE staging"
            );
            e.set_buffer(
                11,
                Some(&s.stage),
                (slot * crate::eng::ple_slot_bytes()) as u64,
            );
            e.set_buffer(12, Some(&s.ring), 0);
            let p = pos as u32;
            e.set_bytes(13, 4, &p as *const u32 as *const _);
        }
        e.dispatch_thread_groups(MTLSize::new(MNTG as u64, 1, 1), MTLSize::new(256, 1, 1));
    }
    /// panics if any grid barrier hit its spin cap (grid not co-resident) since the last check
    pub fn check(&self) {
        let v = unsafe { *(self.st.contents() as *const u32) };
        if v != 0 {
            panic!(
                "mega: grid barrier spin cap hit (threadgroups not co-resident?) - results invalid"
            );
        }
    }
}
