pub(super) const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant constexpr uint V = $V, D = 2560, NG = 40, QB = 2560, VP = $VP, NROT = $NROT, NST = 4, NSG = 8, RB = 8;
constant constexpr uint NTG0 = $NTG0, NTGR = $NTGR, NTGD = $NTGD, SL0 = 1024, SLR = 512, MSLOT = SL0 + (NST - 1) * SLR;
constant constexpr uint ENC_NEG_INF = 0x007FFFFFu;
constant constexpr float U24 = 5.9604645e-08f;
#define GAM(n) ((n) * U24 / (1.0f - (n) * U24))
// st (uint): [0] L (order-encoded float, atomic max); [8..12) cumulative stats (stage-1 in, stage-2 in, stage-3 in, exact)
#define TARGS uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

inline uint sg_load(device atomic_uint* a, uint lane) {
  uint v = 0;
  if (lane == 0) v = atomic_load_explicit(a, memory_order_relaxed);
  return simd_broadcast(v, 0);
}
inline uint fenc(float f) { f = (f == 0.0f) ? 0.0f : f; uint b = as_type<uint>(f); return (b >> 31) ? ~b : (b | 0x80000000u); }
inline float fdec(uint u) { return as_type<float>((u >> 31) ? (u & 0x7FFFFFFFu) : ~u); }

// The reference logit of one row (whole simdgroup, result on all lanes). Exactly the per-row arithmetic of the
// metalkern::affine A8 K=2560 body: lane l owns 16-byte chunks c = l + 32u (u < 5); per chunk
// d = (s4.x + s4.y) + (s4.z + s4.w), s4 = 4-way float4 fma chain; XT = chunk sum of x; a = fma(s, d, fma(b, XT, a)).
// fp error <= GAM(32) * sum_i (|s| q_i + |b|) |x_i|  (<= 17 roundings per term).
inline float affrow(device const uchar* qs, device const uint* sb, uint row, device const float* x, uint lane) {
  device const uchar* qb = qs + (ulong)row * QB; device const uint* sbb = sb + (ulong)row * NG;
  float a = 0.0f;
  #pragma unroll
  for (uint u = 0; u < 5; u++) {
    uint c = lane + 32u * u;
    device const float4* xp = (device const float4*)(x + 16 * c);
    float4 X0 = xp[0], X1 = xp[1], X2 = xp[2], X3 = xp[3];
    float4 st_ = ((X0 + X1) + X2) + X3; float XT = (st_.x + st_.y) + (st_.z + st_.w);
    uint4 w = ((device const uint4*)(qb + 16 * c))[0]; uint sbv = sbb[c / 4];
    float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
    float4 Q0 = float4(as_type<uchar4>(w.x)), Q1 = float4(as_type<uchar4>(w.y)), Q2 = float4(as_type<uchar4>(w.z)), Q3 = float4(as_type<uchar4>(w.w));
    float4 s4 = fma(Q3, X3, fma(Q2, X2, fma(Q1, X1, fma(Q0, X0, float4(0.0f)))));
    float d = (s4.x + s4.y) + (s4.z + s4.w);
    a = fma(sc, d, fma(bi, XT, a));
  }
  return simd_sum(a);
}

// 8 four-bit digits of one word against lane-resident multipliers (T[f] = Ps_j 16^(kk-f)): one rounding per term
inline float dig8(uint w, thread const float* T) {
  float a = 0.0f;
  #pragma unroll
  for (int f = 0; f < 8; f++) a = fma(float(w & (15u << (4 * f))), T[f], a);
  return a;
}
inline float dig16(uint2 w, thread const float* T) { return dig8(w.y, T + 8) + dig8(w.x, T); }
inline float dig32(uint4 w, thread const float* T) { return (dig8(w.x, T) + dig8(w.y, T + 8)) + (dig8(w.z, T + 16) + dig8(w.w, T + 24)); }
template<ushort S> inline void tstep(thread float* v, uint lane) {
  bool up = (lane & S) != 0;
  #pragma unroll
  for (ushort i = 0; i < S; i++) { float send = up ? v[i] : v[i + S]; float keep = up ? v[i + S] : v[i]; v[i] = keep + simd_shuffle_xor(send, S); }
}
// v[0..8) per lane -> lanes with (lane & 7) == i get the row-i total
inline float treduce8(thread float* v, uint lane) {
  tstep<4>(v, lane); tstep<2>(v, lane); tstep<1>(v, lane);
  float t = v[0]; t += simd_shuffle_xor(t, ushort(8)); t += simd_shuffle_xor(t, ushort(16)); return t;
}

// ---- k_rot: P = A x; per-stage scaled P; per-token partial sums ----
// partial slots per TG: 0..3 K_k = sum half*Ps, 4..7 A_k = sum (2^b-1)|Ps|, 8..11 X_k^2 = sum P^2 w, 12 ||delta||^2 bound,
// 13 ||x||^2 (TG 0 only)
kernel void k_rot(device float* ps [[buffer(7)]], device float* partial [[buffer(8)]], device const float* x [[buffer(10)]],
                  device atomic_uint* st [[buffer(11)]], device const half* A [[buffer(16)]], device const float4* stg [[buffer(17)]], TARGS) {
  threadgroup float red[4][16];
  device const float4* x4 = (device const float4*)x;
  float4 xr[20];
  #pragma unroll
  for (int i = 0; i < 20; i++) xr[i] = x4[lane + 32 * i];
  float sv[8], av[8];
  #pragma unroll
  for (uint jj = 0; jj < 8; jj++) {
    device const half4* row = (device const half4*)(A + (ulong)(tg * 32 + sg * 8 + jj) * D);
    float s = 0.0f, a = 0.0f;
    #pragma unroll
    for (int i = 0; i < 20; i++) {
      float4 h = float4(row[lane + 32 * i]); float4 xv = xr[i];
      s = fma(h.x, xv.x, s); s = fma(h.y, xv.y, s); s = fma(h.z, xv.z, s); s = fma(h.w, xv.w, s);
      float4 ha = abs(h), xa = abs(xv);
      a = fma(ha.x, xa.x, a); a = fma(ha.y, xa.y, a); a = fma(ha.z, xa.z, a); a = fma(ha.w, xa.w, a);
    }
    sv[jj] = s; av[jj] = a;
  }
  #pragma unroll
  for (uint jj = 0; jj < 8; jj++) { sv[jj] = simd_sum(sv[jj]); av[jj] = simd_sum(av[jj]); }
  float4 cst[8];
  #pragma unroll
  for (uint jj = 0; jj < 8; jj++) cst[jj] = stg[min(lane, NST - 1) * D + tg * 32 + sg * 8 + jj];
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  #pragma unroll
  for (uint jj = 0; jj < 8; jj++) {
    uint j = tg * 32 + sg * 8 + jj; float s = sv[jj];
    if (lane < NST) {
      float4 c = cst[jj]; float p = c.x * s;
      ps[lane * D + j] = p;
      a0 += c.y * p; a1 += c.w * abs(p); a2 += s * s * c.z;
    } else if (lane == NST) { float dj = GAM(96.0f) * av[jj] * (1.0f + GAM(96.0f)); a0 += dj * dj; }
  }
  float q = 0.0f;
  #pragma unroll
  for (int i = 0; i < 20; i++) q += dot(xr[i], xr[i]);
  q = simd_sum(q);
  if (lane < NST) { red[sg][lane] = a0; red[sg][4 + lane] = a1; red[sg][8 + lane] = a2; }
  else if (lane == NST) red[sg][12] = a0;
  else if (lane == NST + 1) red[sg][13] = (tg == 0 && sg == 0) ? q : 0.0f;
  else if (lane == NST + 2) red[sg][14] = 0.0f;
  else if (lane == NST + 3) red[sg][15] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16) partial[tg * 16 + tid] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
  if (tg == 0 && tid == 0) atomic_store_explicit(&st[0], ENC_NEG_INF, memory_order_relaxed);
}

// ---- k_tok (1 TG): per-token constants -> tokc, per-lane digit multipliers of all stages -> mult ----
// tokc: [0..3] K_k, [4..7] X_k, [8..11] C_k (fp/rotation error terms); mult[sbase(k) + slot] = Ps_j 16^(kk-f)
kernel void k_tok(device const uint* dmap [[buffer(6)]], device const float* ps [[buffer(7)]], device const float* partial [[buffer(8)]],
                  device const float* cfg [[buffer(9)]], device float* tokc [[buffer(14)]], device float* mult [[buffer(19)]], TARGS) {
  threadgroup float sc[16];
  for (uint i = tid; i < MSLOT; i += 256) {
    uint m = dmap[i]; uint k = i < SL0 ? 0u : 1u + (i - SL0) / SLR, j = m & 4095u; int kk = int(m >> 12), f = int(i & 7);
    mult[i] = (j < D) ? ps[k * D + j] * as_type<float>(uint(127 + 4 * (kk - f)) << 23) : 0.0f;   // exact power of two
  }
  if (tid < 16) {
    float s = 0.0f;
    for (uint t = 0; t < NROT; t++) s += partial[t * 16 + tid];
    sc[tid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float xn = sqrt(sc[13]) * (1.0f + 1e-5f), dn = sqrt(sc[12]) * (1.0f + 1e-5f);
    float G = (cfg[0] * dn + (cfg[1] * GAM(32.0f) + cfg[2]) * xn) * (1.0f + 1e-4f);
    float E = 0.0f;
    #pragma unroll
    for (uint k = 0; k < NST; k++) {
      E += 2.0f * GAM(128.0f) * sc[4 + k] * (1.0f + 1e-4f);
      tokc[k] = sc[k]; tokc[4 + k] = sqrt(sc[8 + k]) * (1.0f + 1e-5f); tokc[8 + k] = (E + G) * (1.0f + 1e-4f) + 1e-4f;
    }
  }
}

// ---- k_s0: stage 0 for every row (persistent fixed grid) -> e0; TG best estimate -> exact logit -> L ----
kernel void k_s0(device const uint4* pl0 [[buffer(0)]], device const uchar* qs [[buffer(3)]], device const uint* sb [[buffer(4)]],
                 device const uint* orig [[buffer(5)]], device const float* x [[buffer(10)]], device atomic_uint* st [[buffer(11)]],
                 device float* e0 [[buffer(13)]], device const float* tokc [[buffer(14)]], device const float* mult [[buffer(19)]], TARGS) {
  threadgroup float tbe[NSG]; threadgroup uint tbr[NSG];
  float T0[32];
  #pragma unroll
  for (int f = 0; f < 32; f++) T0[f] = mult[lane * 32 + f];
  const float K0 = tokc[0];
  float be = -INFINITY; uint br = 0;
  for (uint b = tg * NSG + sg; b < VP / RB; b += NTG0 * NSG) {
    const uint r0 = b * RB, r = r0 + (lane % RB);
    device const uint4* p = pl0 + (ulong)r0 * 32 + lane;
    uint4 w[RB];
    #pragma unroll
    for (uint i = 0; i < RB; i++) w[i] = p[i * 32];
    float v[RB];
    #pragma unroll
    for (uint i = 0; i < RB; i++) v[i] = dig32(w[i], T0);
    float e = treduce8(v, lane) - K0;
    if (lane < RB) { e0[r] = e; if (r < V && e > be) { be = e; br = r; } }
  }
  { float m = simd_max(be); uint rr = simd_min(be == m ? br : 0xFFFFFFFFu);
    if (lane == 0) { tbe[sg] = m; tbr[sg] = rr; } }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float m = lane < NSG ? tbe[lane] : -INFINITY; uint rr = lane < NSG ? tbr[lane] : 0xFFFFFFFFu;
    float tm = simd_max(m); uint trr = simd_min(m == tm ? rr : 0xFFFFFFFFu);
    if (trr < V) {
      float lx = affrow(qs, sb, orig[trr], x, lane);
      if (lane == 0) atomic_fetch_max_explicit(&st[0], fenc(lx), memory_order_relaxed);
    }
  }
}

// ---- k_s1x: stages 1..3 for the stage-0 survivors and the exact logit for the stage-3 survivors (streamed) ----
// part[tg] = (best key, best orig row, #stage-1 in, #stage-2 in), part2[tg] = (#stage-3 in, #exact, 0, 0)
kernel void k_s1x(device const float* n0 [[buffer(1)]], device const uint2* plr [[buffer(2)]], device const uchar* qs [[buffer(3)]],
                  device const uint* sb [[buffer(4)]], device const uint* orig [[buffer(5)]], device const float* x [[buffer(10)]],
                  device atomic_uint* st [[buffer(11)]], device uint4* part [[buffer(12)]], device const float* e0 [[buffer(13)]],
                  device const float* tokc [[buffer(14)]], device const float* mult [[buffer(19)]], TARGS) {
  threadgroup uint4 rb_b[NSG]; threadgroup uint2 rb_c[NSG];
  float T1[16], T2[16], T3[16];
  #pragma unroll
  for (int f = 0; f < 16; f++) { T1[f] = mult[SL0 + lane * 16 + f]; T2[f] = mult[SL0 + SLR + lane * 16 + f]; T3[f] = mult[SL0 + 2 * SLR + lane * 16 + f]; }
  const float X0 = tokc[4], C0 = tokc[8];
  const float K1 = tokc[1], X1 = tokc[5], C1 = tokc[9], K2 = tokc[2], X2 = tokc[6], C2 = tokc[10], K3 = tokc[3], X3 = tokc[7], C3 = tokc[11];
  uint2 best = uint2(0u, 0xFFFFFFFFu);
  uint c1 = 0, c2 = 0, c3 = 0, cx = 0;
  device const uint2* p1 = plr;
  device const uint2* p2 = plr + (ulong)VP * 32;
  device const uint2* p3 = plr + (ulong)2 * VP * 32;
  for (uint b = tg * NSG + sg; b < VP / RB; b += NTGR * NSG) {
    const uint r0 = b * RB, r = r0 + (lane % RB);
    const bool own = lane < RB;
    float L = fdec(sg_load(&st[0], lane));
    const float ee0 = e0[r], a0 = abs(ee0);
    float e = ee0;
    float ub = e + fma(n0[r], X0, C0) + 2e-5f * a0;
    bool keep = ub >= L && r < V;
    uint km = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep && own)));
    if (km == 0) continue;
    c1 += popcount(km);
    // stage 1
    uint2 w[RB]; float v[RB];
    #pragma unroll
    for (uint i = 0; i < RB; i++) w[i] = ((km >> i) & 1u) ? p1[(ulong)(r0 + i) * 32 + lane] : uint2(0u);
    float nk = keep ? as_type<float>(((device const uint*)p1)[(ulong)r * 64 + 63]) : 0.0f;
    #pragma unroll
    for (uint i = 0; i < RB; i++) v[i] = ((km >> i) & 1u) ? dig16(w[i], T1) : 0.0f;
    e = e + (treduce8(v, lane) - K1);
    ub = e + fma(nk, X1, C1) + 1e-5f * (abs(e) + a0);
    keep = keep && ub >= L;
    km = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep && own)));
    if (km == 0) continue;
    c2 += popcount(km);
    // stage 2
    #pragma unroll
    for (uint i = 0; i < RB; i++) w[i] = ((km >> i) & 1u) ? p2[(ulong)(r0 + i) * 32 + lane] : uint2(0u);
    nk = keep ? as_type<float>(((device const uint*)p2)[(ulong)r * 64 + 63]) : 0.0f;
    #pragma unroll
    for (uint i = 0; i < RB; i++) v[i] = ((km >> i) & 1u) ? dig16(w[i], T2) : 0.0f;
    e = e + (treduce8(v, lane) - K2);
    ub = e + fma(nk, X2, C2) + 1e-5f * (abs(e) + a0);
    keep = keep && ub >= L;
    km = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep && own)));
    if (km == 0) continue;
    c3 += popcount(km);
    // stage 3
    #pragma unroll
    for (uint i = 0; i < RB; i++) w[i] = ((km >> i) & 1u) ? p3[(ulong)(r0 + i) * 32 + lane] : uint2(0u);
    nk = keep ? as_type<float>(((device const uint*)p3)[(ulong)r * 64 + 63]) : 0.0f;
    #pragma unroll
    for (uint i = 0; i < RB; i++) v[i] = ((km >> i) & 1u) ? dig16(w[i], T3) : 0.0f;
    e = e + (treduce8(v, lane) - K3);
    ub = e + fma(nk, X3, C3) + 1e-5f * (abs(e) + a0);
    L = max(L, fdec(sg_load(&st[0], lane)));
    keep = keep && ub >= L;
    uint kx = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep && own)));
    cx += popcount(kx);
    while (kx != 0) {
      uint i = ctz(kx); kx &= kx - 1;
      uint o = orig[r0 + i];
      float lx = affrow(qs, sb, o, x, lane);
      uint key = fenc(lx);
      if (key > best.x || (key == best.x && o < best.y)) best = uint2(key, o);
      if (lane == 0) atomic_fetch_max_explicit(&st[0], key, memory_order_relaxed);
    }
  }
  if (lane == 0) { rb_b[sg] = uint4(best, c1, c2); rb_c[sg] = uint2(c3, cx); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint4 r = rb_b[0]; uint2 c = rb_c[0];
    for (uint s = 1; s < NSG; s++) {
      uint4 q = rb_b[s]; c += rb_c[s];
      if (q.x > r.x || (q.x == r.x && q.y < r.y)) { q.z += r.z; q.w += r.w; r = q; } else { r.z += q.z; r.w += q.w; }
    }
    part[2 * tg] = r; part[2 * tg + 1] = uint4(c, 0u, 0u);
  }
}

// ---- dense reference: every row through affrow, best per TG (ties -> lowest row) ----
kernel void k_dense(device const uchar* qs [[buffer(3)]], device const uint* sb [[buffer(4)]], device const float* x [[buffer(10)]],
                    device uint4* part [[buffer(12)]], TARGS) {
  threadgroup uint2 rb_b[NSG];
  uint2 b = uint2(0u, 0xFFFFFFFFu);
  for (uint r = (tg * NSG + sg) * 4; r < V; r += NTGD * NSG * 4) {
    float o[4];
    #pragma unroll
    for (uint i = 0; i < 4; i++) o[i] = affrow(qs, sb, min(r + i, V - 1), x, lane);
    #pragma unroll
    for (uint i = 0; i < 4; i++) { uint key = fenc(o[i]); if (r + i < V && (key > b.x || (key == b.x && r + i < b.y))) b = uint2(key, r + i); }
  }
  if (lane == 0) rb_b[sg] = b;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint2 r = rb_b[0];
    for (uint s = 1; s < NSG; s++) { uint2 c = rb_b[s]; if (c.x > r.x || (c.x == r.x && c.y < r.y)) r = c; }
    part[2 * tg] = uint4(r, 0u, 0u); part[2 * tg + 1] = uint4(0u);
  }
}

// dense logits of all rows, for checks
kernel void k_logits(device const uchar* qs [[buffer(3)]], device const uint* sb [[buffer(4)]], device const float* x [[buffer(10)]],
                     device float* lg [[buffer(12)]], TARGS) {
  for (uint r = tg * NSG + sg; r < V; r += NTGD * NSG) { float lx = affrow(qs, sb, r, x, lane); if (lane == 0) lg[r] = lx; }
}

// ---- k_final: argmax over per-TG results (ties -> lowest row); stats ----
kernel void k_final(device const uint4* part [[buffer(12)]], device uint* out [[buffer(18)]], device atomic_uint* st [[buffer(11)]],
                    constant uint& npf [[buffer(15)]], TARGS) {
  threadgroup uint4 red[8]; threadgroup uint2 red2[8];
  const uint np = npf & 0x7FFFFFFFu;   // bit 31: accumulate stats
  uint bk = 0u, bo = 0xFFFFFFFFu; uint4 cs = uint4(0u);
  for (uint i = tid; i < np; i += 256) {
    uint4 p = part[2 * i], p2 = part[2 * i + 1];
    cs += uint4(p.z, p.w, p2.x, p2.y);
    if (p.x > bk || (p.x == bk && p.y < bo)) { bk = p.x; bo = p.y; }
  }
  uint mk = simd_max(bk); uint o = simd_min(bk == mk ? bo : 0xFFFFFFFFu);
  cs = uint4(simd_sum(cs.x), simd_sum(cs.y), simd_sum(cs.z), simd_sum(cs.w));
  if (lane == 0) { red[sg] = cs; red2[sg] = uint2(mk, o); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint2 r = red2[0]; uint4 c = red[0];
    for (uint s = 1; s < 8; s++) { uint2 q = red2[s]; c += red[s]; if (q.x > r.x || (q.x == r.x && q.y < r.y)) r = q; }
    out[0] = r.y;
    if (npf >> 31) for (uint k = 0; k < 4; k++) atomic_fetch_add_explicit(&st[8 + k], c[k], memory_order_relaxed);
  }
}
"#;
