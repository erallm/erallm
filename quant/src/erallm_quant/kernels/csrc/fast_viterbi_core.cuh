
// ---------------- portability shim ----------------
typedef unsigned char fv_u8;
typedef unsigned short fv_u16;
typedef unsigned int fv_u32;
typedef unsigned long long fv_u64;
#ifdef FV_CPU_EMU
#include <cmath>
#include <cstring>
#include <vector>
#define FV_HD static inline
#define FV_INF INFINITY
#define FV_RESTRICT __restrict__
struct fv_f4 {
  float x, y, z, w;
};
FV_HD float fv_add(float a, float b) {
  return a + b;
}
FV_HD float fv_sub(float a, float b) {
  return a - b;
}
FV_HD float fv_mul(float a, float b) {
  return a * b;
}
FV_HD float fv_fma(float a, float b, float c) {
  return std::fmaf(a, b, c);
}
FV_HD float fv_h2f(fv_u16 h) {
  _Float16 x;
  std::memcpy(&x, &h, 2);
  return (float)x;
}
FV_HD float fv_h2f_lo(fv_u32 w) {
  return fv_h2f((fv_u16)(w & 0xFFFFu));
}
FV_HD float fv_h2f_hi(fv_u32 w) {
  return fv_h2f((fv_u16)(w >> 16));
}
FV_HD fv_f4 fv_ld4(const float* p) {
  fv_f4 r;
  r.x = p[0];
  r.y = p[1];
  r.z = p[2];
  r.w = p[3];
  return r;
}
FV_HD float fv_ldg(const float* p) {
  return *p;
}
#define FV_UNROLL
#define FV_PAR(...)                       \
  for (int tid = 0; tid < C::NT; ++tid) { \
    FvTS<C, LM>& ts = tsp[tid];           \
    (void)ts;                             \
    __VA_ARGS__                           \
  }
#else
#include <cuda_fp16.h>
#define FV_HD __device__ __forceinline__
#define FV_INF __int_as_float(0x7f800000)
#define FV_RESTRICT __restrict__
typedef float4 fv_f4;
FV_HD float fv_add(float a, float b) {
  return __fadd_rn(a, b);
}
FV_HD float fv_sub(float a, float b) {
  return __fsub_rn(a, b);
}
FV_HD float fv_mul(float a, float b) {
  return __fmul_rn(a, b);
}
FV_HD float fv_fma(float a, float b, float c) {
  return __fmaf_rn(a, b, c);
}
FV_HD float fv_h2f_lo(fv_u32 w) {
  return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu)));
}
FV_HD float fv_h2f_hi(fv_u32 w) {
  return __half2float(__ushort_as_half((unsigned short)(w >> 16)));
}
FV_HD fv_f4 fv_ld4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
FV_HD float fv_ldg(const float* p) {
  return __ldg(p);
}
#define FV_UNROLL _Pragma("unroll")
#define FV_PAR(...)         \
  {                         \
    const int tid = tid_;   \
    FvTS<C, LM>& ts = *tsp; \
    (void)ts;               \
    (void)tid;              \
    __VA_ARGS__             \
  }                         \
  __syncthreads();
#endif

// ---------------- configuration ----------------
template <int L_, int F_>
struct FvCfg {
  static constexpr int L = L_, F = F_;
  static constexpr int NT = 512;
  static constexpr int SH = L - F;      // edge bits
  static constexpr int NLOW = 1 << SH;  // edges
  static constexpr int NHI = 1 << F;    // predecessors per edge
  static constexpr int WB = L - 2 * F;  // bits of w = e >> F
  static constexpr int NWV = 1 << WB;
  static constexpr int NE = NLOW / NT;             // out-edges per thread (consecutive)
  static constexpr int XPG = NE < NHI ? NE : NHI;  // out-edges per w group
  static constexpr int NWG = NE / XPG;             // w groups per thread
  static constexpr int SPT = NE * NHI;             // states per thread (register LUT slice)
  static constexpr int BB = F <= 4 ? 4 : 8;        // back-pointer bits per edge
  static constexpr int WBITS = NE * BB;            // packed back-pointer bits per thread per step
  static constexpr int PC =
      XPG >= 4 ? 1 : 4 / XPG;  // independent first-min chains per out-edge (ILP >= 4)
  // padded cost layout: logical index a lives at a + PADF * (a >> PSH). A warp's cost stores hit logical addresses
  // tpos(e0) + (x << F) with a lane stride of exactly SPT = 2^PSH floats (one bank: 32-way conflict); the pad spreads
  // them over 8 bank quads (4-way, the minimum while the low 2 bits stay fixed for the float4 predecessor loads).
  // A predecessor run (NHI <= SPT floats, NHI-aligned) never straddles a pad, so the float4 loads stay contiguous.
  static constexpr int PSH = L - 9;
  static constexpr int PADF = 4;
  static constexpr int NLOWP = NLOW + PADF * (NLOW >> PSH);
  static_assert(WB >= 0 && NLOW % NT == 0 && NHI % 4 == 0 && NE % XPG == 0, "unsupported (L, F)");
  static_assert(NWV % XPG == 0,
                "w groups must not straddle the transposed row (affine write addresses)");
  static_assert(WBITS == 8 || WBITS == 16 || WBITS == 32 || WBITS == 64,
                "unsupported back-pointer word");
  static_assert(SPT == (1 << PSH) && NHI <= SPT && PADF % 4 == 0, "padded cost layout");
};
template <int B>
struct FvWord;
template <>
struct FvWord<8> {
  typedef fv_u8 T;
};
template <>
struct FvWord<16> {
  typedef fv_u16 T;
};
template <>
struct FvWord<32> {
  typedef fv_u32 T;
};
template <>
struct FvWord<64> {
  typedef fv_u64 T;
};

template <class C, int LM>
struct FvTS;
template <class C>
struct FvTS<C, 0> {
  float lr[C::SPT];
};  // FP32 LUT slice
template <class C>
struct FvTS<C, 1> {
  fv_u32 lh[C::SPT / 2];
};  // packed FP16 raw LUT slice
template <class C>
struct FvTS<C, 2> {
  int unused;
};  // global LUT

template <class C>
constexpr int fv_smem_floats() {
  return 2 * C::NLOWP + 256 + C::NT + 32 + C::NT + 32 + 4;
}

// transposed cost layout: in-edge ie = (hi << WB) | w lives at (w << F) | hi
template <class C>
FV_HD int fv_tpos(int ie) {
  return ((ie & (C::NWV - 1)) << C::F) | (ie >> C::WB);
}
// logical cost index -> padded shared-memory index
template <class C>
FV_HD int fv_pp(int a) {
  return a + C::PADF * (a >> C::PSH);
}

FV_HD bool fv_lt(float a, int ia, float b, int ib) {
  return a < b || (a == b && ia < ib);
}

template <class C, int LM>
FV_HD float fv_lut(const FvTS<C, LM>& ts, int hi, int j, int tid, const float* FV_RESTRICT lutg,
                   float rh, float rl) {
  if constexpr (LM == 0) {
    return ts.lr[hi * C::NE + j];
  } else if constexpr (LM == 1) {
    const int r = hi * C::NE + j;
    const fv_u32 w = ts.lh[r >> 1];
    const float raw = (r & 1) ? fv_h2f_hi(w) : fv_h2f_lo(w);
    return fv_fma(raw, rh, fv_mul(raw, rl));
  } else {
    return fv_ldg(lutg + ((hi << C::SH) | (tid * C::NE + j)));
  }
}

template <class C, int LM>
FV_HD void fv_load_lut(FvTS<C, LM>& ts, int tid, const float* FV_RESTRICT lutf,
                       const fv_u16* FV_RESTRICT lut16) {
  if constexpr (LM == 0) {
    FV_UNROLL
    for (int r = 0; r < C::SPT; ++r)
      ts.lr[r] = lutf[((r / C::NE) << C::SH) | (tid * C::NE + (r % C::NE))];
  } else if constexpr (LM == 1) {
    FV_UNROLL
    for (int r = 0; r < C::SPT; r += 2) {
      const fv_u32 a = lut16[((r / C::NE) << C::SH) | (tid * C::NE + (r % C::NE))];
      const fv_u32 b = lut16[(((r + 1) / C::NE) << C::SH) | (tid * C::NE + ((r + 1) % C::NE))];
      ts.lh[r >> 1] = a | (b << 16);
    }
  } else {
    ts.unused = 0;
  }
}

// one fused trellis step for this thread's NE out-edges; bprow == nullptr: back-pointers not stored
template <class C, int LM>
FV_HD void fv_step(const FvTS<C, LM>& ts, int tid, const float* FV_RESTRICT mcur,
                   float* FV_RESTRICT mnxt, float y,
                   typename FvWord<C::WBITS>::T* FV_RESTRICT bprow, const float* FV_RESTRICT lutg,
                   float rh, float rl) {
  typedef typename FvWord<C::WBITS>::T W;
  W word = 0;
  FV_UNROLL
  for (int g = 0; g < C::NWG; ++g) {
    const int e0 = tid * C::NE + g * C::XPG;
    const float* mrow = mcur + fv_pp<C>((e0 >> C::F) << C::F);
    const int t0 = fv_tpos<C>(e0);  // tpos(e0 + x) == tpos(e0) + (x << F)  (NWV % XPG == 0)
    // PC independent chains per out-edge (chain = hi mod PC), each a first minimum over its ascending hi subset;
    // merged lexicographically on (cost, hi) == the first minimum over all hi (all +inf -> hi 0)
    float best[C::XPG][C::PC];
    int idx[C::XPG][C::PC];
    FV_UNROLL
    for (int x = 0; x < C::XPG; ++x) {
      FV_UNROLL
      for (int c = 0; c < C::PC; ++c) {
        best[x][c] = FV_INF;
        idx[x][c] = 0;
      }
    }
    FV_UNROLL
    for (int hc = 0; hc < C::NHI; hc += 4) {
      const fv_f4 c4 = fv_ld4(mrow + hc);
      const float cc[4] = {c4.x, c4.y, c4.z, c4.w};
      FV_UNROLL
      for (int x = 0; x < C::XPG; ++x) {
        FV_UNROLL
        for (int q = 0; q < 4; ++q) {
          const float v = fv_lut<C, LM>(ts, hc + q, g * C::XPG + x, tid, lutg, rh, rl);
          const float d = fv_sub(y, v);
          const float cand = fv_add(cc[q], fv_mul(d, d));
          const int c = q % C::PC;
          if (cand < best[x][c]) {
            best[x][c] = cand;
            idx[x][c] = hc + q;
          }
        }
      }
    }
    FV_UNROLL
    for (int x = 0; x < C::XPG; ++x) {
      float b = best[x][0];
      int bi = idx[x][0];
      FV_UNROLL
      for (int c = 1; c < C::PC; ++c)
        if (fv_lt(best[x][c], idx[x][c], b, bi)) {
          b = best[x][c];
          bi = idx[x][c];
        }
      mnxt[fv_pp<C>(t0 + (x << C::F))] = b;
      word |= (W)bi << ((g * C::XPG + x) * C::BB);
    }
  }
  if (bprow) bprow[tid] = word;
}

// w9c final step: per-thread lexicographic (cost, full state) minimum
template <class C, int LM>
FV_HD void fv_final_state(const FvTS<C, LM>& ts, int tid, const float* FV_RESTRICT mcur, float y,
                          float* red_v, int* red_s, const float* FV_RESTRICT lutg, float rh,
                          float rl) {
  float bv = FV_INF;
  int bs = 0x7fffffff;
  FV_UNROLL
  for (int g = 0; g < C::NWG; ++g) {
    const int e0 = tid * C::NE + g * C::XPG;
    const float* mrow = mcur + fv_pp<C>((e0 >> C::F) << C::F);
    FV_UNROLL
    for (int hc = 0; hc < C::NHI; hc += 4) {
      const fv_f4 c4 = fv_ld4(mrow + hc);
      const float cc[4] = {c4.x, c4.y, c4.z, c4.w};
      FV_UNROLL
      for (int x = 0; x < C::XPG; ++x) {
        FV_UNROLL
        for (int q = 0; q < 4; ++q) {
          const float v = fv_lut<C, LM>(ts, hc + q, g * C::XPG + x, tid, lutg, rh, rl);
          const float d = fv_sub(y, v);
          const float cand = fv_add(cc[q], fv_mul(d, d));
          const int s = ((hc + q) << C::SH) | (e0 + x);
          if (fv_lt(cand, s, bv, bs)) {
            bv = cand;
            bs = s;
          }
        }
      }
    }
  }
  red_v[tid] = bv;
  red_s[tid] = bs;
}

// c22 final: per-thread lexicographic (cost, edge) minimum over the last cost vector
template <class C>
FV_HD void fv_final_edge(int tid, const float* FV_RESTRICT mcur, float* red_v, int* red_s) {
  float bv = FV_INF;
  int bs = 0x7fffffff;
  for (int j = 0; j < C::NE; ++j) {
    const int e = tid * C::NE + j;
    const float v = mcur[fv_pp<C>(fv_tpos<C>(e))];
    if (fv_lt(v, e, bv, bs)) {
      bv = v;
      bs = e;
    }
  }
  red_v[tid] = bv;
  red_s[tid] = bs;
}

template <class C>
FV_HD int fv_getbp(const typename FvWord<C::WBITS>::T* bp, int ri, int e) {
  const typename FvWord<C::WBITS>::T w = bp[ri * C::NT + e / C::NE];
  return (int)((w >> ((e % C::NE) * C::BB)) & ((1u << C::BB) - 1u));
}

template <class C, int LM>
FV_HD void fv_body(int bid, int nblk, FvTS<C, LM>* tsp, int tid_, const float* FV_RESTRICT Y, int B,
                   const float* FV_RESTRICT lutf, const fv_u16* FV_RESTRICT lut16, float rh,
                   float rl, typename FvWord<C::WBITS>::T* bp, int* FV_RESTRICT out, int p, int tb,
                   float* smem) {
  (void)tid_;
  float* m0 = smem;
  float* m1 = m0 + C::NLOWP;
  float* ys = m1 + C::NLOWP;
  float* red_v = ys + 256;
  float* red_v2 = red_v + C::NT;
  int* red_s = reinterpret_cast<int*>(red_v2 + 32);
  int* red_s2 = red_s + C::NT;
  int* bc = red_s2 + 32;
  const int start = 256 - p;
  FV_PAR(fv_load_lut<C, LM>(ts, tid, lutf, lut16);)
  for (int tile = bid; tile < B; tile += nblk) {
    const float* yt = Y + (size_t)tile * 256;
    FV_PAR(if (tid < 256) ys[tid] = yt[tid];
           for (int j = 0; j < C::NE; ++j) m0[fv_pp<C>(fv_tpos<C>(tid * C::NE + j))] = 0.0f;)
    // pass A: free, nf steps over positions (256 - p + i) & 255; pass B: pinned, nfb steps over positions 0..nfb-1.
    // ONE step loop for both passes (one inlined copy of the hot step); the pass-A finale runs at k == nf.
    float* mc = m0;
    float* mn = m1;
    const int nf = tb == 0 ? 2 * p - 1 : 2 * p;
    const int keep_lo = tb == 0 ? p - 1 : p;
    const int keep_hi = tb == 0 ? 2 * p - 2 : 2 * p - 1;
    const int nfb = tb == 0 ? 255 : 256;
    for (int k = 0; k < nf + nfb; ++k) {
      if (k == nf) {
        if (tb == 0) {
          const int rf = (start + nf) & 255;
          FV_PAR(fv_final_state<C, LM>(ts, tid, mc, ys[rf], red_v, red_s, lutf, rh, rl);)
        } else {
          FV_PAR(fv_final_edge<C>(tid, mc, red_v, red_s);)
        }
        FV_PAR(if (tid < 32) {
          float bv = red_v[tid * 16];
          int bs = red_s[tid * 16];
          for (int q = 1; q < 16; ++q) {
            const float v = red_v[tid * 16 + q];
            const int s = red_s[tid * 16 + q];
            if (fv_lt(v, s, bv, bs)) {
              bv = v;
              bs = s;
            }
          }
          red_v2[tid] = bv;
          red_s2[tid] = bs;
        })
        FV_PAR(if (tid == 0) {
          float bv = red_v2[0];
          int bs = red_s2[0];
          for (int q = 1; q < 32; ++q)
            if (fv_lt(red_v2[q], red_s2[q], bv, bs)) {
              bv = red_v2[q];
              bs = red_s2[q];
            }
          if (bs < 0 || bs >= (tb == 0 ? (1 << C::L) : C::NLOW))
            bs = 0;  // degenerate (all non-finite) input
          if (tb == 0) {
            int s = bs;
            for (int i = 2 * p - 1; i >= p; --i) {
              const int lo = s >> C::F;
              s = (fv_getbp<C>(bp, (start + i - 1) & 255, lo) << C::SH) | lo;
            }
            bc[0] = s;
          } else {
            int e = bs;
            for (int i = 2 * p - 1; i >= p; --i)
              e = (fv_getbp<C>(bp, (start + i) & 255, e) << C::WB) | (e >> C::F);
            bc[0] = e;
          }
        })
        FV_PAR(const int pe = tb == 0 ? (bc[0] & (C::NLOW - 1)) : bc[0];
               for (int j = 0; j < C::NE; ++j) {
                 const int e = tid * C::NE + j;
                 m0[fv_pp<C>(fv_tpos<C>(e))] = e == pe ? 0.0f : FV_INF;
               })
        mc = m0;
        mn = m1;
      }
      const bool pass_b = k >= nf;
      const int i = pass_b ? k - nf : k;
      const int ri = pass_b ? i : ((start + i) & 255);
      typename FvWord<C::WBITS>::T* row =
          (pass_b || (i >= keep_lo && i <= keep_hi)) ? bp + ri * C::NT : nullptr;
      FV_PAR(fv_step<C, LM>(ts, tid, mc, mn, ys[ri], row, lutf, rh, rl);)
      float* t = mc;
      mc = mn;
      mn = t;
    }
    FV_PAR(if (tid == 0) {
      const int pv = bc[0];
      int s = tb == 0 ? pv : ((fv_getbp<C>(bp, 255, pv) << C::SH) | pv);
      int* o = out + (size_t)tile * 256;
      o[255] = s;
      for (int ri = 255; ri >= 1; --ri) {
        const int lo = s >> C::F;
        s = (fv_getbp<C>(bp, ri - 1, lo) << C::SH) | lo;
        o[ri - 1] = s;
      }
    })
  }
}

#ifndef FV_CPU_EMU
template <int L, int F, int LM>
__global__ void __launch_bounds__(512, 1)
    fv_kernel(const float* __restrict__ Y, int B, const float* __restrict__ lutf,
              const fv_u16* __restrict__ lut16, float rh, float rl, void* bp_all,
              int* __restrict__ out, int p, int tb) {
  typedef FvCfg<L, F> C;
  extern __shared__ float4 fv_smem4[];
  FvTS<C, LM> ts;
  typename FvWord<C::WBITS>::T* bp =
      reinterpret_cast<typename FvWord<C::WBITS>::T*>(bp_all) + (size_t)blockIdx.x * 256 * C::NT;
  fv_body<C, LM>(blockIdx.x, gridDim.x, &ts, threadIdx.x, Y, B, lutf, lut16, rh, rl, bp, out, p, tb,
                 reinterpret_cast<float*>(fv_smem4));
}
#endif
