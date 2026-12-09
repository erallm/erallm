
typedef unsigned char fv_u8;
typedef unsigned short fv_u16;
typedef unsigned int fv_u32;
typedef unsigned long long fv_u64;
#ifdef FV128_CPU_EMU
#include <algorithm>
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
FV_HD fv_f4 fv_ld4(const float* p) {
  fv_f4 r;
  r.x = p[0];
  r.y = p[1];
  r.z = p[2];
  r.w = p[3];
  return r;
}
#define FV_UNROLL
#define FV_PAR(...)                       \
  for (int tid = 0; tid < C::NT; ++tid) { \
    Fv128TS<C>& ts = tsp[tid];            \
    (void)ts;                             \
    __VA_ARGS__                           \
  }
#else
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
FV_HD fv_f4 fv_ld4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
#define FV_UNROLL _Pragma("unroll")
#define FV_PAR(...)        \
  {                        \
    const int tid = tid_;  \
    Fv128TS<C>& ts = *tsp; \
    (void)ts;              \
    (void)tid;             \
    __VA_ARGS__            \
  }                        \
  __syncthreads();
#endif

template <int F_>
struct Fv128Cfg {
  static constexpr int L = 15, F = F_, TW = 128, NT = 512;
  static constexpr int SH = L - F;
  static constexpr int NLOW = 1 << SH;
  static constexpr int NHI = 1 << F;
  static constexpr int WB = L - 2 * F;
  static constexpr int NWV = 1 << WB;
  static constexpr int NE = NLOW / NT;
  static constexpr int XPG = NE < NHI ? NE : NHI;
  static constexpr int NWG = NE / XPG;
  static constexpr int SPT = NE * NHI;  // always 64 FP32 registers for L=15
  static constexpr int BB = F <= 4 ? 4 : 8;
  static constexpr int WBITS = NE * BB;
  static constexpr int PC = XPG >= 4 ? 1 : 4 / XPG;
  static_assert(WB >= 0 && NLOW % NT == 0 && NHI % 4 == 0 && NE % XPG == 0, "unsupported (15, F)");
  static_assert(NWV % XPG == 0, "w groups must not straddle transposed row");
  static_assert(WBITS == 8 || WBITS == 16 || WBITS == 32 || WBITS == 64,
                "unsupported back-pointer word");
};
template <int B>
struct Fv128Word;
template <>
struct Fv128Word<8> {
  typedef fv_u8 T;
};
template <>
struct Fv128Word<16> {
  typedef fv_u16 T;
};
template <>
struct Fv128Word<32> {
  typedef fv_u32 T;
};
template <>
struct Fv128Word<64> {
  typedef fv_u64 T;
};

template <class C>
struct Fv128TS {
  float lr[C::SPT];
};
template <class C>
constexpr int fv128_smem_floats() {
  return 2 * C::NLOW + 128 + C::NT + 32 + C::NT + 32 + 4;
}
template <class C>
FV_HD int fv128_tpos(int ie) {
  return ((ie & (C::NWV - 1)) << C::F) | (ie >> C::WB);
}
FV_HD bool fv128_lt(float a, int ia, float b, int ib) {
  return a < b || (a == b && ia < ib);
}

template <class C>
FV_HD void fv128_load_lut(Fv128TS<C>& ts, int tid, const float* FV_RESTRICT lutf) {
  FV_UNROLL
  for (int r = 0; r < C::SPT; ++r)
    ts.lr[r] = lutf[((r / C::NE) << C::SH) | (tid * C::NE + (r % C::NE))];
}

template <class C>
FV_HD void fv128_step(const Fv128TS<C>& ts, int tid, const float* FV_RESTRICT mcur,
                      float* FV_RESTRICT mnxt, float y,
                      typename Fv128Word<C::WBITS>::T* FV_RESTRICT bprow) {
  typedef typename Fv128Word<C::WBITS>::T W;
  W word = 0;
  FV_UNROLL
  for (int g = 0; g < C::NWG; ++g) {
    const int e0 = tid * C::NE + g * C::XPG;
    const float* mrow = mcur + ((e0 >> C::F) << C::F);
    float* wrow = mnxt + fv128_tpos<C>(e0);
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
          const float v = ts.lr[(hc + q) * C::NE + g * C::XPG + x];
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
        if (fv128_lt(best[x][c], idx[x][c], b, bi)) {
          b = best[x][c];
          bi = idx[x][c];
        }
      wrow[x << C::F] = b;
      word |= (W)bi << ((g * C::XPG + x) * C::BB);
    }
  }
  if (bprow) bprow[tid] = word;
}

template <class C>
FV_HD void fv128_final_state(const Fv128TS<C>& ts, int tid, const float* FV_RESTRICT mcur, float y,
                             float* red_v, int* red_s) {
  float bv = FV_INF;
  int bs = 0x7fffffff;
  FV_UNROLL
  for (int g = 0; g < C::NWG; ++g) {
    const int e0 = tid * C::NE + g * C::XPG;
    const float* mrow = mcur + ((e0 >> C::F) << C::F);
    FV_UNROLL
    for (int hc = 0; hc < C::NHI; hc += 4) {
      const fv_f4 c4 = fv_ld4(mrow + hc);
      const float cc[4] = {c4.x, c4.y, c4.z, c4.w};
      FV_UNROLL
      for (int x = 0; x < C::XPG; ++x) {
        FV_UNROLL
        for (int q = 0; q < 4; ++q) {
          const float v = ts.lr[(hc + q) * C::NE + g * C::XPG + x];
          const float d = fv_sub(y, v);
          const float cand = fv_add(cc[q], fv_mul(d, d));
          const int s = ((hc + q) << C::SH) | (e0 + x);
          if (fv128_lt(cand, s, bv, bs)) {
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

template <class C>
FV_HD int fv128_getbp(const typename Fv128Word<C::WBITS>::T* bp, int ri, int e) {
  const typename Fv128Word<C::WBITS>::T w = bp[ri * C::NT + e / C::NE];
  return (int)((w >> ((e % C::NE) * C::BB)) & ((1u << C::BB) - 1u));
}

template <class C>
FV_HD void fv128_body(int bid, int nblk, Fv128TS<C>* tsp, int tid_, const float* FV_RESTRICT Y,
                      int B, const float* FV_RESTRICT lutf, typename Fv128Word<C::WBITS>::T* bp,
                      int* FV_RESTRICT out, int p, float* smem) {
  (void)tid_;
  float* m0 = smem;
  float* m1 = m0 + C::NLOW;
  float* ys = m1 + C::NLOW;
  float* red_v = ys + 128;
  float* red_v2 = red_v + C::NT;
  int* red_s = reinterpret_cast<int*>(red_v2 + 32);
  int* red_s2 = red_s + C::NT;
  int* bc = red_s2 + 32;
  const int start = 128 - p;
  FV_PAR(fv128_load_lut<C>(ts, tid, lutf);)
  for (int tile = bid; tile < B; tile += nblk) {
    const float* yt = Y + (size_t)tile * 128;
    FV_PAR(if (tid < 128) ys[tid] = yt[tid];
           for (int j = 0; j < C::NE; ++j) m0[fv128_tpos<C>(tid * C::NE + j)] = 0.0f;)
    float* mc = m0;
    float* mn = m1;
    const int nf = 2 * p - 1;
    const int keep_lo = p - 1;
    const int keep_hi = 2 * p - 2;
    const int nfb = 127;
    for (int k = 0; k < nf + nfb; ++k) {
      if (k == nf) {
        const int rf = (start + nf) & 127;
        FV_PAR(fv128_final_state<C>(ts, tid, mc, ys[rf], red_v, red_s);)
        FV_PAR(if (tid < 32) {
          float bv = red_v[tid * 16];
          int bs = red_s[tid * 16];
          for (int q = 1; q < 16; ++q) {
            const float v = red_v[tid * 16 + q];
            const int s = red_s[tid * 16 + q];
            if (fv128_lt(v, s, bv, bs)) {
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
            if (fv128_lt(red_v2[q], red_s2[q], bv, bs)) {
              bv = red_v2[q];
              bs = red_s2[q];
            }
          if (bs < 0 || bs >= (1 << C::L)) bs = 0;
          int s = bs;
          for (int i = 2 * p - 1; i >= p; --i) {
            const int lo = s >> C::F;
            s = (fv128_getbp<C>(bp, (start + i - 1) & 127, lo) << C::SH) | lo;
          }
          bc[0] = s;
        })
        FV_PAR(const int pe = bc[0] & (C::NLOW - 1); for (int j = 0; j < C::NE; ++j) {
          const int e = tid * C::NE + j;
          m0[fv128_tpos<C>(e)] = e == pe ? 0.0f : FV_INF;
        })
        mc = m0;
        mn = m1;
      }
      const bool pass_b = k >= nf;
      const int i = pass_b ? (k - nf) : k;
      const int ri = pass_b ? i : ((start + i) & 127);
      typename Fv128Word<C::WBITS>::T* row =
          (pass_b || (i >= keep_lo && i <= keep_hi)) ? bp + ri * C::NT : nullptr;
      FV_PAR(fv128_step<C>(ts, tid, mc, mn, ys[ri], row);)
      float* t = mc;
      mc = mn;
      mn = t;
    }
    FV_PAR(if (tid == 0) {
      int s = bc[0];
      int* o = out + (size_t)tile * 128;
      o[127] = s;
      for (int ri = 127; ri >= 1; --ri) {
        const int lo = s >> C::F;
        s = (fv128_getbp<C>(bp, ri - 1, lo) << C::SH) | lo;
        o[ri - 1] = s;
      }
    })
  }
}

#ifndef FV128_CPU_EMU
template <int F>
__global__ void __launch_bounds__(512, 1)
    fv128_kernel(const float* __restrict__ Y, int B, const float* __restrict__ lutf, void* bp_all,
                 int* __restrict__ out, int p) {
  typedef Fv128Cfg<F> C;
  extern __shared__ float4 fv128_smem4[];
  Fv128TS<C> ts;
  typename Fv128Word<C::WBITS>::T* bp =
      reinterpret_cast<typename Fv128Word<C::WBITS>::T*>(bp_all) + (size_t)blockIdx.x * 128 * C::NT;
  fv128_body<C>(blockIdx.x, gridDim.x, &ts, threadIdx.x, Y, B, lutf, bp, out, p,
                reinterpret_cast<float*>(fv128_smem4));
}
#endif
