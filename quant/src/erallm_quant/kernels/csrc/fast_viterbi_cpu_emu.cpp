
template <int L, int F, int LM>
static int fv_emu_t(const float* Y, int B, const float* lutf, const fv_u16* lut16, float rh,
                    float rl, int* out, int p, int tb, int nblk) {
  typedef FvCfg<L, F> C;
  typedef typename FvWord<C::WBITS>::T W;
  std::vector<float> smem(fv_smem_floats<C>());
  std::vector<FvTS<C, LM>> tsa(C::NT);
  std::vector<W> bp((size_t)256 * C::NT);
  for (int b = 0; b < nblk; ++b) {
    std::fill(bp.begin(), bp.end(), (W)0x5A);  // garbage, like an uninitialised device scratch
    std::fill(smem.begin(), smem.end(), -12345.0f);
    fv_body<C, LM>(b, nblk, tsa.data(), 0, Y, B, lutf, lut16, rh, rl, bp.data(), out, p, tb,
                   smem.data());
  }
  return 0;
}
extern "C" int fv_emu_run(int L, int F, int lm, const float* Y, int B, const float* lutf,
                          const fv_u16* lut16, float rh, float rl, int* out, int p, int tb,
                          int nblk) {
  if (p < 1 || p > 128 || (tb != 0 && tb != 1) || nblk < 1) return -2;
#define FV_DISPATCH(Lc, Fc, LMc)       \
  if (L == Lc && F == Fc && lm == LMc) \
    return fv_emu_t<Lc, Fc, LMc>(Y, B, lutf, lut16, rh, rl, out, p, tb, nblk);
  FV_FOR_EACH_CONFIG(FV_DISPATCH)
#undef FV_DISPATCH
  return -1;
}
