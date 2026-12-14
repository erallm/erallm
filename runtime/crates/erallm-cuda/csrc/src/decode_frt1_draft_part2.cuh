// Textual continuation of decode_frt1_draft.cu (split to satisfy the 800-line source limit).
// Included exactly once by decode_frt1_draft.cu; not a standalone header.

// 7. k_frt1_dedup_sort_blocks: Grid 1, Block 256 -> canonical strictly ascending `uniq_blks`.
__global__ __launch_bounds__(256,
                             4) void k_frt1_dedup_sort_blocks(const uint32_t* __restrict__ cand,
                                                              uint32_t* __restrict__ uniq_blks,
                                                              uint32_t* __restrict__ n_blks_out,
                                                              uint32_t V, uint32_t n_cand) {
  __shared__ uint32_t seen[256];
  __shared__ uint32_t sw[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  seen[tid] = 0u;
  __syncthreads();

  const uint32_t nc = (n_cand < frt1::DRAFT_MAX_BLKS) ? n_cand : frt1::DRAFT_MAX_BLKS;
  if (tid < nc) {
    const uint32_t row = (cand[tid] < V) ? cand[tid] : (V - 1u);
    const uint32_t blk = row >> 7u;
    atomicOr(&seen[(blk >> 5u) & 255u], 1u << (blk & 31u));
  }
  __syncthreads();

  uint32_t word = seen[tid];
  const uint32_t c = __popc(word);
  const uint32_t inc = warp_scan_incl_u32(c, lane);
  if (lane == 31u) sw[warp_id] = inc;
  __syncthreads();
  if (warp_id == 0u) {
    const uint32_t v = (lane < 8u) ? sw[lane] : 0u;
    const uint32_t p = warp_scan_incl_u32(v, lane) - v;
    if (lane < 8u) sw[lane] = p;
  }
  __syncthreads();

  uint32_t off = sw[warp_id] + (inc - c);
  while (word != 0u) {
    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(word)) - 1);
    word &= (word - 1u);
    if (off < frt1::DRAFT_MAX_BLKS) uniq_blks[off] = tid * 32u + bit;
    ++off;
  }
  if (tid == 255u) {
    n_blks_out[0] = (off < frt1::DRAFT_MAX_BLKS) ? off : frt1::DRAFT_MAX_BLKS;
  }
}

// 8. k_frt1_k6_rescore_blocks: Fixed Grid (128), Block 256 (CUDA Graph safe, exact trellis-w15 K6).
__global__ __launch_bounds__(256, 4) void k_frt1_k6_rescore_blocks(
    const float* __restrict__ x, const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ suh_f16, const uint16_t* __restrict__ svh_f16,
    const uint32_t* __restrict__ uniq_blks, const uint32_t* __restrict__ n_blks_buf,
    float* __restrict__ blk_logits, float* __restrict__ tg_val, uint32_t* __restrict__ tg_row,
    uint32_t K, uint32_t N) {
  const uint32_t nb = (n_blks_buf[0] < frt1::DRAFT_MAX_BLKS) ? n_blks_buf[0] : frt1::DRAFT_MAX_BLKS;
  if (blockIdx.x >= nb) return;
  const uint32_t max_blk = (N >> 7u) - 1u;
  const uint32_t raw_blk = uniq_blks[blockIdx.x];
  const uint32_t n_blk = (raw_blk <= max_blk) ? raw_blk : max_blk;
  const uint32_t col0 = n_blk * 128u;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  const uint32_t ot_total = N >> 4u;
  constexpr uint32_t W = 48u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<96u> addr = make_stq_lane_addr<96u>(lane);
  const uint32_t hblk_total = K >> 7u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint32_t hb0 = 0u; hb0 < hblk_total; hb0 += CHUNK_HBLK) {
    const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_total) ? CHUNK_HBLK : (hblk_total - hb0);
#pragma unroll
    for (uint32_t p = 0u; p < (CHUNK_HBLK / 8u); ++p) {
      const uint32_t hbi = warp_id + p * 8u;
      if (hbi < hb_cnt) {
        const uint32_t kb = (hb0 + hbi) * 128u;
        F32x4 xv;
        xv.x = x[kb + lane] * ld_f16_ro(suh_f16 + kb + lane);
        xv.y = x[kb + lane + 32u] * ld_f16_ro(suh_f16 + kb + lane + 32u);
        xv.z = x[kb + lane + 64u] * ld_f16_ro(suh_f16 + kb + lane + 64u);
        xv.w = x[kb + lane + 96u] * ld_f16_ro(suh_f16 + kb + lane + 96u);
        const F32x4 r = stq_h128_warp(xv, lane);
        const uint32_t sb = hbi * 128u;
        s_xprep[sb + lane] = r.x;
        s_xprep[sb + lane + 32u] = r.y;
        s_xprep[sb + lane + 64u] = r.z;
        s_xprep[sb + lane + 96u] = r.w;
      }
    }
    __syncthreads();

    const uint32_t* wp = trellis_u32 + static_cast<size_t>(hb0 * 8u) * row_stride_w +
                         static_cast<size_t>(ot) * static_cast<size_t>(W);
    const size_t stride2 = row_stride_w * 2u;
    const uint32_t tk_cnt = hb_cnt * 8u;
    for (uint32_t tkl = 0u; tkl < tk_cnt; tkl += 2u) {
      const uint32_t sb0 = tkl * 16u + prow;
      const uint32_t sb1 = sb0 + 16u;
      stq_accum_2tile_lane_hoisted<96u>(wp, row_stride_w, addr, s_xprep[sb0], s_xprep[sb0 + 1u],
                                        s_xprep[sb0 + 8u], s_xprep[sb0 + 9u], s_xprep[sb1],
                                        s_xprep[sb1 + 1u], s_xprep[sb1 + 8u], s_xprep[sb1 + 9u], a0,
                                        a1, a2, a3);
      wp += stride2;
    }
    if (hb0 + CHUNK_HBLK < hblk_total) __syncthreads();
  }

  warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
  __syncthreads();

  if (warp_id == 0u) {
    const F32x4 v = {s_out[lane], s_out[lane + 32u], s_out[lane + 64u], s_out[lane + 96u]};
    const F32x4 h = stq_h128_warp(v, lane);
    const float v0 = h.x * ld_f16_ro(svh_f16 + col0 + lane);
    const float v1 = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
    const float v2 = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
    const float v3 = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);

    const uint32_t lo = blockIdx.x * 128u;
    blk_logits[lo + lane] = v0;
    blk_logits[lo + lane + 32u] = v1;
    blk_logits[lo + lane + 64u] = v2;
    blk_logits[lo + lane + 96u] = v3;

    float bv = -INFINITY;
    uint32_t br = 0xFFFFFFFFu;
    if (isfinite(v0)) {
      bv = v0;
      br = col0 + lane;
    }
    if (isfinite(v1) && (br == 0xFFFFFFFFu || v1 > bv)) {
      bv = v1;
      br = col0 + lane + 32u;
    }
    if (isfinite(v2) && (br == 0xFFFFFFFFu || v2 > bv)) {
      bv = v2;
      br = col0 + lane + 64u;
    }
    if (isfinite(v3) && (br == 0xFFFFFFFFu || v3 > bv)) {
      bv = v3;
      br = col0 + lane + 96u;
    }

    const bool any_ok = __any_sync(0xFFFFFFFFu, br != 0xFFFFFFFFu);
    const float mv = any_ok ? warp_max_f32(bv) : -INFINITY;
    const uint32_t mr =
        any_ok ? warp_min_u32((br != 0xFFFFFFFFu && bv == mv) ? br : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) {
      tg_val[blockIdx.x] = mv;
      tg_row[blockIdx.x] = mr;
    }
  }
}

// 9. k_frt1_argmax_phat_blocks: Grid 1, Block 256 -> final argmax token + exact rescored `p_hat`.
__global__ __launch_bounds__(256, 4) void k_frt1_argmax_phat_blocks(
    const float* __restrict__ tg_val, const uint32_t* __restrict__ tg_row,
    const float* __restrict__ blk_logits, const uint32_t* __restrict__ n_blks_buf,
    uint32_t* __restrict__ out_tok, float* __restrict__ out_prob, uint32_t V) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t nb = (n_blks_buf[0] < frt1::DRAFT_MAX_BLKS) ? n_blks_buf[0] : frt1::DRAFT_MAX_BLKS;

  __shared__ float s_v[8];
  __shared__ uint32_t s_r[8];
  __shared__ float s_gmax;

  const bool active = tid < nb;
  const float rv = active ? tg_val[tid] : -INFINITY;
  const uint32_t rr = active ? tg_row[tid] : 0xFFFFFFFFu;
  const bool ok = active && isfinite(rv) && rr < V;
  const float bv = ok ? rv : -INFINITY;
  const uint32_t br = ok ? rr : 0xFFFFFFFFu;

  const bool w_ok = __any_sync(0xFFFFFFFFu, ok);
  const float wv = w_ok ? warp_max_f32(bv) : -INFINITY;
  const uint32_t wr = w_ok ? warp_min_u32((ok && bv == wv) ? br : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  if (lane == 0u) {
    s_v[warp_id] = wv;
    s_r[warp_id] = wr;
  }
  __syncthreads();

  if (warp_id == 0u) {
    const bool s_ok = (lane < 4u) && isfinite(s_v[lane]) && s_r[lane] < V;
    const float sv = s_ok ? s_v[lane] : -INFINITY;
    const uint32_t sr = s_ok ? s_r[lane] : 0xFFFFFFFFu;
    const bool f_ok = __any_sync(0xFFFFFFFFu, s_ok);
    const float fv = f_ok ? warp_max_f32(sv) : -INFINITY;
    const uint32_t fr = f_ok ? warp_min_u32((s_ok && sv == fv) ? sr : 0xFFFFFFFFu) : 0u;
    if (lane == 0u) {
      out_tok[0] = (f_ok && fr < V) ? fr : 0u;
      s_gmax = f_ok ? fv : -INFINITY;
    }
  }
  __syncthreads();

  const float gmax = s_gmax;
  const uint32_t total_logits = nb * 128u;
  float z = 0.0f;
  if (isfinite(gmax)) {
    for (uint32_t i = tid; i < total_logits; i += 256u) {
      const float lv = blk_logits[i];
      if (isfinite(lv)) z += expf(lv - gmax);
    }
  }
  z = q4math::warp_sum(z);
  if (lane == 0u) s_v[warp_id] = z;
  __syncthreads();
  if (tid == 0u && out_prob != nullptr) {
    const float tot = s_v[0] + s_v[1] + s_v[2] + s_v[3] + s_v[4] + s_v[5] + s_v[6] + s_v[7];
    out_prob[0] = (isfinite(gmax) && tot > 0.0f) ? (1.0f / tot) : 0.0f;
  }
}

cudaError_t launch_frt1_draft_readout(const float* x, const uint32_t* lm_trellis_u32,
                                      const uint16_t* lm_suh_f16, const uint16_t* lm_svh_f16,
                                      erallm::Frt1DraftState& fr, uint32_t* out_tok,
                                      float* out_prob, uint32_t D, uint32_t V,
                                      cudaStream_t stream) {
  if (D == 0u || (D % 128u) != 0u || V == 0u || (V % 128u) != 0u || V > frt1::MAX_SUPPORTED_VOCAB) {
    return cudaErrorInvalidValue;
  }
  const uint32_t g128 = D >> 7u;
  const uint32_t ntg_scan = (V + 255u) / 256u;
  const uint32_t ntg_hist = (V + 1023u) / 1024u;
  const uint32_t topk = (V < frt1::DRAFT_TOPK) ? V : frt1::DRAFT_TOPK;

  // Every launch is checked with the NON-clearing `cudaPeekAtLastError` (`w6frt1::launch_chain`): the caller's single
  // `w6frt1::run_readout` check consumes the error once for Auto / Off and never for explicit On (Preserve).
  return w6frt1::launch_chain(
      cudaSuccess, [] { return cudaPeekAtLastError(); },
      [&] { k_frt1_had128<<<dim3(g128), dim3(32u), 0, stream>>>(x, fr.sgn.ptr(), fr.xh.ptr()); },
      [&] {
        k_frt1_scan<<<dim3(ntg_scan), dim3(256u), 0, stream>>>(
            fr.p4.ptr(), fr.s_f16.ptr(), fr.xh.ptr(), fr.scores.ptr(), fr.tg_minmax.ptr(), g128, V);
      },
      [&] {
        k_frt1_stats<<<dim3(1u), dim3(256u), 0, stream>>>(fr.tg_minmax.ptr(), fr.meta.ptr(),
                                                          fr.hist.ptr(), ntg_scan);
      },
      [&] {
        k_frt1_hist<<<dim3(ntg_hist), dim3(256u), 0, stream>>>(fr.scores.ptr(), fr.meta.ptr(),
                                                               fr.hist.ptr(), V);
      },
      [&] {
        k_frt1_cutoff_128<<<dim3(1u), dim3(256u), 0, stream>>>(fr.hist.ptr(), fr.cut.ptr(), topk);
      },
      [&] {
        k_frt1_count_chunks_128<<<dim3(ntg_hist), dim3(256u), 0, stream>>>(
            fr.scores.ptr(), fr.meta.ptr(), fr.cut.ptr(), fr.chunk_strict.ptr(), fr.chunk_tie.ptr(),
            V);
      },
      [&] {
        k_frt1_scan_chunks_128<<<dim3(1u), dim3(256u), 0, stream>>>(
            fr.chunk_strict.ptr(), fr.chunk_tie.ptr(), fr.chunk_strict_off.ptr(),
            fr.chunk_tie_off.ptr(), ntg_hist);
      },
      [&] {
        k_frt1_scatter_128<<<dim3(ntg_hist), dim3(256u), 0, stream>>>(
            fr.scores.ptr(), fr.meta.ptr(), fr.cut.ptr(), fr.chunk_strict_off.ptr(),
            fr.chunk_tie_off.ptr(), fr.cand.ptr(), V, topk);
      },
      [&] {
        k_frt1_dedup_sort_blocks<<<dim3(1u), dim3(256u), 0, stream>>>(
            fr.cand.ptr(), fr.uniq_blks.ptr(), fr.n_blks.ptr(), V, topk);
      },
      [&] {
        k_frt1_k6_rescore_blocks<<<dim3(frt1::DRAFT_MAX_BLKS), dim3(256u), 0, stream>>>(
            x, lm_trellis_u32, lm_suh_f16, lm_svh_f16, fr.uniq_blks.ptr(), fr.n_blks.ptr(),
            fr.blk_logits.ptr(), fr.tg_val.ptr(), fr.tg_row.ptr(), D, V);
      },
      [&] {
        k_frt1_argmax_phat_blocks<<<dim3(1u), dim3(256u), 0, stream>>>(
            fr.tg_val.ptr(), fr.tg_row.ptr(), fr.blk_logits.ptr(), fr.n_blks.ptr(), out_tok,
            out_prob, V);
      });
}

}  // namespace q4spec

namespace {

static_assert(w6frt1::kMaxVocab == frt1::MAX_SUPPORTED_VOCAB,
              "FRT1 policy / core vocab bound mismatch");

static std::string resolve_frt1_cache_path(const erallm::BundleTensorIndex& idx) {
  const char* env_p =
      std::getenv("ERALLM_CUDA_FRT1_CACHE");  // read once, only here (never in the preflight)
  if (env_p != nullptr && env_p[0] != '\0') return std::string(env_p);
  if (idx.has("__erallm.frt1_cache_path")) {
    const auto& tv = idx.get("__erallm.frt1_cache_path");
    if (tv.dtype == ERALLM_CUDA_DTYPE_U8 && tv.ndim == 1 && tv.data != nullptr && tv.nbytes > 0u) {
      const char* raw = reinterpret_cast<const char*>(tv.data);
      if (std::memchr(raw, '\0', tv.nbytes) == nullptr) {
        return std::string(raw, tv.nbytes);
      }
    }
  }
  return std::string();
}

}  // namespace

// `mode` is `ERALLM_CUDA_FRT1_DRAFT` as parsed once by the host-only preflight (`w6frt1` policy): Off never builds;
// Auto skips an ineligible config quietly and falls back (with a diagnostic) on a lookup / build failure; On throws on
// both. The tensor lookups and the eligibility check run INSIDE the `w6frt1::init_or_fallback` guard.
void ErallmCudaEngine::init_frt1_draft_state(const erallm::BundleTensorIndex& idx,
                                             w6env::Tri mode) {
  if (mode == w6env::Tri::Off || !spec) return;
  const size_t expected_su_bytes = static_cast<size_t>(d) * sizeof(uint16_t);
  const size_t expected_sv_bytes = static_cast<size_t>(vocab_size) * sizeof(uint16_t);
  const bool mtp_active = spec->mtp.loaded && spec->mtp_enabled;
  w6frt1::LmHeadViews<ErallmCudaTensorView> lm;
  auto eligible = [&] {
    const bool bytes_ok = w6frt1::lookup_lm_head(idx, d, vocab_size, lm);
    return w6frt1::ineligible_reason(mtp_active, head.lm_head.rate_n, d, vocab_size,
                                     frt1::MAX_SUPPORTED_VOCAB, bytes_ok);
  };

  // The build / alloc runs into a temporary RAII struct committed only on success, so any failure releases every
  // partial VRAM buffer. On: the failure propagates (Preserve: the CUDA error is left set). Auto: diagnostic + exact
  // draft head (Clear, as every other `DeviceBuf` op).
  const w6chk::ErrPolicy pol =
      (mode == w6env::Tri::On) ? w6chk::ErrPolicy::Preserve : w6chk::ErrPolicy::Clear;
  auto build = [&] {
    const ErallmCudaTensorView& tm = *lm.tr;
    const ErallmCudaTensorView& sm = *lm.su;
    const ErallmCudaTensorView& vm = *lm.sv;
    const size_t tr_u16_len = tm.nbytes / sizeof(uint16_t);
    std::vector<uint16_t> su(d), sv(vocab_size);
    std::memcpy(su.data(), sm.data, expected_su_bytes);
    std::memcpy(sv.data(), vm.data, expected_sv_bytes);

    std::vector<uint32_t> p4_host;
    std::vector<uint16_t> sc_host;
    bool from_cache = false;
    const std::string cache_path = resolve_frt1_cache_path(idx);
    frt1::load_or_build_stq_frt1(cache_path, tm.data, tr_u16_len, su.data(), sv.data(), d,
                                 vocab_size, p4_host, sc_host, from_cache);
    (void)from_cache;

    const std::array<float, 128> sg128 = frt1::sign128();
    std::vector<float> sgn_host(d);
    for (uint32_t j = 0u; j < d; ++j) sgn_host[j] = sg128[j & 127u];

    erallm::Frt1DraftState tmp;
    const uint32_t ntg_scan = (vocab_size + 255u) / 256u;
    const uint32_t ntg_hist = (vocab_size + 1023u) / 1024u;
    tmp.p4.upload_bytes(&vram, p4_host.data(), p4_host.size() / 4u, true, pol);
    tmp.s_f16.upload(&vram, sc_host.data(), sc_host.size(), true, pol);
    tmp.sgn.upload(&vram, sgn_host.data(), sgn_host.size(), true, pol);
    tmp.xh.alloc(&vram, d, false, pol);
    tmp.scores.alloc(&vram, vocab_size, false, pol);
    tmp.tg_minmax.alloc(&vram, ntg_scan, false, pol);
    tmp.meta.alloc_zero(&vram, 4u, false, pol);
    tmp.hist.alloc_zero(&vram, frt1::HIST_BINS, false, pol);
    tmp.cut.alloc_zero(&vram, 4u, false, pol);
    tmp.chunk_strict.alloc_zero(&vram, ntg_hist, false, pol);
    tmp.chunk_tie.alloc_zero(&vram, ntg_hist, false, pol);
    tmp.chunk_strict_off.alloc_zero(&vram, ntg_hist, false, pol);
    tmp.chunk_tie_off.alloc_zero(&vram, ntg_hist, false, pol);
    tmp.cand.alloc_zero(&vram, frt1::DRAFT_TOPK, false, pol);
    tmp.uniq_blks.alloc_zero(&vram, frt1::DRAFT_MAX_BLKS, false, pol);
    tmp.n_blks.alloc_zero(&vram, 1u, false, pol);
    tmp.blk_logits.alloc(&vram, static_cast<size_t>(frt1::DRAFT_MAX_BLKS) * 128u, false, pol);
    tmp.tg_val.alloc(&vram, frt1::DRAFT_MAX_BLKS, false, pol);
    tmp.tg_row.alloc(&vram, frt1::DRAFT_MAX_BLKS, false, pol);
    tmp.ready = true;
    spec->frt1 = std::move(tmp);
  };
  // Auto release is `spec->frt1.reset()` only: a failed `DeviceBuf` op already consumed its CUDA error once (Clear).
  (void)w6frt1::init_or_fallback(mode, spec->frt1, eligible, build);
}

void ErallmCudaEngine::run_mtp_draft_lm_head(const float* x_f32) {
  auto& sp = *spec;
  if (sp.frt1.ready) {
    // Explicit ERALLM_CUDA_FRT1_DRAFT=1: a failed readout latches `engine_corrupted` and rethrows the original
    // `CudaCallError` (CUDA error preserved), so MTP maintenance isolation can never turn it into 0 drafts. Its
    // record slot was provisioned by the public entry's host-only preflight (the failure record never allocates).
    if (w6frt1::readout_explicit(frt1_draft_cfg, true)) w6chk::require_slot(preserved_cuda);
    w6frt1::run_readout(
        frt1_draft_cfg, engine_corrupted,
        [&] {
          return q4spec::launch_frt1_draft_readout(
              x_f32, head.lm_head.trellis_u32.ptr(), head.lm_head.suh_f16.ptr(),
              head.lm_head.svh_f16.ptr(), sp.frt1, sp.verify_toks_dev.ptr(),
              sp.verify_probs_dev.ptr(), d, vocab_size, compute_stream);
        },
        [this](cudaError_t e, w6chk::ErrPolicy pol) {
          erallm::chk_cuda_rec(*this, e, "launch_frt1_draft_readout(mtp)", pol);
        });
    return;
  }
  if (!head.lm_head
           .is_stq()) {  // Recipe B affine-8b/g64 lm_head: the decode GEMV (FRT1 is never built)
    dense_gemv_m(head.lm_head, x_f32, d, sp.logits_m.ptr(), vocab_size, 1u, compute_stream);
  } else {
    // Draft head: always v1 numerics (MODE_OFF); `trellis_smallm_path` verified the v1 sm80 image at init.
    erallm::chk_cuda(
        trellis::launch_trellis_dense_smallm_v2(
            erallm::smallm_ws_for(*this, trellis::smv2::MODE_OFF), head.lm_head.rate_n, x_f32,
            head.lm_head.trellis_u32.ptr(), head.lm_head.suh_f16.ptr(), head.lm_head.svh_f16.ptr(),
            sp.logits_m.ptr(), 1u, d, vocab_size, compute_stream),
        "launch_trellis_dense_smallm(mtp_lm_head)");
  }
  erallm::chk_cuda(q4spec::launch_argmax_prob_m(sp.logits_m.ptr(), sp.argmax_vals_m.ptr(),
                                                sp.argmax_idxs_m.ptr(), sp.argmax_lse_m.ptr(),
                                                sp.verify_toks_dev.ptr(), sp.verify_probs_dev.ptr(),
                                                1u, vocab_size, compute_stream),
                   "launch_argmax_prob_m(mtp)");
}
