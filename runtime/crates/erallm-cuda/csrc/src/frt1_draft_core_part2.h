// Textual continuation of frt1_draft_core.h (split to satisfy the 800-line source limit).
// Included exactly once by frt1_draft_core.h; not a standalone header.

// M1 + M2 + m2: Directory-pinned `S1v2` read (`openat(O_NONBLOCK|O_NOFOLLOW)` + `fstat(S_ISREG)`).
inline bool read_frt1_cache_at(int dirfd, const std::string& leaf, uint32_t d, uint32_t v,
                               uint64_t expected_hash, size_t np, size_t ns,
                               std::vector<uint32_t>& out_p4, std::vector<uint16_t>& out_sc) {
#if !defined(_WIN32)
  if (dirfd < 0) return false;
  int flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
  FdGuard fd(openat_eintr(dirfd, leaf.c_str(), flags));
  if (fd.fd < 0) return false;
  struct stat st{};
  const size_t total_bytes = CACHE_HEADER_BYTES + np + ns;
  if (fstat_eintr(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(total_bytes)) {
    return false;
  }
  uint8_t hdr[CACHE_HEADER_BYTES];
  if (!read_exact_fd(fd.fd, hdr, CACHE_HEADER_BYTES)) return false;
  uint32_t f_v = 0u;
  uint64_t f_h = 0ULL, f_d = 0ULL;
  std::memcpy(&f_v, hdr + 4, sizeof(f_v));
  std::memcpy(&f_h, hdr + 8, sizeof(f_h));
  std::memcpy(&f_d, hdr + 16, sizeof(f_d));
  if (std::memcmp(hdr, CACHE_MAGIC, 4) != 0 || f_v != v || f_h != expected_hash ||
      f_d != static_cast<uint64_t>(d)) {
    return false;
  }
  std::vector<uint32_t> tmp_p4(np / sizeof(uint32_t));
  std::vector<uint16_t> tmp_sc(ns / sizeof(uint16_t));
  if (!read_exact_fd(fd.fd, reinterpret_cast<uint8_t*>(tmp_p4.data()), np) ||
      !read_exact_fd(fd.fd, reinterpret_cast<uint8_t*>(tmp_sc.data()), ns) || !read_eof_fd(fd.fd)) {
    return false;
  }
  out_p4.swap(tmp_p4);
  out_sc.swap(tmp_sc);
  return true;
#else
  (void)dirfd;
  (void)leaf;
  (void)d;
  (void)v;
  (void)expected_hash;
  (void)np;
  (void)ns;
  (void)out_p4;
  (void)out_sc;
  return false;
#endif
}

// M1 + M2 + m2: Exception-safe directory-pinned atomic publish (`openat(O_EXCL)` + `fsync` + `renameat`).
inline bool write_frt1_cache_at(int dirfd, const std::string& leaf,
                                const uint8_t hdr[CACHE_HEADER_BYTES], const uint32_t* p4,
                                size_t np, const uint16_t* sc, size_t ns, int& out_errno) {
#if !defined(_WIN32)
  try {
    out_errno = 0;
    if (dirfd < 0) {
      out_errno = EBADF;
      return false;
    }
    static std::atomic<uint64_t> s_seq{0u};
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    FdGuard fd(-1);
    std::string tmp_leaf;
    for (int attempt = 0; attempt < 32; ++attempt) {
      const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
      tmp_leaf = leaf + "." + std::to_string(pid) + "." + std::to_string(seq) + ".tmp";
      int flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC;
#ifdef O_NOFOLLOW
      flags |= O_NOFOLLOW;
#endif
      const int raw_fd = openat_eintr(dirfd, tmp_leaf.c_str(), flags, 0644);
      if (raw_fd >= 0) {
        fd.fd = raw_fd;
        break;
      }
      if (errno != EEXIST) {
        out_errno = errno;
        return false;
      }
    }
    if (fd.fd < 0) {
      out_errno = EEXIST;
      return false;
    }
    bool ok = write_all_fd(fd.fd, hdr, CACHE_HEADER_BYTES, out_errno) &&
              write_all_fd(fd.fd, reinterpret_cast<const uint8_t*>(p4), np, out_errno) &&
              write_all_fd(fd.fd, reinterpret_cast<const uint8_t*>(sc), ns, out_errno);
    if (ok && fsync_eintr(fd.fd) != 0) {
      out_errno = errno;
      ok = false;
    }
    if (::close(fd.release()) != 0 && ok) {
      out_errno = errno;
      ok = false;
    }
    if (!ok || ::renameat(dirfd, tmp_leaf.c_str(), dirfd, leaf.c_str()) != 0) {
      if (ok) out_errno = errno;
      (void)::unlinkat(dirfd, tmp_leaf.c_str(), 0);
      return false;
    }
    return true;
  } catch (...) {
    out_errno = ENOMEM;
    return false;
  }
#else
  (void)dirfd;
  (void)leaf;
  (void)hdr;
  (void)p4;
  (void)np;
  (void)sc;
  (void)ns;
  out_errno = ENOSYS;
  return false;
#endif
}

}  // namespace detail

// Memory-bounded, exception-safe parallel CPU builder for `FRT1-g128` (`p4`, `sc` via `metal_f2h`).
inline void build_stq_frt1_cpu_parallel(const uint8_t* tr_bytes, const uint16_t* suh_f16,
                                        const uint16_t* svh_f16, uint32_t d, uint32_t v,
                                        std::vector<uint32_t>& out_p4,
                                        std::vector<uint16_t>& out_sc) {
  const uint32_t g128 = d >> 7u;
  const uint32_t nblks = v >> 7u;
  const size_t gv = static_cast<size_t>(g128) * static_cast<size_t>(v);
  if (g128 == 0u || nblks == 0u || gv > (std::numeric_limits<size_t>::max() / 16u)) {
    throw std::runtime_error("FRT1-g128 builder dimension overflow");
  }
  // m3: Validate single-worker <= 32 MiB budget BEFORE allocating output vectors!
  constexpr size_t FIXED_WORKER_BYTES =
      (128u + 128u + 128u) * sizeof(float) + 48u * sizeof(uint32_t);
  const size_t max_d_for_budget =
      (MAX_BUILDER_SCRATCH_BYTES > FIXED_WORKER_BYTES)
          ? ((MAX_BUILDER_SCRATCH_BYTES - FIXED_WORKER_BYTES) / (128u * sizeof(float)))
          : 0u;
  if (d > max_d_for_budget) {
    throw std::runtime_error("FRT1-g128 per-worker scratch exceeds 32 MiB budget");
  }
  const size_t per_worker_bytes =
      static_cast<size_t>(d) * 128u * sizeof(float) + FIXED_WORKER_BYTES;
  const uint32_t mem_cap = static_cast<uint32_t>(MAX_BUILDER_SCRATCH_BYTES / per_worker_bytes);

  out_p4.assign(gv * 4u, 0u);
  out_sc.assign(gv, 0u);
  const std::array<float, 128> sg = sign128();

  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::exception_ptr first_err = nullptr;

  auto worker = [&](uint32_t b_start, uint32_t b_end) noexcept {
    try {
      std::vector<float> w(static_cast<size_t>(d) * 128u);
      float b[128];
      for (uint32_t blk = b_start; blk < b_end; ++blk) {
        if (failed.load(std::memory_order_acquire)) return;
        decode_stq_k6_block_f32(tr_bytes, suh_f16, svh_f16 + static_cast<size_t>(blk) * 128u, d, v,
                                blk, w.data());
        for (uint32_t o = 0u; o < 128u; ++o) {
          const uint32_t r = blk * 128u + o;
          for (uint32_t g = 0u; g < g128; ++g) {
            for (uint32_t j = 0u; j < 128u; ++j) {
              b[j] = w[static_cast<size_t>(g * 128u + j) * 128u + o] * sg[j];
            }
            fwht128(b);
            float sum_abs = 0.0f;
            uint32_t ww[4] = {0u, 0u, 0u, 0u};
            for (uint32_t j = 0u; j < 128u; ++j) {
              sum_abs += std::fabs(b[j]);
              if (b[j] >= 0.0f) ww[j >> 5u] |= (1u << (j & 31u));
            }
            const size_t idx = static_cast<size_t>(g) * v + r;
            std::memcpy(out_p4.data() + idx * 4u, ww, sizeof(ww));
            out_sc[idx] = metal_f2h(sum_abs * (1.0f / 128.0f));
          }
        }
      }
    } catch (...) {
      failed.store(true, std::memory_order_release);
      std::lock_guard<std::mutex> lk(err_mu);
      if (!first_err) first_err = std::current_exception();
    }
  };

  const unsigned hw = std::thread::hardware_concurrency();
  const uint32_t hw_cap = std::max<uint32_t>(1u, hw == 0u ? 4u : hw);
  const uint32_t n_threads = std::min<uint32_t>(nblks, std::min<uint32_t>(hw_cap, mem_cap));
  if (n_threads <= 1u) {
    worker(0u, nblks);
  } else {
    detail::ThreadJoinGuard guard;
    guard.pool.reserve(n_threads);
    for (uint32_t t = 0u; t < n_threads; ++t) {
      const uint32_t b0 = (nblks * t) / n_threads;
      const uint32_t b1 = (nblks * (t + 1u)) / n_threads;
      guard.pool.emplace_back(worker, b0, b1);
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

// Load verified `stq_lmh_frt1_v2.bin` ("S1v2" + `chk_stq_lm`) via component-wise `O_NOFOLLOW` `dirfd`,
// or build in parallel & atomically publish via `openat(O_EXCL)` + `renameat` (M1, M2, m2).
inline void load_or_build_stq_frt1(const std::string& cache_path, const uint8_t* tr_bytes,
                                   size_t tr_u16_len, const uint16_t* suh_f16,
                                   const uint16_t* svh_f16, uint32_t d, uint32_t v,
                                   std::vector<uint32_t>& out_p4, std::vector<uint16_t>& out_sc,
                                   bool& out_from_cache) {
  out_from_cache = false;
  const uint32_t g128 = d >> 7u;
  const size_t np = static_cast<size_t>(g128) * v * 16u;
  const size_t ns = static_cast<size_t>(g128) * v * 2u;
  const uint64_t expected_hash = chk_stq_lm_bytes(tr_bytes, tr_u16_len, suh_f16, d, svh_f16, v);

  std::string parent, leaf;
  detail::FdGuard dirfd(-1);
  int dir_errno = 0;
  const bool want_cache = !cache_path.empty();
  const bool path_ok = want_cache && detail::split_parent_leaf(cache_path, parent, leaf);
#if !defined(_WIN32)
  if (path_ok) {
    dirfd.fd = detail::open_parent_dirfd_nofollow(parent, /*create_missing=*/true, dir_errno);
    if (dirfd.fd >= 0 &&
        detail::read_frt1_cache_at(dirfd.fd, leaf, d, v, expected_hash, np, ns, out_p4, out_sc)) {
      out_from_cache = true;
      return;
    }
  }
#else
  if (path_ok) dir_errno = ENOSYS;
#endif

  build_stq_frt1_cpu_parallel(tr_bytes, suh_f16, svh_f16, d, v, out_p4, out_sc);

  if (want_cache) {
    int pub_errno = path_ok ? dir_errno : EINVAL;
    bool published = false;
    if (dirfd.fd >= 0) {
      uint8_t hdr[CACHE_HEADER_BYTES];
      std::memcpy(hdr, CACHE_MAGIC, 4);
      std::memcpy(hdr + 4, &v, sizeof(v));
      std::memcpy(hdr + 8, &expected_hash, sizeof(expected_hash));
      const uint64_t d64 = static_cast<uint64_t>(d);
      std::memcpy(hdr + 16, &d64, sizeof(d64));
      published = detail::write_frt1_cache_at(dirfd.fd, leaf, hdr, out_p4.data(), np, out_sc.data(),
                                              ns, pub_errno);
    }
    if (!published) {
      std::fprintf(stderr,
                   "[erallm-cuda] warning: failed to publish FRT1 cache '%s' (errno=%d); "
                   "continuing in-memory\n",
                   cache_path.c_str(), pub_errno);
    }
  }
}

struct DraftResultCpu {
  uint32_t token = 0u;
  float p_hat = 0.0f;
  uint32_t n_blks = 0u;
  float best_logit = -INFINITY;
  std::vector<uint32_t> rescored_blks;
};

// Complete deterministic 0-GPU CPU reference matching the CUDA kernels (exact Metal scan order,
// ascending-row cutoff tie-break, and canonical ascending `uniq_blks` rescore + softmax `p_hat`).
inline DraftResultCpu frt1_draft_cpu_ref(const float* x, const uint32_t* p4, const uint16_t* sc_f16,
                                         const uint32_t* tr_u32, const uint16_t* suh_f16,
                                         const uint16_t* svh_f16, uint32_t d, uint32_t v) {
  const uint32_t g128 = d >> 7u;
  const std::array<float, 128> sg = sign128();

  // 1. Had128 on (sgn * x) + prebuild per-group 512-entry nibble LUTs (exact Metal order)
  std::vector<float> luts(static_cast<size_t>(g128) * 512u);
  for (uint32_t g = 0u; g < g128; ++g) {
    float tmp[128];
    for (uint32_t j = 0u; j < 128u; ++j) tmp[j] = x[g * 128u + j] * sg[j];
    fwht128(tmp);
    frt1_build_nibble_lut128(tmp, luts.data() + static_cast<size_t>(g) * 512u);
  }

  // 2. 1-bit FRT1-g128 scan across all V rows using exact sequential 32-nibble Metal sum
  std::vector<float> scores(v, 0.0f);
  float gmin = INFINITY, gmax = -INFINITY;
  for (uint32_t r = 0u; r < v; ++r) {
    float acc = 0.0f;
    for (uint32_t g = 0u; g < g128; ++g) {
      const size_t idx = static_cast<size_t>(g) * v + r;
      const float sc = trellis::f16_u16_to_f32_host(sc_f16[idx]);
      const float dot =
          frt1_group_dot_metal_order(luts.data() + static_cast<size_t>(g) * 512u, p4 + idx * 4u);
      acc = std::fma(sc, dot, acc);
    }
    scores[r] = acc;
    if (std::isfinite(acc)) {
      if (acc < gmin) gmin = acc;
      if (acc > gmax) gmax = acc;
    }
  }

  // 3-6. 2048-bin histogram -> deterministic ascending-row cutoff compaction
  const float span = (std::isfinite(gmin) && std::isfinite(gmax)) ? (gmax - gmin) : 0.0f;
  const float inv = (span > 1e-12f) ? (2047.999f / span) : 0.0f;
  std::array<uint32_t, HIST_BINS> hist{};
  for (uint32_t r = 0u; r < v; ++r) hist[score_to_bin(scores[r], gmin, inv)] += 1u;

  const uint32_t topk = std::min<uint32_t>(DRAFT_TOPK, v);
  uint32_t acc_h = 0u, b_cut = 0u;
  for (int b = static_cast<int>(HIST_BINS) - 1; b >= 0; --b) {
    if (acc_h + hist[static_cast<size_t>(b)] >= topk) {
      b_cut = static_cast<uint32_t>(b);
      break;
    }
    acc_h += hist[static_cast<size_t>(b)];
  }
  const uint32_t n_strict = acc_h;
  const uint32_t n_tie = topk - acc_h;
  std::vector<uint32_t> cand(topk, 0u);
  uint32_t c_strict = 0u, c_tie = 0u;
  for (uint32_t r = 0u; r < v; ++r) {
    const uint32_t b = score_to_bin(scores[r], gmin, inv);
    if (b > b_cut && c_strict < topk) {
      cand[c_strict++] = r;
    } else if (b == b_cut && c_tie < n_tie) {
      cand[n_strict + c_tie++] = r;
    }
  }

  // 7. Deduplicate & canonically sort 128-row blocks in strictly ascending order (clamped <= 128)
  const uint32_t total_blks = v >> 7u;
  std::vector<uint8_t> seen(total_blks, 0u);
  for (uint32_t r : cand) {
    seen[std::min(r, v - 1u) >> 7u] = 1u;
  }
  std::vector<uint32_t> uniq_blks;
  for (uint32_t blk = 0u; blk < total_blks && uniq_blks.size() < DRAFT_MAX_BLKS; ++blk) {
    if (seen[blk]) uniq_blks.push_back(blk);
  }

  // 8-9. Exact K6 block rescore (`x @ W_blk`) + argmax + `p_hat`
  std::vector<float> x_prep(d);
  for (uint32_t g = 0u; g < g128; ++g) {
    float tmp[128];
    for (uint32_t j = 0u; j < 128u; ++j) {
      tmp[j] = x[g * 128u + j] * trellis::f16_u16_to_f32_host(suh_f16[g * 128u + j]);
    }
    trellis::stq_h128_cpu_sim(tmp, x_prep.data() + g * 128u);
  }

  const uint32_t it_total = d >> 4u;
  const uint32_t ot_total = v >> 4u;
  std::vector<float> blk_logits(uniq_blks.size() * 128u, -INFINITY);
  float best_v = -INFINITY;
  uint32_t best_r = 0u;
  bool has_fin = false;

  for (size_t bi = 0u; bi < uniq_blks.size(); ++bi) {
    const uint32_t blk = uniq_blks[bi];
    float pre_out[128] = {};
    for (uint32_t lo = 0u; lo < 8u; ++lo) {
      const uint32_t ot = blk * 8u + lo;
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const uint32_t prow = (lane & 3u) * 2u;
        for (uint32_t it = 0u; it < it_total; ++it) {
          const uint32_t* wp = tr_u32 + (static_cast<size_t>(it) * ot_total + ot) * 48u;
          const uint32_t sb = it * 16u + prow;
          trellis::stq_accum_1tile_lane<96u>(wp, lane, x_prep[sb], x_prep[sb + 1u], x_prep[sb + 8u],
                                             x_prep[sb + 9u], a0, a1, a2, a3);
        }
        const uint32_t pcol = lane >> 2u;
        pre_out[lo * 16u + pcol] += (a0 + a1) * 4096.0f;
        pre_out[lo * 16u + pcol + 8u] += (a2 + a3) * 4096.0f;
      }
    }
    float lg[128];
    trellis::stq_h128_cpu_sim(pre_out, lg);
    for (uint32_t o = 0u; o < 128u; ++o) {
      const uint32_t row = blk * 128u + o;
      const float val = lg[o] * trellis::f16_u16_to_f32_host(svh_f16[row]);
      blk_logits[bi * 128u + o] = val;
      if (std::isfinite(val) && (!has_fin || val > best_v || (val == best_v && row < best_r))) {
        best_v = val;
        best_r = row;
        has_fin = true;
      }
    }
  }

  float z = 0.0f;
  if (has_fin) {
    for (float val : blk_logits) {
      if (std::isfinite(val)) z += std::exp(val - best_v);
    }
  }
  DraftResultCpu res;
  res.token = has_fin ? best_r : 0u;
  res.p_hat = (has_fin && z > 0.0f) ? (1.0f / z) : 0.0f;
  res.n_blks = static_cast<uint32_t>(uniq_blks.size());
  res.best_logit = best_v;
  res.rescored_blks = std::move(uniq_blks);
  return res;
}

}  // namespace frt1
