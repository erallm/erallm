// 0-GPU Pure CPU Parity Test Suite for FRT1-g128 Draft `lm_head` + Exact Top-128 K6 Block Rescore.
// Covers: Metal sequential 32-nibble cancellation, Metal f2h overflow/subnormal round-trip in S1v2,
// legacy S1v1 rejection, component-wise O_NOFOLLOW parent dirfd walk (symlinked dir & non-dangling
// leaf symlink), pre-allocation 32 MiB budget guard, >128-block parity + negative control, and m6 dirs.
#pragma once

// clang-format off
#include "frt1_draft_core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
// clang-format on

#if !defined(_WIN32)
// clang-format off
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
// clang-format on
#endif

namespace frt1_test {

struct Rng64 {
  uint64_t s;
  explicit Rng64(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
  }
  uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
  float next_f32(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

struct ExclusiveAuditDir {
  std::string dir;
  std::vector<std::string> files;
  std::vector<std::string> subdirs;

  bool create(const char* prefix) {
#if !defined(_WIN32)
    static std::atomic<uint64_t> s_seq{0u};
    const std::string base = "target/ref_audit";
    (void)::mkdir("target", 0755);
    (void)::mkdir(base.c_str(), 0755);
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    for (int attempt = 0; attempt < 64; ++attempt) {
      const uint64_t n = s_seq.fetch_add(1u, std::memory_order_relaxed);
      const std::string cand =
          base + "/" + prefix + "_" + std::to_string(pid) + "_" + std::to_string(n);
      if (::mkdir(cand.c_str(), 0755) == 0) {
        dir = cand;
        return true;
      }
      if (errno != EEXIST) return false;
    }
#endif
    return false;
  }

  std::string track_file(const std::string& name) {
    const std::string p = dir + "/" + name;
    files.push_back(p);
    return p;
  }

  std::string track_subdir(const std::string& name) {
    const std::string p = dir + "/" + name;
    subdirs.push_back(p);
    return p;
  }

  size_t count_entries() const {
#if !defined(_WIN32)
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0u;
    size_t n = 0u;
    while (struct dirent* e = ::readdir(d)) {
      if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0) ++n;
    }
    ::closedir(d);
    return n;
#else
    return 0u;
#endif
  }

  ~ExclusiveAuditDir() {
#if !defined(_WIN32)
    for (const auto& f : files) (void)std::remove(f.c_str());
    for (auto it = subdirs.rbegin(); it != subdirs.rend(); ++it) (void)::rmdir(it->c_str());
    if (!dir.empty()) (void)::rmdir(dir.c_str());
#endif
  }
};

// Exact full-vocab trellis-w15 K6 matvec `y[v] = (W_k6^T @ x)[v]` using the exact lane decoder.
inline void full_k6_matvec_cpu(const float* x, const uint32_t* tr_u32, const uint16_t* suh_f16,
                               const uint16_t* svh_f16, uint32_t d, uint32_t v,
                               std::vector<float>& out_logits) {
  const uint32_t g128 = d >> 7u;
  const uint32_t it_total = d >> 4u;
  const uint32_t ot_total = v >> 4u;
  const uint32_t nblks = v >> 7u;
  std::vector<float> x_prep(d);
  for (uint32_t g = 0u; g < g128; ++g) {
    float tmp[128];
    for (uint32_t j = 0u; j < 128u; ++j) {
      tmp[j] = x[g * 128u + j] * trellis::f16_u16_to_f32_host(suh_f16[g * 128u + j]);
    }
    trellis::stq_h128_cpu_sim(tmp, x_prep.data() + g * 128u);
  }
  out_logits.assign(v, 0.0f);
  for (uint32_t blk = 0u; blk < nblks; ++blk) {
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
      out_logits[row] = lg[o] * trellis::f16_u16_to_f32_host(svh_f16[row]);
    }
  }
}

inline bool test_m3_metal_fp_cancellation_order() {
  // M3: Put +2^24 in w.x nibble 0, +1.0 in w.y nibble 0, +1.0 in w.y nibble 1, -2^24 in w.z nibble 0.
  // Sequential 32-nibble Metal order: (((2^24 + 1.0) -> 2^24) + 1.0 -> 2^24) - 2^24 == 0.0f!
  // Reassociated 4x8 word-subtotal order: 2^24 + (1.0 + 1.0) + (-2^24) == 2.0f!
  float x_grp[128] = {};
  x_grp[0] = 16777216.0f;    // w.x nibble 0 (bit 0 = +1)
  x_grp[32] = 1.0f;          // w.y nibble 0 (bit 0 = +1)
  x_grp[36] = 1.0f;          // w.y nibble 1 (bit 4 = +1)
  x_grp[64] = -16777216.0f;  // w.z nibble 0 (bit 0 = +1)
  float lut[512];
  frt1::frt1_build_nibble_lut128(x_grp, lut);
  const uint32_t ww[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

  const float metal_seq = frt1::frt1_group_dot_metal_order(lut, ww);
  const float reasoc_4x8 = frt1::frt1_word_accum(0.0f, lut, ww[0]) +
                           frt1::frt1_word_accum(0.0f, lut + 128u, ww[1]) +
                           frt1::frt1_word_accum(0.0f, lut + 256u, ww[2]) +
                           frt1::frt1_word_accum(0.0f, lut + 384u, ww[3]);
  return (metal_seq == 0.0f) && (reasoc_4x8 == 2.0f);
}

inline bool test_m3_m4_m1_metal_f2h_stale_r1_symlink_fifo_and_mkdir(ExclusiveAuditDir& audit) {
  // M2/M3: Pin ALL exact bit patterns of literal Metal `crates/erallm-metal/src/q38c/frt.rs::f2h`.
  auto f32_from_bits = [](uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  };
  if (frt1::metal_f2h(65504.0f) != 0x7BFFu) return false;
  if (frt1::metal_f2h(65520.0f) != 0x7C00u) return false;
  if (frt1::metal_f2h(131072.0f) != 0x8000u) return false;
  if (frt1::metal_f2h(131200.0f) != 0x8001u) return false;
  if (frt1::metal_f2h(std::numeric_limits<float>::infinity()) != 0x3C00u) return false;
  if (frt1::metal_f2h(f32_from_bits(0x7FC00000u)) != 0x3E00u) return false;
  if (frt1::metal_f2h(std::ldexp(1.0f, -15)) != 0x0000u) return false;
  if (frt1::metal_f2h(-std::ldexp(1.0f, -15)) != 0x8000u) return false;
  if (frt1::metal_f2h(std::ldexp(1.0f, -14)) != 0x0400u) return false;
  if (frt1::metal_f2h(1.0f) != 0x3C00u) return false;
  if (frt1::metal_f2h(1.0f + std::ldexp(1.0f, -11)) != 0x3C00u) return false;
  if (frt1::metal_f2h(1.0f + std::ldexp(3.0f, -11)) != 0x3C02u) return false;

  // m3: Per-worker scratch strictly exceeding 32 MiB must be rejected BEFORE allocating outputs.
  {
    std::vector<uint32_t> p4_bad;
    std::vector<uint16_t> sc_bad;
    bool threw = false;
    try {
      frt1::build_stq_frt1_cpu_parallel(nullptr, nullptr, nullptr, 131072u, 128u, p4_bad, sc_bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw || !p4_bad.empty() || !sc_bad.empty()) return false;
  }

  // M2 + m1: Byte-level S1v2 cache test in a missing nested parent dir (`nested/sub/subnormal_s1v2.bin`).
#if !defined(_WIN32)
  constexpr uint32_t D = 128u, V = 128u;
  Rng64 srng(0x4D3456789ABCDEF0ULL);
  std::vector<uint32_t> tr((D >> 4u) * (V >> 4u) * 48u);
  for (auto& w : tr) w = srng.next_u32();
  std::vector<uint16_t> suh(D, trellis::f32_to_f16_u16_host(1.0f));
  std::vector<uint16_t> svh(V, trellis::f32_to_f16_u16_host(std::ldexp(1.0f, -16)));
  (void)audit.track_subdir("nested");
  (void)audit.track_subdir("nested/sub");
  const std::string p = audit.track_file("nested/sub/subnormal_s1v2.bin");
  std::vector<uint32_t> p4;
  std::vector<uint16_t> sc;
  bool hit = true;
  frt1::load_or_build_stq_frt1(p, reinterpret_cast<const uint8_t*>(tr.data()), tr.size() * 2u,
                               suh.data(), svh.data(), D, V, p4, sc, hit);
  if (hit) return false;

  std::vector<float> w_dec(static_cast<size_t>(D) * V, 0.0f);
  frt1::decode_stq_k6_block_f32(reinterpret_cast<const uint8_t*>(tr.data()), suh.data(), svh.data(),
                                D, V, 0u, w_dec.data());
  const auto sg = frt1::sign128();
  size_t ieee_subnorm_cnt = 0u;
  for (uint32_t o = 0u; o < V; ++o) {
    float b[128];
    for (uint32_t j = 0u; j < 128u; ++j) b[j] = w_dec[static_cast<size_t>(j) * 128u + o] * sg[j];
    frt1::fwht128(b);
    float sa = 0.0f;
    for (uint32_t j = 0u; j < 128u; ++j) sa += std::fabs(b[j]);
    const uint16_t ieee_h = trellis::f32_to_f16_u16_host(sa * (1.0f / 128.0f));
    if (ieee_h > 0u && ieee_h < 0x0400u) ++ieee_subnorm_cnt;
  }
  if (ieee_subnorm_cnt < V / 2u) return false;

  const size_t np = static_cast<size_t>(D >> 7u) * V * 16u;
  const size_t ns = static_cast<size_t>(D >> 7u) * V * 2u;
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs.is_open()) return false;
  std::vector<uint8_t> raw(frt1::CACHE_HEADER_BYTES + np + ns);
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size())))
    return false;
  ifs.close();
  if (std::memcmp(raw.data(), "S1v2", 4) != 0) return false;
  size_t zero_flushed = 0u;
  for (size_t i = 0u; i < V; ++i) {
    uint16_t disk_h = 0u;
    std::memcpy(&disk_h, raw.data() + frt1::CACHE_HEADER_BYTES + np + i * 2u, 2u);
    if (disk_h != sc[i]) return false;
    if (disk_h == 0x0000u) ++zero_flushed;
  }
  if (zero_flushed < ieee_subnorm_cnt) return false;

  // M2(a): Legacy "S1v1" file at target path MUST be rejected and overwritten with "S1v2".
  {
    const std::string r1_path = audit.track_file("legacy_s1v1.bin");
    std::vector<uint8_t> legacy = raw;
    std::memcpy(legacy.data(), "S1v1", 4);
    const uint16_t subnorm_u16 = 0x0200u;
    std::memcpy(legacy.data() + frt1::CACHE_HEADER_BYTES + np, &subnorm_u16, sizeof(subnorm_u16));
    std::ofstream ofs(r1_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(legacy.data()),
              static_cast<std::streamsize>(legacy.size()));
    ofs.close();

    std::vector<uint32_t> p4_r;
    std::vector<uint16_t> sc_r;
    bool r1_hit = true;
    frt1::load_or_build_stq_frt1(r1_path, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_r, sc_r, r1_hit);
    if (r1_hit || sc_r[0] != 0x0000u) return false;

    char on_disk_magic[4] = {};
    std::ifstream chk(r1_path, std::ios::binary);
    if (!chk.read(on_disk_magic, 4) || std::memcmp(on_disk_magic, "S1v2", 4) != 0) return false;
    chk.close();

    bool clean_hit = false;
    frt1::load_or_build_stq_frt1(r1_path, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_r, sc_r,
                                 clean_hit);
    if (!clean_hit || sc_r[0] != 0x0000u) return false;
  }

  // M2(b): Valid "S1v2" cache MUST round-trip metal_f2h overflow bit patterns (0x8000, 0x8001) & 0x0000!
  {
    const std::string rt_path = audit.track_file("s1v2_overflow_rt.bin");
    std::vector<uint8_t> ov_bytes = raw;
    const uint16_t ov0 = frt1::metal_f2h(131072.0f);  // 0x8000
    const uint16_t ov1 = frt1::metal_f2h(131200.0f);  // 0x8001 (broke R2 subnormal hack!)
    const uint16_t sub0 = frt1::metal_f2h(std::ldexp(1.0f, -15));  // 0x0000
    std::memcpy(ov_bytes.data() + frt1::CACHE_HEADER_BYTES + np + 0u, &ov0, 2u);
    std::memcpy(ov_bytes.data() + frt1::CACHE_HEADER_BYTES + np + 2u, &ov1, 2u);
    std::memcpy(ov_bytes.data() + frt1::CACHE_HEADER_BYTES + np + 4u, &sub0, 2u);
    std::ofstream ofs(rt_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(ov_bytes.data()),
              static_cast<std::streamsize>(ov_bytes.size()));
    ofs.close();

    std::vector<uint32_t> p4_rt;
    std::vector<uint16_t> sc_rt;
    bool rt_hit = false;
    frt1::load_or_build_stq_frt1(rt_path, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_rt, sc_rt,
                                 rt_hit);
    if (!rt_hit || sc_rt[0] != 0x8000u || sc_rt[1] != 0x8001u || sc_rt[2] != 0x0000u) return false;
  }

  // M1 + m1: Non-dangling leaf symlink, FIFO, symlinked intermediate dir (read & write), and ".." rejection.
  {
    auto verify_plain_s1v2_open = [](const std::string& target) -> bool {
      const int fd = ::open(target.c_str(), O_RDONLY);
      if (fd < 0) return false;
      char mag[4] = {};
      const ssize_t n = ::read(fd, mag, 4u);
      (void)::close(fd);
      return n == 4 && std::memcmp(mag, "S1v2", 4) == 0;
    };

    // m1: Relative symlink pointing to valid sibling `nested/sub/subnormal_s1v2.bin` (non-dangling!).
    const std::string sym_path = audit.track_file("sym_cache.bin");
    if (::symlink("nested/sub/subnormal_s1v2.bin", sym_path.c_str()) != 0) return false;
    if (!verify_plain_s1v2_open(sym_path)) return false;

    std::vector<uint32_t> p4_s;
    std::vector<uint16_t> sc_s;
    bool sym_hit = true;
    frt1::load_or_build_stq_frt1(sym_path, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_s, sc_s, sym_hit);
    struct stat st{};
    if (sym_hit || ::lstat(sym_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;

    const std::string fifo_path = audit.track_file("fifo_cache.bin");
    if (::mkfifo(fifo_path.c_str(), 0644) != 0) return false;
    bool fifo_hit = true;
    frt1::load_or_build_stq_frt1(fifo_path, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_s, sc_s,
                                 fifo_hit);
    if (fifo_hit || ::lstat(fifo_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;

    // M1: Symlinked intermediate directory must reject BOTH cache read AND cache write!
    const std::string real_dir = audit.track_subdir("real_dir");
    if (::mkdir(real_dir.c_str(), 0755) != 0) return false;
    const std::string real_cache = audit.track_file("real_dir/stq_lmh_frt1_v2.bin");
    bool real_hit = true;
    frt1::load_or_build_stq_frt1(real_cache, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_s, sc_s,
                                 real_hit);
    if (real_hit) return false;
    frt1::load_or_build_stq_frt1(real_cache, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_s, sc_s,
                                 real_hit);
    if (!real_hit) return false;

    const std::string sym_dir = audit.track_file("sym_dir");
    if (::symlink("real_dir", sym_dir.c_str()) != 0) return false;
    const std::string via_sym_read = sym_dir + "/stq_lmh_frt1_v2.bin";
    if (!verify_plain_s1v2_open(via_sym_read)) return false;

    bool sym_dir_read_hit = true;
    frt1::load_or_build_stq_frt1(via_sym_read, reinterpret_cast<const uint8_t*>(tr.data()),
                                 tr.size() * 2u, suh.data(), svh.data(), D, V, p4_s, sc_s,
                                 sym_dir_read_hit);
    if (sym_dir_read_hit) return false;

    bool sym_dir_write_hit = true;
    frt1::load_or_build_stq_frt1(sym_dir + "/blocked_write.bin",
                                 reinterpret_cast<const uint8_t*>(tr.data()), tr.size() * 2u,
                                 suh.data(), svh.data(), D, V, p4_s, sc_s, sym_dir_write_hit);
    if (sym_dir_write_hit || ::access((real_dir + "/blocked_write.bin").c_str(), F_OK) == 0)
      return false;

    // M1: ".." parent traversal segment must be rejected on both read & write
    // WITHOUT creating any leading absent directory component!
    bool dotdot_hit = true;
    frt1::load_or_build_stq_frt1(real_dir + "/../dotdot_blocked.bin",
                                 reinterpret_cast<const uint8_t*>(tr.data()), tr.size() * 2u,
                                 suh.data(), svh.data(), D, V, p4_s, sc_s, dotdot_hit);
    if (dotdot_hit || ::access((audit.dir + "/dotdot_blocked.bin").c_str(), F_OK) == 0)
      return false;
    const std::string absent_lead = audit.dir + "/new_absent";
    bool dotdot_absent_hit = true;
    frt1::load_or_build_stq_frt1(absent_lead + "/../dotdot_blocked2.bin",
                                 reinterpret_cast<const uint8_t*>(tr.data()), tr.size() * 2u,
                                 suh.data(), svh.data(), D, V, p4_s, sc_s, dotdot_absent_hit);
    if (dotdot_absent_hit || ::access(absent_lead.c_str(), F_OK) == 0 ||
        ::access((audit.dir + "/dotdot_blocked2.bin").c_str(), F_OK) == 0) {
      return false;
    }
  }
#else
  (void)audit;
#endif
  return true;
}

inline bool run_all_frt1_tests() {
  if (!test_m3_metal_fp_cancellation_order()) {
    std::fprintf(stderr, "M3 Metal FP cancellation order test failed\n");
    return false;
  }

  ExclusiveAuditDir audit;
#if !defined(_WIN32)
  if (!audit.create("frt1_cpu_test")) {
    std::fprintf(stderr, "m6 failed to create exclusive audit dir under target/ref_audit\n");
    return false;
  }
#endif
  if (!test_m3_m4_m1_metal_f2h_stale_r1_symlink_fifo_and_mkdir(audit)) {
    std::fprintf(stderr, "M1/M3/M4/m1/m3 FRT1 cache & metal_f2h tests failed\n");
    return false;
  }

  // M6: Strictly > 128 K6 blocks (`V = 16896` -> 132 blocks of 128 rows > DRAFT_MAX_BLKS = 128).
  constexpr uint32_t D = 256u;
  constexpr uint32_t V = 16896u;
  constexpr uint32_t NBLKS = V >> 7u;  // 132 > 128!
  static_assert(NBLKS > frt1::DRAFT_MAX_BLKS, "M6 requires > 128 K6 blocks");
  constexpr size_t TR_U32_LEN = static_cast<size_t>(D >> 4u) * (V >> 4u) * 48u;
  constexpr size_t TR_U16_LEN = TR_U32_LEN * 2u;

  Rng64 rng(0xF1271A2B3C4D5E6FULL);
  std::vector<uint32_t> tr_u32(TR_U32_LEN);
  for (auto& w : tr_u32) w = rng.next_u32();
  std::vector<uint16_t> suh(D), svh(V);
  for (auto& s : suh) s = trellis::f32_to_f16_u16_host(rng.next_f32(0.7f, 1.3f));
  for (auto& s : svh) s = trellis::f32_to_f16_u16_host(rng.next_f32(0.7f, 1.3f));

  // 1. chk_stq_lm exact FNV-1a parity & mutation sensitivity
  const uint16_t* tr_u16 = reinterpret_cast<const uint16_t*>(tr_u32.data());
  const uint64_t h0 = frt1::chk_stq_lm(tr_u16, TR_U16_LEN, suh.data(), D, svh.data(), V);
  uint64_t h_ref = 0xcbf29ce484222325ULL;
  for (size_t i = 0u; i < TR_U16_LEN; i += 9973u) h_ref = (h_ref ^ tr_u16[i]) * 0x100000001b3ULL;
  for (size_t i = 0u; i < D; ++i) h_ref = (h_ref ^ suh[i]) * 0x100000001b3ULL;
  for (size_t i = 0u; i < V; i += 97u) h_ref = (h_ref ^ svh[i]) * 0x100000001b3ULL;
  if (h0 != h_ref) return false;
  auto suh_mut = suh;
  suh_mut[13] ^= 1u;
  if (frt1::chk_stq_lm(tr_u16, TR_U16_LEN, suh_mut.data(), D, svh.data(), V) == h0) return false;

  // 2. sign128 + fwht128 involution/parity + score_to_bin edge cases
  const auto sg = frt1::sign128();
  int pos_cnt = 0;
  for (float v : sg) {
    if (v != 1.0f && v != -1.0f) return false;
    if (v > 0.0f) ++pos_cnt;
  }
  if (pos_cnt < 40 || pos_cnt > 88) return false;
  float v_orig[128], v_fwht[128], v_sim[128];
  for (uint32_t i = 0u; i < 128u; ++i) {
    v_orig[i] = rng.next_f32(-2.0f, 2.0f);
    v_fwht[i] = v_orig[i];
  }
  frt1::fwht128(v_fwht);
  trellis::stq_h128_cpu_sim(v_orig, v_sim);
  for (uint32_t i = 0u; i < 128u; ++i) {
    if (std::fabs(v_fwht[i] - v_sim[i]) > 1e-5f) return false;
  }
  frt1::fwht128(v_fwht);
  for (uint32_t i = 0u; i < 128u; ++i) {
    if (std::fabs(v_fwht[i] - v_orig[i]) > 1e-5f) return false;
  }
  if (frt1::score_to_bin(std::numeric_limits<float>::quiet_NaN(), -1.0f, 100.0f) != 0u)
    return false;
  if (frt1::score_to_bin(std::numeric_limits<float>::infinity(), -1.0f, 100.0f) != 0u) return false;
  if (frt1::score_to_bin(5.0f, 0.0f, 0.0f) != 0u) return false;
  if (frt1::score_to_bin(100.0f, 0.0f, 100.0f) != 2047u) return false;

  // 3. Independent decoded W_full [D, V] cross-checked against exact lane K6 matvec
  std::vector<float> w_full(static_cast<size_t>(D) * V, 0.0f);
  std::vector<float> w_blk(static_cast<size_t>(D) * 128u, 0.0f);
  for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
    frt1::decode_stq_k6_block_f32(reinterpret_cast<const uint8_t*>(tr_u32.data()), suh.data(),
                                  svh.data() + blk * 128u, D, V, blk, w_blk.data());
    for (uint32_t i = 0u; i < D; ++i) {
      std::memcpy(w_full.data() + static_cast<size_t>(i) * V + blk * 128u,
                  w_blk.data() + static_cast<size_t>(i) * 128u, 128u * sizeof(float));
    }
  }
  std::vector<float> x_probe(D), y_k6;
  for (auto& xi : x_probe) xi = rng.next_f32(-1.0f, 1.0f);
  full_k6_matvec_cpu(x_probe.data(), tr_u32.data(), suh.data(), svh.data(), D, V, y_k6);
  for (uint32_t r = 0u; r < V; r += 7u) {
    double dot = 0.0;
    for (uint32_t i = 0u; i < D; ++i)
      dot += static_cast<double>(w_full[static_cast<size_t>(i) * V + r]) * x_probe[i];
    if (std::fabs(dot - static_cast<double>(y_k6[r])) > 5e-3) return false;
  }

  // 4. Parallel builder + B1 atomic S1v2 cache publish (zero leftover .tmp files on POSIX)
  std::vector<uint32_t> p4_a;
  std::vector<uint16_t> sc_a;
#if !defined(_WIN32)
  const std::string cache_path = audit.track_file("stq_lmh_frt1_v2.bin");
  std::vector<uint32_t> p4_b, p4_c;
  std::vector<uint16_t> sc_b, sc_c;
  bool hit_a = true, hit_b = false, hit_c = true;
  frt1::load_or_build_stq_frt1(cache_path, reinterpret_cast<const uint8_t*>(tr_u32.data()),
                               TR_U16_LEN, suh.data(), svh.data(), D, V, p4_a, sc_a, hit_a);
  if (hit_a) return false;
  frt1::load_or_build_stq_frt1(cache_path, reinterpret_cast<const uint8_t*>(tr_u32.data()),
                               TR_U16_LEN, suh.data(), svh.data(), D, V, p4_b, sc_b, hit_b);
  if (!hit_b || p4_a != p4_b || sc_a != sc_b) return false;
  frt1::load_or_build_stq_frt1(cache_path, reinterpret_cast<const uint8_t*>(tr_u32.data()),
                               TR_U16_LEN, suh_mut.data(), svh.data(), D, V, p4_c, sc_c, hit_c);
  // Top-level entries: nested/, legacy_s1v1.bin, s1v2_overflow_rt.bin, sym_cache.bin,
  // fifo_cache.bin, real_dir/, sym_dir, stq_lmh_frt1_v2.bin (0 .tmp, 0 dotdot_blocked.bin!)
  if (hit_c || audit.count_entries() != 8u) return false;
#else
  bool hit_a = true;
  frt1::load_or_build_stq_frt1("", reinterpret_cast<const uint8_t*>(tr_u32.data()), TR_U16_LEN,
                               suh.data(), svh.data(), D, V, p4_a, sc_a, hit_a);
  if (hit_a) return false;
#endif

  // 5. M6 non-vacuous >128-block parity + m4 full 132-block bitmap coverage + M5 canonical blocks + neg control
  constexpr uint32_t N_QUERIES = 200u;
  uint32_t exact_argmax_hits = 0u, coarse_top4_hits = 0u;
  uint32_t neg_argmax_hits = 0u, neg_coarse_top4_hits = 0u;
  std::array<uint8_t, NBLKS> covered_blks{};
  const std::vector<uint16_t> sc_zero(sc_a.size(), 0u);  // Constant-0 negative control!
  std::vector<float> qx(D), luts(static_cast<size_t>(D >> 7u) * 512u);
  std::vector<double> indep_logits(V, 0.0);

  for (uint32_t q = 0u; q < N_QUERIES; ++q) {
    // m4: Queries 0..131 cover every single block 0..131 exactly once!
    const uint32_t target_tok =
        (q < NBLKS) ? (q * 128u + ((q * 29u + 7u) & 127u)) : (((q * 83u) + 17u) % V);
    double norm2 = 0.0;
    for (uint32_t i = 0u; i < D; ++i) {
      const float wi = w_full[static_cast<size_t>(i) * V + target_tok];
      norm2 += static_cast<double>(wi) * wi;
    }
    const float inv_n = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 1.0f;
    for (uint32_t i = 0u; i < D; ++i) {
      qx[i] = 2.5f * w_full[static_cast<size_t>(i) * V + target_tok] * inv_n +
              rng.next_f32(-0.15f, 0.15f);
    }

    // Independent FP64 full-vocab matvec reference
    uint32_t ref_tok = 0u;
    double ref_max = -std::numeric_limits<double>::infinity();
    for (uint32_t r = 0u; r < V; ++r) {
      double dot = 0.0;
      for (uint32_t i = 0u; i < D; ++i)
        dot += static_cast<double>(w_full[static_cast<size_t>(i) * V + r]) * qx[i];
      indep_logits[r] = dot;
      if (dot > ref_max) {
        ref_max = dot;
        ref_tok = r;
      }
    }
    covered_blks[ref_tok >> 7u] = 1u;

    // Direct 1-bit FRT1 coarse scan rank with strict ascending-row tie penalty
    for (uint32_t g = 0u; g < (D >> 7u); ++g) {
      float tmp[128];
      for (uint32_t j = 0u; j < 128u; ++j) tmp[j] = qx[g * 128u + j] * sg[j];
      frt1::fwht128(tmp);
      frt1::frt1_build_nibble_lut128(tmp, luts.data() + static_cast<size_t>(g) * 512u);
    }
    std::vector<float> cscores(V, 0.0f);
    for (uint32_t r = 0u; r < V; ++r) {
      float acc = 0.0f;
      for (uint32_t g = 0u; g < (D >> 7u); ++g) {
        const size_t idx = static_cast<size_t>(g) * V + r;
        const float sc = trellis::f16_u16_to_f32_host(sc_a[idx]);
        const float dot = frt1::frt1_group_dot_metal_order(
            luts.data() + static_cast<size_t>(g) * 512u, p4_a.data() + idx * 4u);
        acc = std::fma(sc, dot, acc);
      }
      cscores[r] = acc;
    }
    uint32_t higher = 0u;
    for (uint32_t r = 0u; r < V; ++r) {
      if (cscores[r] > cscores[ref_tok] || (cscores[r] == cscores[ref_tok] && r < ref_tok))
        ++higher;
    }
    if (higher < 4u) ++coarse_top4_hits;
    if (ref_tok < 4u) ++neg_coarse_top4_hits;  // Constant-0 score gives exact rank == ref_tok!

    const frt1::DraftResultCpu res = frt1::frt1_draft_cpu_ref(
        qx.data(), p4_a.data(), sc_a.data(), tr_u32.data(), suh.data(), svh.data(), D, V);
    // Must genuinely prune blocks (<= 128 < 132) and keep strictly ascending canonical order (M5)!
    if (res.n_blks == 0u || res.n_blks > frt1::DRAFT_MAX_BLKS || res.n_blks >= NBLKS) return false;
    if (res.rescored_blks.size() != res.n_blks) return false;
    for (size_t i = 1u; i < res.rescored_blks.size(); ++i) {
      if (!(res.rescored_blks[i - 1u] < res.rescored_blks[i])) return false;
    }
    if (res.token == ref_tok) ++exact_argmax_hits;

    // Independent FP64 verification of best_logit and p_hat over selected blocks
    if (std::fabs(static_cast<double>(res.best_logit) - indep_logits[res.token]) > 5e-3)
      return false;
    if (!(res.p_hat > 0.0f && res.p_hat <= 1.0f)) return false;
    double z_indep = 0.0;
    for (uint32_t blk : res.rescored_blks) {
      for (uint32_t o = 0u; o < 128u; ++o) {
        z_indep += std::exp(indep_logits[blk * 128u + o] - static_cast<double>(res.best_logit));
      }
    }
    const double p_indep = (z_indep > 0.0) ? (1.0 / z_indep) : 0.0;
    if (std::fabs(static_cast<double>(res.p_hat) - p_indep) > 2e-3) return false;

    // Negative control with constant-0 coarse scan (only block 0 selected via ascending tie-break!)
    const frt1::DraftResultCpu neg = frt1::frt1_draft_cpu_ref(
        qx.data(), p4_a.data(), sc_zero.data(), tr_u32.data(), suh.data(), svh.data(), D, V);
    if (neg.n_blks != 1u || neg.rescored_blks[0] != 0u) return false;
    if (neg.token == ref_tok) ++neg_argmax_hits;
  }

  uint32_t n_covered = 0u;
  for (uint8_t c : covered_blks) n_covered += c;
  if (n_covered != NBLKS) {
    std::fprintf(stderr, "m4 incomplete block coverage: %u / %u\n", n_covered, NBLKS);
    return false;
  }
  if (coarse_top4_hits < 199u || exact_argmax_hits < 199u) {
    std::fprintf(stderr, "M6 FRT1-g128 132-block parity too low: coarse_top4=%u/%u argmax=%u/%u\n",
                 coarse_top4_hits, N_QUERIES, exact_argmax_hits, N_QUERIES);
    return false;
  }
  if (neg_coarse_top4_hits >= 10u || neg_argmax_hits >= 10u) {
    std::fprintf(stderr, "M6 negative control unexpectedly passed: coarse_top4=%u argmax=%u\n",
                 neg_coarse_top4_hits, neg_argmax_hits);
    return false;
  }
  return true;
}

}  // namespace frt1_test
