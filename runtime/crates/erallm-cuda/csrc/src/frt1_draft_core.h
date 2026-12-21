// Pure C++17 / CUDA shared FRT1-g128 Draft `lm_head` core (bit-exact with Metal `lmf1/`).
// Provides:
//   - `chk_stq_lm` / `chk_stq_lm_bytes`: FNV-1a checksum for `stq_lmh_frt1_v2.bin` ("S1v2" 24-byte header)
//   - `metal_f2h`: bit-exact Metal `frt::f2h` (flushes subnormals e <= 0 to signed zero)
//   - `frt1_word_accum` / `frt1_group_dot_metal_order`: exact Metal 32-nibble sequential FP32 sum
//   - `build_stq_frt1_cpu_parallel`: memory-bounded, exception-safe RAII parallel CPU builder
//   - `load_or_build_stq_frt1`: verified cache loader + atomic sibling temp publish (`O_EXCL` + rename)
//   - `frt1_draft_cpu_ref`: deterministic 0-GPU CPU reference matching the CUDA kernels canonically
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
// clang-format on

#if !defined(_WIN32)
// clang-format off
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
// clang-format on
#endif

namespace frt1 {

static constexpr uint32_t DRAFT_TOPK = 128u;
static constexpr uint32_t DRAFT_MAX_BLKS = 128u;
static constexpr uint32_t HIST_BINS = 2048u;
static constexpr uint32_t MAX_SUPPORTED_VOCAB = 1048576u;  // 256 u32 bitset words * 32 * 128
static constexpr size_t CACHE_HEADER_BYTES = 24u;
static constexpr char CACHE_MAGIC[4] = {'S', '1', 'v', '2'};
static constexpr size_t MAX_BUILDER_SCRATCH_BYTES = 32u * 1024u * 1024u;

TRELLIS_HD uint32_t score_to_bin(float sc, float gmin, float inv) {
#if defined(__CUDA_ARCH__)
  if (!isfinite(sc) || inv <= 0.0f) return 0u;
#else
  if (!std::isfinite(sc) || inv <= 0.0f) return 0u;
#endif
  const float scaled = (sc - gmin) * inv;
  if (!(scaled > 0.0f)) return 0u;
  if (scaled >= 2047.0f) return 2047u;
  return static_cast<uint32_t>(static_cast<int>(scaled));
}

// Exact sequential 8-nibble FP32 accumulator matching Metal `msl.rs::k_frt1_scan` (`d += t[...]`).
TRELLIS_HD float frt1_word_accum(float d, const float* t, uint32_t w) {
  d += t[w & 15u];
  d += t[16u + ((w >> 4u) & 15u)];
  d += t[32u + ((w >> 8u) & 15u)];
  d += t[48u + ((w >> 12u) & 15u)];
  d += t[64u + ((w >> 16u) & 15u)];
  d += t[80u + ((w >> 20u) & 15u)];
  d += t[96u + ((w >> 24u) & 15u)];
  d += t[112u + (w >> 28u)];
  return d;
}

// Build 512-entry FP32 4-bit nibble LUT for one 128-dim Hadamard group (exact Metal `k_frt1_scan`).
inline void frt1_build_nibble_lut128(const float x_grp[128], float lut[512]) noexcept {
  for (uint32_t g4 = 0u; g4 < 32u; ++g4) {
    const float* xp = x_grp + g4 * 4u;
    const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    for (uint32_t m = 0u; m < 16u; ++m) {
      lut[g4 * 16u + m] = (((m & 1u) ? x0 : -x0) + ((m & 2u) ? x1 : -x1)) +
                          (((m & 4u) ? x2 : -x2) + ((m & 8u) ? x3 : -x3));
    }
  }
}

// Exact 32-nibble sequential FP32 dot product matching Metal `k_frt1_scan` bit-for-bit.
inline float frt1_group_dot_metal_order(const float lut[512], const uint32_t ww[4]) noexcept {
  float d = 0.0f;
  d = frt1_word_accum(d, lut, ww[0]);
  d = frt1_word_accum(d, lut + 128u, ww[1]);
  d = frt1_word_accum(d, lut + 256u, ww[2]);
  d = frt1_word_accum(d, lut + 384u, ww[3]);
  return d;
}

// Literal bit-exact port of Metal `crates/erallm-metal/src/q38c/frt.rs::f2h` (M3).
inline uint16_t metal_f2h(float v) noexcept {
  uint32_t b = 0u;
  std::memcpy(&b, &v, sizeof(uint32_t));
  const uint16_t s = static_cast<uint16_t>((b >> 16u) & 0x8000u);
  const int32_t e = static_cast<int32_t>((b >> 23u) & 0xFFu) - 127 + 15;
  const uint32_t m = b & 0x7FFFFFu;
  if (e <= 0) {
    return s;
  }
  uint32_t h = (static_cast<uint32_t>(e) << 10u) | (m >> 13u);
  const uint32_t r = m & 0x1FFFu;
  if (r > 0x1000u || (r == 0x1000u && (h & 1u) == 1u)) {
    h += 1u;
  }
  return static_cast<uint16_t>(s | static_cast<uint16_t>(h));
}

// Exact FNV-1a checksum matching `crates/erallm-metal/src/q38c/lmf1/stq_head.rs::chk_stq_lm`.
inline uint64_t chk_stq_lm_bytes(const uint8_t* tr_bytes, size_t tr_u16_len, const uint16_t* suh,
                                 size_t d, const uint16_t* svh, size_t v) noexcept {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0u; i < tr_u16_len; i += 9973u) {
    uint16_t w = 0u;
    std::memcpy(&w, tr_bytes + i * sizeof(uint16_t), sizeof(uint16_t));
    h = (h ^ static_cast<uint64_t>(w)) * 0x100000001b3ULL;
  }
  for (size_t i = 0u; i < d; ++i) {
    h = (h ^ static_cast<uint64_t>(suh[i])) * 0x100000001b3ULL;
  }
  for (size_t i = 0u; i < v; i += 97u) {
    h = (h ^ static_cast<uint64_t>(svh[i])) * 0x100000001b3ULL;
  }
  return h;
}

inline uint64_t chk_stq_lm(const uint16_t* tr, size_t tr_u16_len, const uint16_t* suh, size_t d,
                           const uint16_t* svh, size_t v) noexcept {
  return chk_stq_lm_bytes(reinterpret_cast<const uint8_t*>(tr), tr_u16_len, suh, d, svh, v);
}

// Deterministic Rademacher signs matching `crates/erallm-metal/src/q38c/lmf1/frt1.rs::sign128`.
inline std::array<float, 128> sign128() noexcept {
  std::array<float, 128> out{};
  uint64_t z = 0x9E3779B97F4A7C15ULL;
  for (size_t i = 0u; i < 128u; ++i) {
    z += 0x9E3779B97F4A7C15ULL;
    uint64_t x = z;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    out[i] = (((x ^ (x >> 31u)) & 1ULL) == 1ULL) ? 1.0f : -1.0f;
  }
  return out;
}

// In-place normalized 128-point Walsh-Hadamard transform (`H_128 / sqrt(128)`).
inline void fwht128(float v[128]) noexcept {
  for (uint32_t h = 1u; h < 128u; h <<= 1u) {
    for (uint32_t i = 0u; i < 128u; i += (h << 1u)) {
      for (uint32_t j = i; j < i + h; ++j) {
        const float a = v[j];
        const float b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  for (uint32_t i = 0u; i < 128u; ++i) {
    v[i] *= trellis::INV_SQRT128;
  }
}

// Exact CPU decode of one 128-output-column block (`blk in 0..v/128`) of a trellis-w15 rate-96
// matrix `W [d, 128]` in f32, matching Metal `stq::dense_decode_f32` bit-for-bit.
inline void decode_stq_k6_block_f32(const uint8_t* tr_bytes, const uint16_t* suh_f16,
                                    const uint16_t* svh_blk_f16, uint32_t d, uint32_t v,
                                    uint32_t blk, float* out_w_d_x_128) noexcept {
  const uint32_t it_total = d >> 4u;
  const uint32_t ot_total = v >> 4u;
  constexpr uint32_t W_U32 = 48u;  // rate_n == 96 -> 48 uint32 words per 16x16 tile
  constexpr size_t TILE_BYTES = static_cast<size_t>(W_U32) * sizeof(uint32_t);
  uint32_t tile[W_U32];

  for (uint32_t it = 0u; it < it_total; ++it) {
    for (uint32_t lo = 0u; lo < 8u; ++lo) {
      const uint32_t ot = blk * 8u + lo;
      const uint8_t* src = tr_bytes + (static_cast<size_t>(it) * ot_total + ot) * TILE_BYTES;
      std::memcpy(tile, src, TILE_BYTES);
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const trellis::U32Pair bits = trellis::stq_lane_read<96u>(tile, lane);
        const trellis::F32x2 w01 = trellis::stq_decode2_unscaled_f32<96u>(
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 0u)>(bits),
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 1u)>(bits));
        const trellis::F32x2 w23 = trellis::stq_decode2_unscaled_f32<96u>(
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 2u)>(bits),
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 3u)>(bits));
        const trellis::F32x2 w45 = trellis::stq_decode2_unscaled_f32<96u>(
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 4u)>(bits),
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 5u)>(bits));
        const trellis::F32x2 w67 = trellis::stq_decode2_unscaled_f32<96u>(
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 6u)>(bits),
            trellis::stq_word_at<trellis::stq_lane_sh(96u, 7u)>(bits));
        auto r16 = [](float val) {
          return trellis::f16_u16_to_f32_host(trellis::f32_to_f16_u16_host(val * 4096.0f));
        };
        const uint32_t r0 = it * 16u + (lane & 3u) * 2u;
        const uint32_t c0 = lo * 16u + (lane >> 2u);
        out_w_d_x_128[static_cast<size_t>(r0) * 128u + c0] = r16(w01.x);
        out_w_d_x_128[static_cast<size_t>(r0 + 1u) * 128u + c0] = r16(w01.y);
        out_w_d_x_128[static_cast<size_t>(r0 + 8u) * 128u + c0] = r16(w23.x);
        out_w_d_x_128[static_cast<size_t>(r0 + 9u) * 128u + c0] = r16(w23.y);
        out_w_d_x_128[static_cast<size_t>(r0) * 128u + c0 + 8u] = r16(w45.x);
        out_w_d_x_128[static_cast<size_t>(r0 + 1u) * 128u + c0 + 8u] = r16(w45.y);
        out_w_d_x_128[static_cast<size_t>(r0 + 8u) * 128u + c0 + 8u] = r16(w67.x);
        out_w_d_x_128[static_cast<size_t>(r0 + 9u) * 128u + c0 + 8u] = r16(w67.y);
      }
    }
  }

  const uint32_t g128 = d >> 7u;
  float col[128];
  for (uint32_t bi = 0u; bi < g128; ++bi) {
    const uint32_t r0 = bi * 128u;
    for (uint32_t o = 0u; o < 128u; ++o) {
      for (uint32_t k = 0u; k < 128u; ++k)
        col[k] = out_w_d_x_128[static_cast<size_t>(r0 + k) * 128u + o];
      fwht128(col);
      for (uint32_t k = 0u; k < 128u; ++k)
        out_w_d_x_128[static_cast<size_t>(r0 + k) * 128u + o] = col[k];
    }
  }
  float sv[128];
  for (uint32_t o = 0u; o < 128u; ++o) sv[o] = trellis::f16_u16_to_f32_host(svh_blk_f16[o]);
  for (uint32_t i = 0u; i < d; ++i) {
    const float su = trellis::f16_u16_to_f32_host(suh_f16[i]);
    float* row = out_w_d_x_128 + static_cast<size_t>(i) * 128u;
    for (uint32_t o = 0u; o < 128u; ++o) row[o] *= su;
    fwht128(row);
    for (uint32_t o = 0u; o < 128u; ++o) row[o] *= sv[o];
  }
}

namespace detail {

struct ThreadJoinGuard {
  std::vector<std::thread> pool;
  ~ThreadJoinGuard() noexcept {
    for (auto& th : pool) {
      if (th.joinable()) th.join();
    }
  }
};

struct FdGuard {
  int fd = -1;
  explicit FdGuard(int f = -1) noexcept : fd(f) {}
  ~FdGuard() noexcept {
#if !defined(_WIN32)
    if (fd >= 0) (void)::close(fd);
#endif
  }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  int release() noexcept {
    const int out = fd;
    fd = -1;
    return out;
  }
};

inline bool split_parent_leaf(const std::string& path, std::string& parent, std::string& leaf) {
  if (path.empty() || path.find('\0') != std::string::npos || path.back() == '/') return false;
  const size_t pos = path.rfind('/');
  if (pos == std::string::npos) {
    parent = ".";
    leaf = path;
  } else if (pos == 0u) {
    parent = "/";
    leaf = path.substr(1u);
  } else {
    parent = path.substr(0u, pos);
    leaf = path.substr(pos + 1u);
  }
  return !leaf.empty() && leaf != "." && leaf != "..";
}

#if !defined(_WIN32)
inline int open_eintr(const char* p, int flags, mode_t mode = 0) noexcept {
  int fd;
  do {
    fd = ::open(p, flags, mode);
  } while (fd < 0 && errno == EINTR);
  return fd;
}
inline int openat_eintr(int dirfd, const char* name, int flags, mode_t mode = 0) noexcept {
  int fd;
  do {
    fd = ::openat(dirfd, name, flags, mode);
  } while (fd < 0 && errno == EINTR);
  return fd;
}
inline int fstat_eintr(int fd, struct stat* st) noexcept {
  int rc;
  do {
    rc = ::fstat(fd, st);
  } while (rc != 0 && errno == EINTR);
  return rc;
}
inline int fsync_eintr(int fd) noexcept {
  int rc;
  do {
    rc = ::fsync(fd);
  } while (rc != 0 && errno == EINTR);
  return rc;
}
inline bool read_eof_fd(int fd) noexcept {
  uint8_t extra = 0u;
  ssize_t n;
  do {
    n = ::read(fd, &extra, 1u);
  } while (n < 0 && errno == EINTR);
  return n == 0;
}
#endif

// M1: Component-wise `mkdirat` + `openat(O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)` parent walk;
// rejects ".." and never follows symlinked intermediate directories.
inline int open_parent_dirfd_nofollow(const std::string& parent, bool create_missing,
                                      int& out_errno) {
#if !defined(_WIN32)
  out_errno = 0;
  const bool abs = !parent.empty() && parent[0] == '/';
  for (size_t k = abs ? 1u : 0u; k < parent.size();) {
    const size_t sl = parent.find('/', k);
    const size_t en = (sl == std::string::npos) ? parent.size() : sl;
    if (en - k == 2u && parent[k] == '.' && parent[k + 1u] == '.') {
      out_errno = EINVAL;
      return -1;
    }
    k = (sl == std::string::npos) ? parent.size() : (sl + 1u);
  }
  FdGuard cur(open_eintr(abs ? "/" : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (cur.fd < 0) {
    out_errno = errno;
    return -1;
  }
  int step_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
#ifdef O_NOFOLLOW
  step_flags |= O_NOFOLLOW;
#endif
  size_t i = abs ? 1u : 0u;
  while (i < parent.size()) {
    const size_t slash = parent.find('/', i);
    const size_t end = (slash == std::string::npos) ? parent.size() : slash;
    if (end > i) {
      const std::string seg = parent.substr(i, end - i);
      if (seg != ".") {
        int nxt = openat_eintr(cur.fd, seg.c_str(), step_flags);
        if (nxt < 0 && errno == ENOENT && create_missing) {
          if (::mkdirat(cur.fd, seg.c_str(), 0755) != 0 && errno != EEXIST) {
            out_errno = errno;
            return -1;
          }
          nxt = openat_eintr(cur.fd, seg.c_str(), step_flags);
        }
        if (nxt < 0) {
          out_errno = errno;
          return -1;
        }
        (void)::close(cur.release());
        cur.fd = nxt;
      }
    }
    i = (slash == std::string::npos) ? parent.size() : (slash + 1u);
  }
  return cur.release();
#else
  (void)parent;
  (void)create_missing;
  out_errno = ENOSYS;
  return -1;
#endif
}

inline bool read_exact_fd(int fd, uint8_t* dst, size_t len) noexcept {
#if !defined(_WIN32)
  size_t off = 0u;
  while (off < len) {
    const ssize_t n = ::read(fd, dst + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
#else
  (void)fd;
  (void)dst;
  (void)len;
  return false;
#endif
}

inline bool write_all_fd(int fd, const uint8_t* data, size_t len, int& out_errno) noexcept {
#if !defined(_WIN32)
  size_t off = 0u;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      out_errno = errno;
      return false;
    }
    if (n == 0) {
      out_errno = EIO;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
#else
  (void)fd;
  (void)data;
  (void)len;
  out_errno = ENOSYS;
  return false;
#endif
}
#include "frt1_draft_core_part2.h"
