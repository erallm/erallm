// Wave 4 QSA v2 shared helpers (host + device): exact ordered score keys, `ERALLM_CUDA_QSA_V2` parser,
// prefill scratch sizing / dense-sparse partition, 16-query union tail masks, and the unbounded
// deterministic 4-pass 8-bit streaming radix top-M selector (block of 256 threads, ~1.1 KiB smem).
// The portable section compiles under plain C++17 so the CPU suite tests the production helpers directly.
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define QSA2_HD __host__ __device__ __forceinline__
#else
#define QSA2_HD inline
#endif

namespace q4qsa2 {

// Capacity of the baseline `s_keys[4096]` selectors; more pools always route to the unbounded selector.
constexpr uint32_t kLegacyPoolCap = 4096u;
// Tiled prefill score scratch cap in floats (4 MiB); grows to `max_pools` only when one row exceeds it.
constexpr uint64_t kPrefillScoreCapFloats = 1048576u;

// Total order on FP32 scores: NaN (any sign/payload) -> 0 < -inf (0x007FFFFF) < finite negatives
// < +-0.0f (0x80000000, -0.0f canonicalized to +0.0f) < finite positives < +inf (0xFF800000).
QSA2_HD uint32_t qsa_score_to_ordered_u32(float f) {
#if defined(__CUDA_ARCH__)
  uint32_t u = __float_as_uint(f);
#else
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
#endif
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Eligibility gate for default `ERALLM_CUDA_QSA_V2` (`Tri::Auto`) on SM80+: requires at least one
// reachable QSA layer (trunk full-attention layer or active MTP head) plus every kernel requirement that
// explicit `ERALLM_CUDA_QSA_V2=1` enforces at launch so Auto never probes or rejects unexpectedly.
inline bool qsa_v2_auto_eligible(bool has_qsa, bool qsa_mma, uint32_t hd, uint32_t nq, uint32_t nkv,
                                 uint32_t kpool, uint32_t budget) {
  return has_qsa && qsa_mma && hd == 256u && nq > 0u && nq <= 65535u && nkv > 0u &&
         (nq % nkv) == 0u && kpool > 0u && budget >= kpool;
}

// True when `n_pools` exceeds the baseline selector capacity (forces the unbounded path even when v2 is OFF).
QSA2_HD bool needs_unbounded_select(uint64_t n_pools) {
  return n_pools > static_cast<uint64_t>(kLegacyPoolCap);
}

// Floats needed by the tiled prefill scorer: 0 unless v2 is ON or `max_pools > 4096`; otherwise
// `max(max_pools, min(4 MiB, max_pools * max_seq))` so every prefill row of `n_pool <= max_pools` fits.
// With v2 ON it is also >= 2 * max_pools + 1 u32: the dead scratch then holds one 16-row block's pool union.
inline size_t prefill_scores_cap(bool qsa_v2, uint32_t max_pools, uint32_t max_seq) {
  if (!qsa_v2 && !needs_unbounded_select(max_pools)) return 0u;
  const uint64_t full = static_cast<uint64_t>(max_pools) * static_cast<uint64_t>(max_seq);
  const uint64_t capped = (full < kPrefillScoreCapFloats) ? full : kPrefillScoreCapFloats;
  const uint64_t cap = (capped > max_pools) ? capped : max_pools;
  const uint64_t union_min = qsa_v2 ? 2u * static_cast<uint64_t>(max_pools) + 1u : 0u;
  return static_cast<size_t>((cap > union_min) ? cap : union_min);
}

// Query rows per scorer tile `B_T = min(rows, cap / n_pool_max)`; 0 means the scratch cannot hold one row.
QSA2_HD uint32_t prefill_tile_rows(uint64_t cap, uint64_t n_pool_max, uint32_t rows) {
  if (n_pool_max == 0u) return rows;
  const uint64_t bt = cap / n_pool_max;
  if (bt == 0u) return 0u;
  return (bt < rows) ? static_cast<uint32_t>(bt) : rows;
}

// First prefill row `t` with `pos0 + t + 1 > budget` (clamped to T): rows [0, t) are pure dense causal,
// rows [t, T) are pure sparse (every one owns a full strictly-ascending `sel_pools[t, 0..top_m)` row).
QSA2_HD uint32_t prefill_first_sparse_row(uint32_t pos0, uint32_t T, uint32_t budget) {
  if (pos0 >= budget) return 0u;
  const uint32_t d = budget - pos0;
  return (d < T) ? d : T;
}

// Causal tail start of a query at absolute position `qpos`: `((qpos + 1) / kpool) * kpool`.
QSA2_HD uint32_t union_tail_lo(uint32_t qpos, uint32_t kpool) {
  return ((qpos + 1u) / kpool) * kpool;
}

// 16-query block tail mask: bit r set iff r < q_len and tail_lo(qbase + r) <= cell <= qbase + r.
QSA2_HD uint32_t union_tail_qmask(uint32_t cell, uint32_t qbase, uint32_t q_len, uint32_t kpool) {
  uint32_t m = 0u;
  for (uint32_t r = 0u; r < q_len; ++r) {
    const uint32_t qpos = qbase + r;
    if (cell <= qpos && cell >= union_tail_lo(qpos, kpool)) m |= (1u << r);
  }
  return m;
}

// Split-S partition bound `floor(total_n * sp / split_s)` with a 64-bit numerator (no wrap at 2^32).
QSA2_HD uint32_t qsa_split_bound(uint32_t total_n, uint32_t sp, uint32_t split_s) {
  return static_cast<uint32_t>((static_cast<uint64_t>(total_n) * sp) / split_s);
}

// ---- BF16 MMA prefill capability (portable core of `probe_qsa_bf16_mma`, CPU-tested with fake queries) ----
// Error codes are plain ints (0 = cudaSuccess) so the CPU suite needs no CUDA headers.
constexpr int kCudaErrorUnsupportedPtxVersion = 222;
#if defined(__CUDACC__)
static_assert(kCudaErrorUnsupportedPtxVersion == static_cast<int>(cudaErrorUnsupportedPtxVersion),
              "cuda enum");
#endif
// Per-device cached determination: 0 = unknown, 1 = supported, 2 = device < sm_80, 3 = kernel image < sm_80.
enum : int { kQsaMmaUnknown = 0, kQsaMmaSupported = 1, kQsaMmaNoDevice = 2, kQsaMmaNoImage = 3 };
constexpr const char* kQsaMmaQueryFailed = "CUDA capability query failed";

inline const char* qsa_mma_unsupported_reason(int code) {
  if (code == kQsaMmaNoDevice) return "CUDA device compute capability < sm_80";
  if (code == kQsaMmaNoImage) {
    return "QSA BF16 MMA kernel PTX or SASS < sm_80 (sm_75 build or sm_75 PTX JIT compiles "
           "mma.sync out)";
  }
  return nullptr;
}

// Returns 0 iff every query succeeded: `*out_supported` is the completed determination and `*out_reason`
// is nullptr when supported, else a non-null static string. Any failing query returns its raw error
// (whatever the value, including 222) uncached, with `*out_supported = false` and a non-null reason.
// `major < 8` completes (and caches) BEFORE `get_vers`, which can fail for an SM80-only image on sm_75.
// get_major(dev, &major) -> int; get_vers(kernel 0 = dense / 1 = union, &ptx, &bin) -> int.
template <typename GetMajorFn, typename GetVersFn>
inline int probe_qsa_bf16_mma_impl(int dev, std::atomic<int> (&cache)[64], GetMajorFn get_major,
                                   GetVersFn get_vers, bool* out_supported,
                                   const char** out_reason) {
  *out_supported = false;
  *out_reason = kQsaMmaQueryFailed;
  const bool cacheable = dev >= 0 && dev < 64;
  int code = cacheable ? cache[dev].load(std::memory_order_acquire) : kQsaMmaUnknown;
  if (code == kQsaMmaUnknown) {
    int major = 0;
    const int e_major = get_major(dev, &major);
    if (e_major != 0) return e_major;
    if (major < 8) {
      code = kQsaMmaNoDevice;
    } else {
      bool image_ok = true;
      for (int kernel = 0; kernel < 2; ++kernel) {
        int ptx = 0, bin = 0;
        const int e_vers = get_vers(kernel, &ptx, &bin);
        if (e_vers != 0) return e_vers;
        image_ok = image_ok && ptx >= 80 && bin >= 80;
      }
      code = image_ok ? kQsaMmaSupported : kQsaMmaNoImage;
    }
    if (cacheable) cache[dev].store(code, std::memory_order_release);
  }
  *out_supported = (code == kQsaMmaSupported);
  *out_reason = qsa_mma_unsupported_reason(code);
  return 0;
}

// Fail-fast verdict of `require_qsa_bf16_mma`: a query error passes through unchanged and is never
// reported as "unsupported" (`*out_log_reason` stays nullptr); a completed "unsupported" probe returns
// 222 with a non-null `*out_log_reason` for the stderr diagnostic.
inline int qsa_mma_require_verdict(int probe_err, bool supported, const char* reason,
                                   const char** out_log_reason) {
  *out_log_reason = nullptr;
  if (probe_err != 0) return probe_err;
  if (supported) return 0;
  *out_log_reason = (reason != nullptr) ? reason : "SM80+ required";
  return kCudaErrorUnsupportedPtxVersion;
}

// `ERALLM_CUDA_QSA_MMA` explicitly disabled ("0" / "false").
inline bool qsa_mma_env_disabled(const char* v) {
  return v != nullptr && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0);
}

// `launch_qsa_prefill_sdpa_bf16_v2` argument contract, checked before any CUDA call: shapes, non-null
// pointers, and 16-byte aligned Q / K / V (the kernels issue uint4 BF16 loads).
inline bool qsa_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
inline bool qsa_v2_prefill_args_ok(const void* q, const void* k, const void* v, const void* gate,
                                   const void* sel, const void* o, uint32_t T, uint32_t nq,
                                   uint32_t nkv, uint32_t kpool, uint32_t budget) {
  if (T == 0u || nq == 0u || nq > 65535u || nkv == 0u || (nq % nkv) != 0u || kpool == 0u ||
      budget < kpool) {
    return false;
  }
  if (q == nullptr || k == nullptr || v == nullptr || gate == nullptr || sel == nullptr ||
      o == nullptr)
    return false;
  return qsa_aligned16(q) && qsa_aligned16(k) && qsa_aligned16(v);
}

// QSA prefill position domain (every route, V2 or legacy, dense or sparse): every absolute position < pos0 + T must
// fit the engine's signed 32-bit positions (`max_seq`, int32_t `sel_pools`). Larger ends (e.g. T = 1,
// pos0 = 0xfffffffe) would wrap u32 position, tile-count and union-bitmap arithmetic, so they are rejected before
// the capability probe and before any launch.
constexpr uint64_t kQsaV2MaxPosEnd = 0x7FFFFFFFull;  // INT32_MAX
inline bool qsa_v2_prefill_pos_ok(uint32_t T, uint32_t pos0) {
  return static_cast<uint64_t>(pos0) + T <= kQsaV2MaxPosEnd;
}

// Overflow-checked size_t product: false (and *out untouched) iff a * b > SIZE_MAX.
inline bool qsa_checked_mul_sz(size_t a, size_t b, size_t* out) {
  if (b != 0u && a > SIZE_MAX / b) return false;
  *out = a * b;
  return true;
}

// Byte extent n0 * n1 * n2 * elem_bytes of a host-indexed buffer, overflow-checked at every step and bounded by
// PTRDIFF_MAX, so every element offset and every signed pointer difference inside the buffer is representable.
inline bool qsa_extent_ok(size_t n0, size_t n1, size_t n2, size_t elem_bytes) {
  size_t e = 0u;
  return qsa_checked_mul_sz(n0, n1, &e) && qsa_checked_mul_sz(e, n2, &e) &&
         qsa_checked_mul_sz(e, elem_bytes, &e) && e <= static_cast<size_t>(PTRDIFF_MAX);
}

// Entry check of the tiled selector `launch_qsa_prefill_select_pools_v2`, run before the all-dense and no-pool
// early exits and before any pointer arithmetic: shape, position domain, all four buffers non-null (its only
// caller invokes it with at least one sparse row and the V2 score scratch) and the byte extents the launcher
// indexes: Q `T * idx_nh * idx_hd` floats, K pools `((pos0 + T) / kpool) * idx_hd` floats and `sel_pools`
// `T * (budget / kpool)` int32s, each <= PTRDIFF_MAX bytes (e.g. T = 2^26 + 1, idx_nh = 2^31, idx_hd = 128 used to
// wrap the row-t0 Q offset to 0 modulo 2^64).
inline bool qsa_v2_select_pools_args_ok(const float* idx_q_rot, const float* idx_k_pool,
                                        const int32_t* sel_pools, const float* scores, uint32_t T,
                                        uint32_t pos0, uint32_t idx_nh, uint32_t idx_hd,
                                        uint32_t kpool, uint32_t budget) {
  if (T == 0u || idx_nh == 0u || idx_hd == 0u || idx_hd > 256u || kpool == 0u) return false;
  if (!qsa_v2_prefill_pos_ok(T, pos0)) return false;
  if (idx_q_rot == nullptr || idx_k_pool == nullptr || sel_pools == nullptr || scores == nullptr)
    return false;
  const size_t n_pool_max = static_cast<size_t>((static_cast<uint64_t>(pos0) + T) / kpool);
  return qsa_extent_ok(T, idx_nh, idx_hd, sizeof(float)) &&
         qsa_extent_ok(n_pool_max, idx_hd, 1u, sizeof(float)) &&
         qsa_extent_ok(T, budget / kpool, 1u, sizeof(int32_t));
}

// ---- `q4pre::launch_qsa_prefill_sdpa_bf16` routing (portable, CPU-tested) ----
// Both modes first reject pos0 + T > INT32_MAX (`qsa_v2_prefill_pos_ok`) with no probe / require request.
// qsa_v2 == false (baseline pre-Wave-4): hd == 256 with all five pointers 16B-aligned uses the dense
//   causal BF16 MMA kernel when every row is dense (no sel_pools or pos0 + T <= budget), T >= 16,
//   nq <= 65535, ERALLM_CUDA_QSA_MMA is not disabled and the probe reports SM80+ (probe query errors
//   propagate; "unsupported" keeps scalar); otherwise the exact scalar hd256 kernel (sparse rows; the
//   selector upstream switches to the unbounded radix select above 4096 pools); other hd / alignment
//   uses the generic scalar kernel.
// qsa_v2 == true (authoritative): ERALLM_CUDA_QSA_MMA=0, hd != 256, misaligned Q / K / V or
//   nq > 65535 is rejected (cudaErrorInvalidValue). A sparse suffix (pos0 + T > budget) always goes to
//   the v2 launcher (union MMA uses scalar gate/output loads, so naturally aligned gate/output passes);
//   an all-dense call still requires SM80+ BF16 MMA, then runs dense MMA for T >= 16 (scalar gate/output
//   loads) and below 16 runs the vectorized scalar hd256 kernel when gate/output are 16B aligned or the
//   generic scalar kernel otherwise.
enum class QsaPrefillKernel : uint8_t { kReject, kGeneric, kScalarHd256, kDenseMma, kV2Launcher };
struct QsaPrefillRoute {
  QsaPrefillKernel kernel;
  bool probe_mma;  // legacy: probe; query error propagates, unsupported downgrades to kScalarHd256
  bool require_mma;    // v2: require_qsa_bf16_mma fail-fast before launching
  const char* reject;  // non-null iff kernel == kReject
};

inline QsaPrefillRoute qsa_prefill_route(bool qsa_v2, bool mma_env_disabled, uint32_t hd,
                                         bool qkv_aligned16, bool gate_out_aligned16, bool has_sel,
                                         uint32_t T, uint32_t pos0, uint32_t budget, uint32_t nq) {
  if (!qsa_v2_prefill_pos_ok(T, pos0)) {
    return {QsaPrefillKernel::kReject, false, false, "QSA prefill requires pos0 + T <= INT32_MAX"};
  }
  const bool all_dense = !has_sel || static_cast<uint64_t>(pos0) + T <= budget;
  if (!qsa_v2) {
    if (hd != 256u || !qkv_aligned16 || !gate_out_aligned16) {
      return {QsaPrefillKernel::kGeneric, false, false, nullptr};
    }
    if (!mma_env_disabled && all_dense && T >= 16u && nq <= 65535u) {
      return {QsaPrefillKernel::kDenseMma, true, false, nullptr};
    }
    return {QsaPrefillKernel::kScalarHd256, false, false, nullptr};
  }
  const char* why = nullptr;
  if (mma_env_disabled)
    why = "ERALLM_CUDA_QSA_V2=1 conflicts with ERALLM_CUDA_QSA_MMA=0/false";
  else if (hd != 256u)
    why = "ERALLM_CUDA_QSA_V2=1 requires head_dim == 256";
  else if (!qkv_aligned16)
    why = "ERALLM_CUDA_QSA_V2=1 requires 16-byte aligned Q / K / V buffers";
  else if (nq > 65535u)
    why = "ERALLM_CUDA_QSA_V2=1 requires nq <= 65535";
  if (why != nullptr) return {QsaPrefillKernel::kReject, false, false, why};
  if (static_cast<uint64_t>(pos0) + T > budget)
    return {QsaPrefillKernel::kV2Launcher, false, false, nullptr};
  if (T >= 16u) return {QsaPrefillKernel::kDenseMma, false, true, nullptr};
  return {gate_out_aligned16 ? QsaPrefillKernel::kScalarHd256 : QsaPrefillKernel::kGeneric, false,
          true, nullptr};
}

// Legacy (qsa_v2 == false) resolution of a probed kDenseMma route: a probe query error propagates
// unchanged (even 222); a completed "unsupported" verdict keeps the exact scalar hd256 kernel.
inline int qsa_legacy_mma_resolve(int probe_err, bool supported, QsaPrefillKernel* kernel) {
  if (probe_err != 0) return probe_err;
  if (!supported) *kernel = QsaPrefillKernel::kScalarHd256;
  return 0;
}

// Kernel routing of one `launch_qsa_prefill_sdpa_bf16_v2` call (BF16 MMA support already required):
// rows [0, t_sp) are dense causal (dense MMA when t_sp >= 16, the 16-row MMA tile width; scalar causal
// otherwise), rows [t_sp, T) run the sparse union MMA kernel.
struct QsaV2PrefillPlan {
  uint32_t t_sp;
  bool prefix_dense_mma;
  bool suffix_union_mma;
};

QSA2_HD QsaV2PrefillPlan qsa_v2_prefill_plan(uint32_t T, uint32_t pos0, uint32_t budget) {
  const uint32_t t_sp = prefill_first_sparse_row(pos0, T, budget);
  return QsaV2PrefillPlan{t_sp, t_sp >= 16u, t_sp < T};
}

QSA2_HD uint32_t qsa_f32_bits(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(f);
#else
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

QSA2_HD float qsa_bits_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
#endif
}

QSA2_HD bool qsa_isnan(float x) {
  return (qsa_f32_bits(x) & 0x7FFFFFFFu) > 0x7F800000u;
}
QSA2_HD bool qsa_is_neginf(float x) {
  return qsa_f32_bits(x) == 0xFF800000u;
}
QSA2_HD bool qsa_is_posinf(float x) {
  return qsa_f32_bits(x) == 0x7F800000u;
}

// Online softmax shared by the union prefill, GQA decode / reduce / verify kernels and their CPU mirrors.
// A running max m == -inf means "no contributing key yet". A -inf score has weight exactly 0 and is
// skipped by callers; +inf maxima use exact 0/1 weights; any NaN score or state propagates NaN.
QSA2_HD float osm_max(float m, float s) {
  if (qsa_isnan(m) || qsa_isnan(s)) return qsa_bits_f32(0x7FC00000u);
  return (s > m) ? s : m;
}

// Weight `exp(x - m_new)` of score `x` (or of the old max for the rescale factor alpha), m_new >= x.
QSA2_HD float osm_weight(float x, float m_new) {
  if (qsa_isnan(x) || qsa_isnan(m_new)) return qsa_bits_f32(0x7FC00000u);
  if (qsa_is_neginf(x)) return 0.0f;
  if (qsa_is_posinf(m_new)) return qsa_is_posinf(x) ? 1.0f : 0.0f;
  return expf(x - m_new);
}

// 1 / l with l == 0 (no contributing key) -> 0; a NaN l stays NaN.
QSA2_HD float osm_inv_l(float l) {
  return (l == 0.0f) ? 0.0f : (1.0f / l);
}

// One per-key online-softmax step on a non -inf score `s` (the scalar prefill kernel's exact update).
struct OsmStep {
  float alpha, p;
};
QSA2_HD OsmStep osm_step(float s, float& m_run, float& l_run) {
  const float m_new = osm_max(m_run, s);
  const OsmStep st{osm_weight(m_run, m_new), osm_weight(s, m_new)};
  l_run = l_run * st.alpha + st.p;
  m_run = m_new;
  return st;
}

#if defined(__CUDACC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_bf16_16816(float& d0, float& d1, float& d2, float& d3,
                                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

struct RadixSelSmem {
  uint32_t hist[256];
  uint32_t warp_a[8];
  uint32_t warp_b[8];
  uint32_t prefix, mask, rem, n_gt;
};

// Exact block-wide (blockDim.x == 256) top-`pick` of `scores[0..n_pool)` with `pick <= n_pool`.
// 4 MSB-first 8-bit histogram passes stream ordered keys from global memory and locate the pick-th
// largest key `thresh`; `n_gt` (# keys > thresh) accumulates the bucket-above counts so
// `eq_quota = pick - n_gt = rem` with 1 <= eq_quota <= #(keys == thresh). A single ascending pass then
// takes every key > thresh plus the first `eq_quota` keys == thresh, assigning contiguous slots through
// two 8-warp ballot prefix scans: emit(slot, pool) sees strictly ascending pools in slot order 0..pick-1.
template <typename Emit>
__device__ __forceinline__ void radix_select_ascending(const float* __restrict__ scores,
                                                       uint32_t n_pool, uint32_t pick,
                                                       RadixSelSmem& sm, Emit emit) {
  if (pick == 0u || n_pool == 0u) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t lt_mask = (1u << lane) - 1u;
  if (tid == 0u) {
    sm.prefix = 0u;
    sm.mask = 0u;
    sm.rem = pick;
    sm.n_gt = 0u;
  }
  __syncthreads();

#pragma unroll 1
  for (uint32_t pass = 0u; pass < 4u; ++pass) {
    const uint32_t shift = 24u - pass * 8u;
    sm.hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_pref = sm.prefix, cur_mask = sm.mask, cur_rem = sm.rem, cur_ngt = sm.n_gt;
    for (uint32_t i = tid; i < n_pool; i += 256u) {
      const uint32_t k = qsa_score_to_ordered_u32(__ldg(scores + i));
      if ((k & cur_mask) == cur_pref) atomicAdd(&sm.hist[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    const uint32_t c = sm.hist[255u - tid];
    uint32_t inclusive = c;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
      const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inclusive, off);
      if (lane >= off) inclusive += prev;
    }
    if (lane == 31u) sm.warp_a[warp_id] = inclusive;
    __syncthreads();
    uint32_t warp_base = 0u;
    for (uint32_t w = 0u; w < warp_id; ++w) warp_base += sm.warp_a[w];
    const uint32_t ge_cnt = inclusive + warp_base;  // # candidates in buckets >= 255 - tid
    const uint32_t gt_cnt = ge_cnt - c;             // # candidates in buckets >  255 - tid
    if (gt_cnt < cur_rem && ge_cnt >= cur_rem) {
      sm.prefix = cur_pref | ((255u - tid) << shift);
      sm.mask = cur_mask | (0xFFu << shift);
      sm.rem = cur_rem - gt_cnt;
      sm.n_gt = cur_ngt + gt_cnt;
    }
    __syncthreads();
  }

  const uint32_t thresh = sm.prefix;
  const uint32_t eq_quota = sm.rem;
  uint32_t out_cnt = 0u;  // block-uniform
  uint32_t eq_seen = 0u;  // block-uniform
  for (uint32_t base = 0u; base < n_pool && out_cnt < pick; base += 256u) {
    const uint32_t idx = base + tid;
    const bool in = idx < n_pool;
    const uint32_t k = in ? qsa_score_to_ordered_u32(__ldg(scores + idx)) : 0u;
    const bool is_gt = in && (k > thresh);
    const bool is_eq = in && (k == thresh);
    const uint32_t eq_ball = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (lane == 0u) sm.warp_a[warp_id] = static_cast<uint32_t>(__popc(eq_ball));
    __syncthreads();
    uint32_t eq_before = 0u, eq_tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t cw = sm.warp_a[w];
      eq_before += (w < warp_id) ? cw : 0u;
      eq_tot += cw;
    }
    const uint32_t eq_rank = eq_seen + eq_before + static_cast<uint32_t>(__popc(eq_ball & lt_mask));
    const bool take = is_gt || (is_eq && eq_rank < eq_quota);
    const uint32_t take_ball = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0u) sm.warp_b[warp_id] = static_cast<uint32_t>(__popc(take_ball));
    __syncthreads();
    uint32_t take_before = 0u, take_tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t cw = sm.warp_b[w];
      take_before += (w < warp_id) ? cw : 0u;
      take_tot += cw;
    }
    if (take) emit(out_cnt + take_before + static_cast<uint32_t>(__popc(take_ball & lt_mask)), idx);
    out_cnt += take_tot;
    eq_seen += eq_tot;
  }
}

// Deterministic strictly-ascending emission of the top-`pick` indices from precomputed
// ordered uint32 keys `keys[0..np)` given the 4-pass radix-select threshold `thresh` and
// remaining tie quota `eq_quota = pick - #{i < np : keys[i] > thresh}`.
// Block-wide (blockDim.x == 256, 8 warps); `warp_a[8]` and `warp_b[8]` are shared scratch.
template <typename Emit>
__device__ __forceinline__ void emit_ordered_keys_ascending(const uint32_t* __restrict__ keys,
                                                            uint32_t np, uint32_t pick,
                                                            uint32_t thresh, uint32_t eq_quota,
                                                            uint32_t* warp_a, uint32_t* warp_b,
                                                            Emit emit) {
  if (pick == 0u || np == 0u) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t lt_mask = (1u << lane) - 1u;
  uint32_t out_cnt = 0u;  // block-uniform
  uint32_t eq_seen = 0u;  // block-uniform
  for (uint32_t base = 0u; base < np && out_cnt < pick; base += 256u) {
    const uint32_t idx = base + tid;
    const bool in = idx < np;
    const uint32_t k = in ? keys[idx] : 0u;
    const bool is_gt = in && (k > thresh);
    const bool is_eq = in && (k == thresh);
    const uint32_t eq_ball = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (lane == 0u) warp_a[warp_id] = static_cast<uint32_t>(__popc(eq_ball));
    __syncthreads();
    uint32_t eq_before = 0u, eq_tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t cw = warp_a[w];
      eq_before += (w < warp_id) ? cw : 0u;
      eq_tot += cw;
    }
    const uint32_t eq_rank = eq_seen + eq_before + static_cast<uint32_t>(__popc(eq_ball & lt_mask));
    const bool take = is_gt || (is_eq && eq_rank < eq_quota);
    const uint32_t take_ball = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0u) warp_b[warp_id] = static_cast<uint32_t>(__popc(take_ball));
    __syncthreads();
    uint32_t take_before = 0u, take_tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t cw = warp_b[w];
      take_before += (w < warp_id) ? cw : 0u;
      take_tot += cw;
    }
    if (take) {
      const uint32_t slot =
          out_cnt + take_before + static_cast<uint32_t>(__popc(take_ball & lt_mask));
      if (slot < pick) emit(slot, idx);
    }
    out_cnt += take_tot;
    eq_seen += eq_tot;
  }
}

// Selected cells of one row: `pick = min(top_m, n_pool)` whole pools (ascending) then the causal tail.
__device__ __forceinline__ void emit_cells_and_tail(const float* __restrict__ scores,
                                                    int32_t* __restrict__ cells,
                                                    int32_t* __restrict__ len_out, uint32_t seq_len,
                                                    uint32_t kpool, uint32_t budget,
                                                    RadixSelSmem& sm) {
  const uint32_t n_pool = seq_len / kpool;
  const uint32_t top_m = budget / kpool;
  const uint32_t pick = (top_m < n_pool) ? top_m : n_pool;
  radix_select_ascending(scores, n_pool, pick, sm, [&](uint32_t slot, uint32_t p) {
    for (uint32_t m = 0u; m < kpool; ++m)
      cells[slot * kpool + m] = static_cast<int32_t>(p * kpool + m);
  });
  const uint32_t tail_start = n_pool * kpool;
  const uint32_t tail_cnt = seq_len - tail_start;
  for (uint32_t m = threadIdx.x; m < tail_cnt; m += 256u) {
    cells[pick * kpool + m] = static_cast<int32_t>(tail_start + m);
  }
  if (threadIdx.x == 0u) *len_out = static_cast<int32_t>(pick * kpool + tail_cnt);
}
#endif  // __CUDACC__

}  // namespace q4qsa2
