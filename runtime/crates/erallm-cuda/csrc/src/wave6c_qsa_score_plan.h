// Wave 6C pool-parallel QSA scorer: portable host argument validation and grid plan (CPU-tested; no CUDA include).
// `launch_qsa_prefill_score_pool_par` launches only on `QsaScoreVerdict::launch`, returns cudaSuccess without a
// launch on `no_pools` (pos0 + bt < kpool) and cudaErrorInvalidValue otherwise. Every argument check runs BEFORE
// the empty-grid early exit, so null pointers, an out-of-domain position end or a byte extent past PTRDIFF_MAX are
// rejected even when no pool exists.
#pragma once

// clang-format off
#include "qsa_v2_kernels.cuh"  // q4qsa2::qsa_v2_prefill_pos_ok (pos0 + T <= INT32_MAX), q4qsa2::qsa_extent_ok

#include <cstdint>
// clang-format on

namespace w6c {

constexpr uint32_t kQsaScoreHd = 128u;    // idx_hd of the pool-parallel kernel
constexpr uint32_t kQsaScoreRows = 16u;   // rows per CTA (grid.y)
constexpr uint32_t kQsaScorePools = 64u;  // pools per CTA (grid.x)
constexpr uint64_t kQsaScoreMaxGx = 0x7FFFFFFFull;
constexpr uint64_t kQsaScoreMaxGy = 65535u;

inline bool qsa_score_pool_par_ok(uint32_t idx_nh, uint32_t idx_hd) {
  return idx_hd == kQsaScoreHd && idx_nh >= 1u;
}

enum class QsaScoreVerdict : uint8_t {
  launch,           // valid, grid (gx, gy) non-empty
  no_pools,         // valid, pos0 + bt < kpool: nothing to score, no launch
  bad_shape,        // !qsa_score_pool_par_ok(idx_nh, idx_hd)
  null_ptr,         // idx_q_rot, idx_k_pool or scores is null
  empty,            // bt == 0 or kpool == 0
  pos_overflow,     // row_pos0 + bt > INT32_MAX
  extent_overflow,  // Q bt*idx_nh*128, K np_hi*128 or scores bt*stride floats exceed PTRDIFF_MAX bytes
  stride_short,     // stride < np_hi: the last row's pools would spill past the caller's row stride
  grid_overflow,  // gx > 2^31 - 1 or gy > 65535
};

struct QsaScorePlan {
  QsaScoreVerdict verdict = QsaScoreVerdict::bad_shape;
  uint32_t gx = 0u;  // valid when verdict == launch
  uint32_t gy = 0u;
};

inline QsaScorePlan qsa_score_pool_par_plan(const float* idx_q_rot, const float* idx_k_pool,
                                            const float* scores, uint32_t bt, uint32_t row_pos0,
                                            uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
                                            uint32_t kpool) {
  QsaScorePlan p{};
  if (!qsa_score_pool_par_ok(idx_nh, idx_hd)) return p;
  p.verdict = QsaScoreVerdict::null_ptr;
  if (idx_q_rot == nullptr || idx_k_pool == nullptr || scores == nullptr) return p;
  p.verdict = QsaScoreVerdict::empty;
  if (bt == 0u || kpool == 0u) return p;
  p.verdict = QsaScoreVerdict::pos_overflow;
  if (!q4qsa2::qsa_v2_prefill_pos_ok(bt, row_pos0)) return p;
  const uint64_t np_hi = (static_cast<uint64_t>(row_pos0) + bt) / kpool;  // pools of the last row
  p.verdict = QsaScoreVerdict::extent_overflow;
  if (!q4qsa2::qsa_extent_ok(bt, idx_nh, kQsaScoreHd, sizeof(float)) ||
      !q4qsa2::qsa_extent_ok(static_cast<size_t>(np_hi), kQsaScoreHd, 1u, sizeof(float)) ||
      !q4qsa2::qsa_extent_ok(bt, stride, 1u, sizeof(float))) {
    return p;
  }
  p.verdict = QsaScoreVerdict::stride_short;
  if (static_cast<uint64_t>(stride) < np_hi) return p;
  const uint64_t gx = (np_hi + kQsaScorePools - 1u) / kQsaScorePools;
  const uint64_t gy = (static_cast<uint64_t>(bt) + kQsaScoreRows - 1u) / kQsaScoreRows;
  p.verdict = QsaScoreVerdict::grid_overflow;
  if (gx > kQsaScoreMaxGx || gy > kQsaScoreMaxGy) return p;
  if (gx == 0u) {
    p.verdict = QsaScoreVerdict::no_pools;
    return p;
  }
  p.verdict = QsaScoreVerdict::launch;
  p.gx = static_cast<uint32_t>(gx);
  p.gy = static_cast<uint32_t>(gy);
  return p;
}

inline bool qsa_score_pool_par_args_ok(const float* idx_q_rot, const float* idx_k_pool,
                                       const float* scores, uint32_t bt, uint32_t row_pos0,
                                       uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
                                       uint32_t kpool) {
  const QsaScoreVerdict v = qsa_score_pool_par_plan(idx_q_rot, idx_k_pool, scores, bt, row_pos0,
                                                    stride, idx_nh, idx_hd, kpool)
                                .verdict;
  return v == QsaScoreVerdict::launch || v == QsaScoreVerdict::no_pools;
}

}  // namespace w6c
