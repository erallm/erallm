// Host-side numeric helpers of the opt-in verify audit (`ERALLM_CUDA_VERIFY_AUDIT=1`, `cuda_engine_audit.cu`); plain
// C++, CPU-testable.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>

namespace w6audit {

// Largest |a[i] - b[i]| over the entries whose bits differ (bitwise-equal entries, identical NaNs included, add
// nothing). A differing entry whose difference is NaN (either side NaN, or inf - inf) returns NaN at once, so a later
// finite entry can never replace it: `[NaN, 0]` vs `[1, 0]` reports NaN, never 0.
inline float max_abs_diff(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
    const float x = std::fabs(a[i] - b[i]);
    if (std::isnan(x)) return x;
    if (x > m) m = x;
  }
  return m;
}

}  // namespace w6audit
