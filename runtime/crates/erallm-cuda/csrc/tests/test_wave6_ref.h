// Wave 6 0-GPU checks: strict 0|1 env parsers (ERALLM_CUDA_PROFILE, ERALLM_CUDA_VERIFY_AUDIT, the default-ON
// switches ERALLM_CUDA_GRAPH / MTP / FRT1_DRAFT / QSA_MMA) and the withdrawn-toggle rejections
// (ERALLM_CUDA_GDN_CHUNK_PF, ERALLM_CUDA_SMALLM_V2).
#pragma once

// clang-format off
#include "wave6_env.h"

#include <cstdio>
#include <initializer_list>
#include <stdexcept>
// clang-format on

namespace w6_test {

inline bool throws01(const char* v) {
  try {
    (void)w6env::parse_flag01("ERALLM_CUDA_TEST", v);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

inline bool run_all_wave6_tests() {
  bool ok = true;
  ok = ok && !w6env::parse_flag01("X", nullptr) && !w6env::parse_flag01("X", "");
  ok = ok && !w6env::parse_flag01("X", "0") && w6env::parse_flag01("X", "1");
  const char* bad[] = {"2", "true", "on", "yes", " 1", "1 ", "01", "00", "-1", "1\n"};
  for (const char* b : bad) {
    if (!throws01(b)) {
      std::printf("      wave6 env: \"%s\" accepted (must throw)\n", b);
      ok = false;
    }
  }
  // Default-ON switches: unset / "" keep the default, "0" / "1" are explicit, anything else throws.
  ok = ok && w6env::parse_flag01_default("X", nullptr, true) &&
       !w6env::parse_flag01_default("X", "", false);
  ok = ok && !w6env::parse_flag01_default("X", "0", true) &&
       w6env::parse_flag01_default("X", "1", false);
  for (const char* b : {"false", "off", "true", "2"}) {
    bool threw = false;
    try {
      (void)w6env::parse_flag01_default("X", b, true);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      std::printf("      wave6 env default-on: \"%s\" accepted (must throw)\n", b);
      ok = false;
    }
  }
  // Withdrawn opt-ins: only unset / "" / "0" pass.
  for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) {
    try {
      w6env::check_withdrawn("X", v, "why");
    } catch (const std::runtime_error&) {
      ok = false;
    }
  }
  for (const char* b : {"1", "2", "true", "on"}) {
    bool threw = false;
    try {
      w6env::check_withdrawn("X", b, "why");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      std::printf("      wave6 withdrawn: \"%s\" accepted (must throw)\n", b);
      ok = false;
    }
  }
  return ok;
}

}  // namespace w6_test
