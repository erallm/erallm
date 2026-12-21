// Wave 6 strict opt-in env toggles (plain C++, CPU-testable). Contract: unset / "" / "0" -> OFF, "1" -> ON,
// anything else throws before any CUDA call (no silent fallback).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace w6env {

constexpr const char* kEnvProfile = "ERALLM_CUDA_PROFILE";  // CUDA-event per-bucket GPU ms report
constexpr const char* kEnvVerifyAudit =
    "ERALLM_CUDA_VERIFY_AUDIT";  // per-layer verify vs serial M = 1 audit

inline bool parse_flag01(const char* name, const char* v) {
  if (v == nullptr || v[0] == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  if (v[0] == '1' && v[1] == '\0') return true;
  throw std::runtime_error(std::string(name) + " must be unset, empty, \"0\" or \"1\" (got \"" + v +
                           "\")");
}

inline bool env_flag01(const char* name) {
  return parse_flag01(name, std::getenv(name));
}

// Default-ON switches (ERALLM_CUDA_GRAPH, ERALLM_CUDA_MTP, ...): unset / "" -> `default_on`, else strict 0 | 1.
inline bool parse_flag01_default(const char* name, const char* v, bool default_on) {
  if (v == nullptr || v[0] == '\0') return default_on;
  return parse_flag01(name, v);
}
inline bool env_flag01_default(const char* name, bool default_on) {
  return parse_flag01_default(name, std::getenv(name), default_on);
}

// Withdrawn opt-ins: unset / "" / "0" are accepted no-ops; any other value throws `why` (never silently ignored).
inline void check_withdrawn(const char* name, const char* v, const char* why) {
  if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return;
  throw std::runtime_error(std::string(name) + "=\"" + v + "\" is withdrawn: " + why);
}
inline void env_check_withdrawn(const char* name, const char* why) {
  check_withdrawn(name, std::getenv(name), why);
}

// Tri-state default-ON switch that distinguishes an explicit "1" from the default: unset / "" -> Auto (use the
// feature when the config is eligible, otherwise skip it), "0" -> Off, "1" -> On (ineligible / failing -> error).
enum class Tri : uint8_t { Auto, Off, On };
inline Tri parse_tri01(const char* name, const char* v) {
  if (v == nullptr || v[0] == '\0') return Tri::Auto;
  return parse_flag01(name, v) ? Tri::On : Tri::Off;
}

// Quad-state switch for `ERALLM_CUDA_TRELLIS_PREFILL_V2`: unset / "" -> Auto (v2 FP32-acc on
// SM80+, clean v1 fallback on pre-SM80/sm_75 image), "0" -> Off (v1, 0 probes), "1" -> V2Fp32
// (fail-closed SM80+), "2" -> V2Fp16Acc (fail-closed SM80+); anything else throws.
enum class PrefillV2Cfg : uint8_t { Auto, Off, V2Fp32, V2Fp16Acc };
inline PrefillV2Cfg parse_prefill_v2_cfg(const char* name, const char* v) {
  if (v == nullptr || v[0] == '\0') return PrefillV2Cfg::Auto;
  if (v[1] == '\0') {
    if (v[0] == '0') return PrefillV2Cfg::Off;
    if (v[0] == '1') return PrefillV2Cfg::V2Fp32;
    if (v[0] == '2') return PrefillV2Cfg::V2Fp16Acc;
  }
  throw std::runtime_error(std::string(name) +
                           " must be unset, empty, \"0\", \"1\" or \"2\" (got \"" + v + "\")");
}

// Strict single-digit mode: unset / "" -> 0, "0".."max_v" -> value, anything else throws.
inline int parse_mode_strict(const char* name, const char* v, int max_v) {
  if (v == nullptr || v[0] == '\0') return 0;
  if (v[1] == '\0' && v[0] >= '0' && v[0] <= static_cast<char>('0' + max_v)) return v[0] - '0';
  throw std::runtime_error(std::string(name) + " must be unset, empty or a single digit 0.." +
                           std::to_string(max_v) + " (got \"" + v + "\")");
}

// Kernel-routing toggles, parsed strictly at EVERY engine init and stored on that engine (`kernel_env`); kernel
// capability checks and launchers receive the values explicitly, so no function-local `static` env cache exists and
// a later engine never inherits an earlier engine's settings. ERALLM_CUDA_GDN_CHUNK_PF / ERALLM_CUDA_SMALLM_V2 are
// withdrawn (init rejects any value but unset / "" / "0"), so their routing inputs are always OFF.
struct KernelEnv {
  PrefillV2Cfg trellis_prefill_v2 =
      PrefillV2Cfg::Auto;  // ERALLM_CUDA_TRELLIS_PREFILL_V2: Auto | 0 (v1) | 1 | 2
  Tri trellis_dense_fused_all_t = Tri::Auto;  // ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T: Auto | 0 | 1
  bool qsa_mma = true;                        // ERALLM_CUDA_QSA_MMA: strict 0 | 1, default ON
  bool gdn_chunk_pf = false;                  // withdrawn
  int smallm_v2 = 0;                          // withdrawn
};
inline KernelEnv parse_kernel_env(const char* prefill_v2, const char* dense_fused_all_t,
                                  const char* qsa_mma) {
  KernelEnv k;
  k.trellis_prefill_v2 = parse_prefill_v2_cfg("ERALLM_CUDA_TRELLIS_PREFILL_V2", prefill_v2);
  k.trellis_dense_fused_all_t =
      parse_tri01("ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T", dense_fused_all_t);
  k.qsa_mma = parse_flag01_default("ERALLM_CUDA_QSA_MMA", qsa_mma, true);
  return k;
}
inline KernelEnv read_kernel_env() {
  return parse_kernel_env(std::getenv("ERALLM_CUDA_TRELLIS_PREFILL_V2"),
                          std::getenv("ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T"),
                          std::getenv("ERALLM_CUDA_QSA_MMA"));
}

}  // namespace w6env
