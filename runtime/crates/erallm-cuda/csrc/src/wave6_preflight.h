// Host-only engine-create preflight (plain C++, CPU-testable with a fake tensor index and fake validators).
// `init_from_bundle` runs it COMPLETELY before the deferred-teardown drain and before its first device selection, so an
// invalid env opt-in, an option conflict, a bad geometry or an incomplete / mis-shaped bundle fails create with ZERO
// device calls and an untouched deferred queue (a drain error can never mask the bundle error). Order: every env
// toggle (strict), option conflicts, geometry, then every required tensor and shape in upload order (each layer, the
// trunk head, then the optional MTP head when present and enabled), then the checks that need the loaded layout
// (split-K HC4 affine-8b layout, `ERALLM_CUDA_MTP_GRAPH=1` vs the MTP head, explicit `ERALLM_CUDA_FRT1_DRAFT=1` vs
// the MTP head / lm_head rate / geometry).
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "ple_affine8_plan.h"
#include "qsa_v2_kernels.cuh"
#include "wave5_decode.cuh"
#include "wave5_hc_prefill.cuh"
#include "wave6_env.h"
#include "wave6_frt1_policy.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
// clang-format on

namespace w6pre {

// `ERALLM_CUDA_GRAPH` (default ON) x `ERALLM_CUDA_PROFILE`: profiling needs eager launches. An EXPLICIT
// `ERALLM_CUDA_GRAPH=1` with `ERALLM_CUDA_PROFILE=1` is rejected (never silently overridden); unset / "" selects eager.
inline bool resolve_cuda_graph(const char* graph_raw, bool profile) {
  const bool on = w6env::parse_flag01_default("ERALLM_CUDA_GRAPH", graph_raw, true);
  const bool explicit_on = graph_raw != nullptr && graph_raw[0] == '1' && graph_raw[1] == '\0';
  if (profile && explicit_on) {
    throw std::runtime_error(
        "ERALLM_CUDA_GRAPH=1 conflicts with ERALLM_CUDA_PROFILE=1 (profiling needs eager "
        "launches): unset ERALLM_CUDA_GRAPH or set it to 0");
  }
  return on && !profile;
}

// True iff the loaded engine can reach a QSA kernel (any non-linear trunk layer or an active MTP head).
inline bool bundle_has_qsa(uint32_t nl, const uint8_t* layer_is_linear, bool mtp_active) {
  if (mtp_active) return true;
  if (layer_is_linear == nullptr) return false;
  for (uint32_t l = 0u; l < nl; ++l) {
    if (layer_is_linear[l] == 0u) return true;
  }
  return false;
}

// Resolve `ERALLM_CUDA_QSA_V2` (`Tri::Auto` / `Off` / `On`) at engine init after device selection (plain C++,
// CPU-testable with fake `require_fn` / `probe_fn`):
// - `Tri::Off` ("0"): OFF with 0 CUDA probe calls.
// - `Tri::On` ("1"): calls `require_fn()` (fail-fast on pre-SM80, sm_75 image, or CUDA error); ON on 0.
// - `Tri::Auto` (unset / ""): OFF with 0 probe calls if `!qsa_v2_auto_eligible(...)` (including all-linear
//   bundles without an active MTP head); otherwise calls `probe_fn(&supported, &reason)` -> query error
//   propagates, supported => ON, unsupported => OFF.
template <typename RequireFn, typename ProbeFn>
inline int resolve_qsa_v2_init(w6env::Tri mode, bool has_qsa, bool qsa_mma, uint32_t hd,
                               uint32_t nq, uint32_t nkv, uint32_t kpool, uint32_t budget,
                               RequireFn require_fn, ProbeFn probe_fn, bool* out_on) {
  *out_on = false;
  if (mode == w6env::Tri::Off) return 0;
  if (mode == w6env::Tri::On) {
    const int err = require_fn();
    if (err != 0) return err;
    *out_on = true;
    return 0;
  }
  if (!q4qsa2::qsa_v2_auto_eligible(has_qsa, qsa_mma, hd, nq, nkv, kpool, budget)) return 0;
  bool supported = false;
  const char* reason = nullptr;
  const int err = probe_fn(&supported, &reason);
  if (err != 0) return err;
  *out_on = supported;
  return 0;
}

// Resolve `ERALLM_CUDA_TRELLIS_PREFILL_V2` (`PrefillV2Cfg::Auto` / `Off` / `V2Fp32` / `V2Fp16Acc`)
// at engine init after device selection (plain C++, CPU-testable with fake `require_fn`/`probe_fn`):
// - `Off` ("0"): mode 0 (v1) with 0 CUDA capability probes.
// - `V2Fp32` ("1") / `V2Fp16Acc` ("2"): calls `require_fn(req_mode, &mode)` (fail-closed SM80+:
//   returns 222 on pre-SM80/sm_75 image or raw CUDA error; sets `*out_mode = mode` on 0).
// - `Auto` (unset / ""): calls `probe_fn(&supported)` -> raw CUDA query error propagates uncached;
//   supported => mode 1 (v2 FP32-acc); unsupported (pre-SM80/sm_75 image) => mode 0 (clean v1).
template <typename RequireFn, typename ProbeFn>
inline int resolve_trellis_prefill_v2_init(w6env::PrefillV2Cfg cfg, RequireFn require_fn,
                                           ProbeFn probe_fn, int* out_mode) {
  if (out_mode == nullptr) return 1;  // cudaErrorInvalidValue
  *out_mode = 0;
  switch (cfg) {
    case w6env::PrefillV2Cfg::Off:
      return 0;
    case w6env::PrefillV2Cfg::V2Fp32:
    case w6env::PrefillV2Cfg::V2Fp16Acc: {
      const int req_mode = (cfg == w6env::PrefillV2Cfg::V2Fp32) ? 1 : 2;
      int mode = 0;
      const int err = require_fn(req_mode, &mode);
      if (err != 0) return err;
      *out_mode = mode;
      return 0;
    }
    case w6env::PrefillV2Cfg::Auto: {
      bool supported = false;
      const int err = probe_fn(&supported);
      if (err != 0) return err;
      *out_mode = supported ? 1 : 0;
      return 0;
    }
  }
  return 1;  // cudaErrorInvalidValue
}

// Resolve `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T` (`Tri::Auto` / `Off` / `On`) at engine init after
// device selection and `resolve_trellis_prefill_v2_init` (plain C++, CPU-testable):
// - `Off` ("0"): OFF with 0 CUDA capability probes.
// - `On` ("1"): authoritative fail-closed SM80+ via `require_fn(&on)` even when `resolved_pv2_mode`
//   is 0; returns 222 on pre-SM80/sm_75 image or raw CUDA error, sets `*out_on = on` on 0.
// - `Auto` (unset / ""): coupled to `resolved_pv2_mode`: if `resolved_pv2_mode == 0`, resolves OFF
//   with 0 CUDA probes (avoids the v1 dense-fused regression); otherwise calls `probe_fn(&supported)`
//   -> raw CUDA query error propagates uncached, supported => ON, unsupported => OFF.
template <typename RequireFn, typename ProbeFn>
inline int resolve_trellis_dense_fused_init(w6env::Tri cfg, int resolved_pv2_mode,
                                            RequireFn require_fn, ProbeFn probe_fn, bool* out_on) {
  if (out_on == nullptr) return 1;  // cudaErrorInvalidValue
  *out_on = false;
  switch (cfg) {
    case w6env::Tri::Off:
      return 0;
    case w6env::Tri::On: {
      bool on = false;
      const int err = require_fn(&on);
      if (err != 0) return err;
      *out_on = on;
      return 0;
    }
    case w6env::Tri::Auto: {
      if (resolved_pv2_mode == 0) return 0;
      bool supported = false;
      const int err = probe_fn(&supported);
      if (err != 0) return err;
      *out_on = supported;
      return 0;
    }
  }
  return 1;  // cudaErrorInvalidValue
}

// Every engine-init env toggle, parsed strictly once per create and stored on that engine.
struct InitEnv {
  bool cuda_graph = true;  // resolved (`resolve_cuda_graph`)
  bool profile = false;
  bool vx_audit = false;
  w6env::Tri qsa_v2 =
      w6env::Tri::Auto;  // `ERALLM_CUDA_QSA_V2`: Auto (default ON on eligible SM80+) | 0 | 1
  w6env::KernelEnv kernel;
  bool wave5_l2_stream = false;
  bool wave5_hc_splitk = false;
  bool wave5_hc_prefill = false;
  erallm::mtpc::MtpEnvConfig mtp;
  bool mtp_enabled = true;  // `ERALLM_CUDA_MTP` (default ON)
  w6env::Tri frt1_draft =
      w6env::Tri::Auto;       // `ERALLM_CUDA_FRT1_DRAFT`: read only here, passed to the FRT1 init
  bool probit_stats = false;  // `ERALLM_PROBIT_STATS` (default OFF): print exact 9th-slot stats
};

// `mtp_requested` is the caller's resolved speculative decision (bundle view `mtp_enabled`);
// the `ERALLM_CUDA_MTP` dev knob can only disable it, never enable it.
inline InitEnv read_init_env(bool mtp_requested = true) {
  InitEnv e;
  const char* graph_raw = std::getenv("ERALLM_CUDA_GRAPH");
  (void)w6env::parse_flag01_default("ERALLM_CUDA_GRAPH", graph_raw,
                                    true);  // strict value check first
  e.qsa_v2 = w6env::parse_tri01("ERALLM_CUDA_QSA_V2", std::getenv("ERALLM_CUDA_QSA_V2"));
  e.kernel = w6env::read_kernel_env();
  // Explicit `ERALLM_CUDA_QSA_V2=1` is authoritative: an explicit `ERALLM_CUDA_QSA_MMA=0` would route its
  // sparse suffix to scalar, so the pair is rejected. Under default `Tri::Auto`, `ERALLM_CUDA_QSA_MMA=0`
  // disables QSA v2 cleanly during engine init.
  if (e.qsa_v2 == w6env::Tri::On && !e.kernel.qsa_mma)
    throw std::runtime_error("ERALLM_CUDA_QSA_V2=1 conflicts with ERALLM_CUDA_QSA_MMA=0");
  e.wave5_l2_stream = w5::parse_wave5_env(w5::kEnvL2Stream, std::getenv(w5::kEnvL2Stream));
  e.wave5_hc_splitk = w5::parse_wave5_env(w5::kEnvHcSplitK, std::getenv(w5::kEnvHcSplitK));
  e.wave5_hc_prefill =
      q4w5::parse_wave5_hc_prefill_env(std::getenv("ERALLM_CUDA_WAVE5_HC_PREFILL"));
  e.vx_audit = w6env::env_flag01(w6env::kEnvVerifyAudit);
  e.profile = w6env::env_flag01(w6env::kEnvProfile);
  e.cuda_graph = resolve_cuda_graph(graph_raw, e.profile);
  e.mtp = erallm::mtpc::read_mtp_env();
  // Wave 6 withdrawn opt-ins: any value but unset / "" / "0" fails init (never a silent no-op).
  w6env::env_check_withdrawn(
      "ERALLM_CUDA_GDN_CHUNK_PF",
      "its Stage-1/2 guard norms use shared-memory float atomics, so the FP32-rewind decision "
      "is run-to-run nondeterministic (rep0 != rep1), and it was slower than exact FP32 "
      "prefill on RTX 4090");
  w6env::env_check_withdrawn(
      "ERALLM_CUDA_SMALLM_V2",
      "verify runs the M = 1-exact multi-row GEMV kernels (verify_exact_*), so the small-M "
      "v2 MMA path has no consumer");
  const bool mtp_env_on = w6env::env_flag01_default("ERALLM_CUDA_MTP", true);
  e.mtp_enabled = mtp_requested && mtp_env_on;
  e.frt1_draft = w6env::parse_tri01(w6frt1::kEnvFrt1Draft, std::getenv(w6frt1::kEnvFrt1Draft));
  e.probit_stats = w6env::env_flag01("ERALLM_PROBIT_STATS");
  // Graph / profile / disabled-MTP / one-draft conflicts; the MTP-head presence check follows the tensor preflight.
  erallm::mtpc::check_mtp_graph_request(e.mtp.graph, e.cuda_graph, e.profile, e.mtp_enabled,
                                        e.mtp.max_drafts);
  return e;
}

// The optional MTP head is present when ANY bundle key starts with "language_model.mtp." (`Idx::has_prefix`), so a
// partial head (any one MTP tensor missing) fails the MTP-head preflight instead of being skipped. Shared with the
// MTP loader (`init_spec_verify_state`).
constexpr const char* kMtpPrefix = "language_model.mtp.";
template <class Idx>
bool mtp_head_present(const Idx& idx) {
  return idx.has_prefix(kMtpPrefix);
}

// Storage codec of one linear, from the bundle keys alone (shared by the preflight and the loaders). Each site holds
// EXACTLY ONE tensor family: STQ `{.trellis, .suh, .svh}`, affine `{.weight, .scales, .biases}` or raw BF16
// `{.weight}` (Recipe B `CODEC_RAW`). Any STQ key claims the site for STQ, so an STQ key next to `.weight` /
// `.scales` / `.biases` (a complete triple plus a raw weight, or an orphan `.suh` next to a raw weight) is a
// conflict, never a silent pick. Otherwise `.scales` / `.biases` -> affine, a lone `.weight` -> raw. With no key the
// STQ lookup runs, so the missing-tensor error names `{base}.trellis`; an incomplete family names its missing key.
enum class LinearCodec { Stq, Affine, RawBf16 };
template <class Idx>
const char* first_key_with_suffix(const Idx& idx, const std::string& base,
                                  std::initializer_list<const char*> suffixes) {
  for (const char* s : suffixes) {
    if (idx.has(base + s)) return s;
  }
  return nullptr;
}
[[noreturn]] inline void throw_family_conflict(const std::string& base, const char* a,
                                               const char* b) {
  throw std::runtime_error(base + ": conflicting tensor families ('" + base + a + "' and '" + base +
                           b +
                           "'); each linear must carry exactly one of STQ {.trellis, .suh, "
                           ".svh}, affine {.weight, .scales, .biases} or raw BF16 {.weight}");
}
template <class Idx>
LinearCodec dense_codec(const Idx& idx, const std::string& base) {
  const char* stq = first_key_with_suffix(idx, base, {".trellis", ".suh", ".svh"});
  const char* other = first_key_with_suffix(idx, base, {".weight", ".scales", ".biases"});
  if (stq != nullptr) {
    if (other != nullptr) throw_family_conflict(base, stq, other);
    return LinearCodec::Stq;
  }
  if (idx.has(base + ".scales") || idx.has(base + ".biases")) return LinearCodec::Affine;
  if (other != nullptr) return LinearCodec::RawBf16;
  return LinearCodec::Stq;
}
// Affine-or-raw sites (HC mixers, GDN in_proj_a / b, PLE key / value, MTP fc): STQ is not a permitted family, so any
// STQ key is rejected. Raw BF16 only for a lone `{base}.weight`; otherwise the affine lookup runs (and names the
// first missing affine tensor).
template <class Idx>
bool affine_site_is_raw_bf16(const Idx& idx, const std::string& base) {
  if (const char* stq = first_key_with_suffix(idx, base, {".trellis", ".suh", ".svh"})) {
    throw std::runtime_error(base + ": STQ tensor '" + base + stq +
                             "' is not permitted at an affine-or-raw BF16 site");
  }
  return idx.has(base + ".weight") && !idx.has(base + ".scales") && !idx.has(base + ".biases");
}
// The non-STQ `lm_head` / trunk affine layout the CUDA dense GEMV implements.
inline bool dense_affine_supported(int32_t bits, int32_t group_size, uint32_t k_cols) {
  return bits == 8 && group_size == 64 && k_cols > 0u && (k_cols % 64u) == 0u;
}
// Rate reported for a non-STQ dense linear (`StqMatrixGpu::rate_n`, FRT1 eligibility).
constexpr int32_t kNonStqRate = 0;

// One grouped-MoE expert count against the remaining capacity, checked BEFORE the caller adds it: `eg > ne - loaded`
// throws `msg`, so `loaded <= ne` always holds and no sum of group counts can wrap `uint32_t` (e.g. 2^31 + 2^31 + ne).
// Shared by the preflight and the trunk / MTP loaders.
inline uint32_t add_moe_group_experts(uint32_t loaded, uint32_t eg, uint32_t ne,
                                      const std::string& msg) {
  if (loaded > ne || eg > ne - loaded) throw std::runtime_error(msg);
  return loaded + eg;
}

// Tensor / shape preflight of one bundle. `Idx`: `has(key)`, `get(key)` (throws "missing tensor ..."),
// `quant_for(base)` -> `{bits, group_size}`, `has_prefix(prefix)`. `V` (static validators, each throws on a bad tensor):
// `bf16_1d(tv, key, n)`, `bf16_2d(tv, key, rows, cols)`, `conv1d(tv, key, ch, klen)`,
// `affine(w, s, b, bits, gs, base, rows, cols) -> k_cols`, `stq(tr, su, sv, base, K, N) -> rate_n`,
// `moe(g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv, D, moe_i) -> experts in the group`.
// `Dims`: the checked model geometry (`erallm::CheckedCudaDims` fields). Mirrors the upload order of
// `init_from_bundle` / `init_spec_verify_state`, so the first missing tensor is the one the upload would hit.
template <class V, class Idx, class Dims>
class BundlePreflight {
  using Tv = typename std::decay<decltype(std::declval<const Idx&>().get(std::string()))>::type;

 public:
  BundlePreflight(const Idx& idx, const Dims& g) : idx_(idx), g_(g) {}

  // Returns whether the optional MTP head is present and enabled (`mtp_active`).
  bool run(uint32_t nl, const uint8_t* is_linear, const uint8_t* has_ple, const InitEnv& env) {
    if (env.wave5_hc_prefill && !q4w5::wave5_hc_dims_ok(g_.d, g_.hc, g_.hc_lr)) {
      throw std::runtime_error(
          "ERALLM_CUDA_WAVE5_HC_PREFILL=1 requires hc == 4, d % 32 == 0, d <= 2048, hc_lr % 64 == "
          "0");
    }
    bool all_a8 = true;
    for (uint32_t l = 0u; l < nl; ++l) {
      all_a8 = layer(l, is_linear[l] != 0u, has_ple[l] != 0u) && all_a8;
    }
    const std::string mx = "language_model.model.hyper_connection_mixer.";
    bf16_1d(mx + "hc_norm.weight", g_.h_dim);
    all_a8 = affine_hc(mx + "input_mix_weight_down", g_.hc_lr, g_.h_dim) && all_a8;
    all_a8 = affine_hc(mx + "input_mix_weight_up", g_.h_dim, g_.hc_lr) && all_a8;
    const int32_t lm_rate = stq("language_model.lm_head", g_.d, g_.vocab_size);
    if (env.wave5_hc_splitk) {
      // Split-K HC4 runs only the affine-8b/g64 kernels: reject any shape or BF16 HC linear up front.
      const bool hc_a8_ok =
          (g_.h_dim % 128u) == 0u && (g_.hc_lr % 64u) == 0u && g_.hc_lr > 0u && g_.hc_lr <= 1024u;
      if (!hc_a8_ok || !all_a8 || !w5::hc_splitk_dims_ok(g_.d, g_.hc_lr, g_.hc)) {
        throw std::runtime_error(
            "ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64 HC linears, hc == 4, "
            "h_dim % 256 == 0, hidden_size <= 2048 and hc_lr in [64..1024] (% 64 == 0)");
      }
    }
    const bool mtp_active = env.mtp_enabled && mtp_head_present(idx_);
    if (mtp_active) mtp_head(env.wave5_hc_splitk);
    erallm::mtpc::check_mtp_graph_request(env.mtp.graph, env.cuda_graph, env.profile, mtp_active,
                                          env.mtp.max_drafts);
    if (env.frt1_draft ==
        w6env::Tri::On) {  // Auto skips an ineligible config at FRT1 init; On fails here
      (void)w6frt1::should_build(env.frt1_draft,
                                 w6frt1::ineligible_reason(mtp_active, lm_rate, g_.d, g_.vocab_size,
                                                           w6frt1::kMaxVocab, true));
    }
    return mtp_active;
  }

 private:
  void bf16_1d(const std::string& k, uint32_t n) { V::bf16_1d(idx_.get(k), k.c_str(), n); }
  void bf16_2d(const std::string& k, uint32_t r, uint32_t c) {
    V::bf16_2d(idx_.get(k), k.c_str(), r, c);
  }
  void conv1d(const std::string& k, uint32_t ch, uint32_t kl) {
    V::conv1d(idx_.get(k), k.c_str(), ch, kl);
  }
  uint32_t affine_packed(const std::string& base, uint32_t rows, uint32_t cols) {
    const auto q = idx_.quant_for(base);
    const auto& w = idx_.get(base + ".weight");
    const auto& s = idx_.get(base + ".scales");
    const auto& b = idx_.get(base + ".biases");
    return V::affine(w, s, b, q.bits, q.group_size, base.c_str(), rows, cols);
  }
  // Affine-or-raw site (`load_affine_as_bf16`): a lone `{base}.weight` is a raw BF16 [rows, cols] matrix.
  void affine(const std::string& base, uint32_t rows, uint32_t cols) {
    if (affine_site_is_raw_bf16(idx_, base)) {
      bf16_2d(base + ".weight", rows, cols);
      return;
    }
    (void)affine_packed(base, rows, cols);
  }
  // `load_affine_hc`: affine-8b/g64 with K % 64 == 0 stays packed (is_a8); anything else (another affine rate or a
  // raw BF16 `{base}.weight`) runs as BF16.
  bool affine_hc(const std::string& base, uint32_t rows, uint32_t cols) {
    if (affine_site_is_raw_bf16(idx_, base)) {
      bf16_2d(base + ".weight", rows, cols);
      return false;
    }
    const auto q = idx_.quant_for(base);
    const uint32_t k_cols = affine_packed(base, rows, cols);
    return q.bits == 8 && q.group_size == 64 && (k_cols % 64u) == 0u;
  }
  // Dense `y[N] = W[N, K] x` (`load_stq`): STQ returns its rate; raw BF16 [N, K] and affine-8b/g64 return
  // `kNonStqRate`, so a batched pair / quad mixing STQ and non-STQ fails the rate-match checks.
  int32_t stq(const std::string& base, uint32_t K, uint32_t N) {
    switch (dense_codec(idx_, base)) {
      case LinearCodec::RawBf16:
        bf16_2d(base + ".weight", N, K);
        return kNonStqRate;
      case LinearCodec::Affine: {
        const auto q = idx_.quant_for(base);
        const uint32_t k_cols = affine_packed(base, N, K);
        if (!dense_affine_supported(q.bits, q.group_size, k_cols)) {
          throw std::runtime_error(
              base + ": affine dense linear needs bits=8, group_size=64, K % 64 == 0 (got bits=" +
              std::to_string(q.bits) + ", group_size=" + std::to_string(q.group_size) + ")");
        }
        return kNonStqRate;
      }
      case LinearCodec::Stq:
        break;
    }
    const auto& tr = idx_.get(base + ".trellis");
    const auto& su = idx_.get(base + ".suh");
    const auto& sv = idx_.get(base + ".svh");
    return V::stq(tr, su, sv, base.c_str(), K, N);
  }
  // Fixed BF16 2D matrix site (block_inject_weight, router gates): reject any non-raw companion tensors.
  void bf16_2d_raw_only(const std::string& base, uint32_t rows, uint32_t cols) {
    if (const char* extra =
            first_key_with_suffix(idx_, base, {".trellis", ".suh", ".svh", ".scales", ".biases"})) {
      throw std::runtime_error(base + ": non-raw tensor '" + base + extra +
                               "' is not permitted at a fixed BF16 site");
    }
    bf16_2d(base + ".weight", rows, cols);
  }
  // attn / mlp hyper-connections of one layer; returns whether all four HC linears are affine-8b.
  bool hyper_connections(const std::string& lp) {
    bool a8 = true;
    for (const char* hcn : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      const std::string p = lp + hcn;
      bf16_1d(p + "hc_norm.weight", g_.h_dim);
      a8 = affine_hc(p + "input_mix_weight_down", g_.hc_lr, g_.h_dim) && a8;
      a8 = affine_hc(p + "input_mix_weight_up", g_.h_dim, g_.hc_lr) && a8;
      bf16_2d_raw_only(p + "block_inject_weight", g_.hc, g_.h_dim);
    }
    return a8;
  }
  uint32_t moe_group(const std::string& sw, const std::string& gs) {
    const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
    const char* part[3] = {".trellis", ".suh", ".svh"};
    const Tv* t[9] = {};
    for (int p = 0; p < 3; ++p) {
      const std::string base = sw + proj[p] + gs;
      if (dense_codec(idx_, base) != LinearCodec::Stq) {
        throw std::runtime_error(base + ": MoE expert group requires STQ storage only");
      }
      for (int q = 0; q < 3; ++q) t[p * 3 + q] = &idx_.get(base + part[q]);
    }
    return V::moe(*t[0], *t[1], *t[2], *t[3], *t[4], *t[5], *t[6], *t[7], *t[8], g_.d, g_.moe_i);
  }
  void self_attn(const std::string& sa, bool check_rates) {
    const int32_t rq = stq(sa + "q_proj", g_.d, g_.qsa_nq * 2u * g_.qsa_hd);
    const int32_t rk = stq(sa + "k_proj", g_.d, g_.qsa_nkv * g_.qsa_hd);
    const int32_t rv = stq(sa + "v_proj", g_.d, g_.qsa_nkv * g_.qsa_hd);
    (void)stq(sa + "o_proj", g_.qsa_nq * g_.qsa_hd, g_.d);
    const int32_t ri =
        stq(sa + "indexer.index_qk_proj", g_.d, (g_.idx_nh + g_.idx_nkv) * g_.idx_hd);
    if (check_rates && (rk != rq || rv != rq || ri != rq)) {
      throw std::runtime_error(sa + ": batched Q/K/V/indexer STQ rate mismatch");
    }
    bf16_1d(sa + "q_norm.weight", g_.qsa_hd);
    bf16_1d(sa + "k_norm.weight", g_.qsa_hd);
    bf16_1d(sa + "indexer.q_layernorm.weight", g_.idx_hd);
    bf16_1d(sa + "indexer.k_layernorm.weight", g_.idx_hd);
  }
  // gate / up / down share one storage family: all STQ (fused as MoE slot `ne`) or all non-STQ (separate path).
  void shared_expert(const std::string& lp) {
    const int32_t rg = stq(lp + "mlp.shared_expert.gate_proj", g_.d, g_.moe_i);
    const int32_t ru = stq(lp + "mlp.shared_expert.up_proj", g_.d, g_.moe_i);
    const int32_t rd = stq(lp + "mlp.shared_expert.down_proj", g_.moe_i, g_.d);
    if ((rg == kNonStqRate) != (ru == kNonStqRate) || (rg == kNonStqRate) != (rd == kNonStqRate)) {
      throw std::runtime_error(lp + "mlp.shared_expert: gate/up/down mix STQ and non-STQ storage");
    }
  }
  bool layer(uint32_t l, bool linear, bool ple) {
    const std::string lp = "language_model.model.layers." + std::to_string(l) + ".";
    const bool a8 = hyper_connections(lp);
    bf16_2d_raw_only(lp + "mlp.gate", g_.ne, g_.d);
    bf16_2d_raw_only(lp + "mlp.shared_expert_gate", 1u, g_.d);
    if (linear) {
      const std::string la = lp + "linear_attn.";
      const int32_t rq = stq(la + "in_proj_qkv", g_.d, g_.gdn_conv_dim);
      if (stq(la + "in_proj_z", g_.d, g_.gdn_val_dim) != rq) {
        throw std::runtime_error(lp +
                                 "linear_attn: batched in_proj_qkv/in_proj_z STQ rate mismatch");
      }
      (void)stq(la + "out_proj", g_.gdn_val_dim, g_.d);
      affine(la + "in_proj_a", g_.gdn_nv, g_.d);
      affine(la + "in_proj_b", g_.gdn_nv, g_.d);
      conv1d(la + "conv1d.weight", g_.gdn_conv_dim, g_.gdn_ck);
      bf16_1d(la + "A_log", g_.gdn_nv);
      bf16_1d(la + "dt_bias", g_.gdn_nv);
      bf16_1d(la + "norm.weight", g_.gdn_dv);
    } else {
      self_attn(lp + "self_attn.", true);
    }
    if (ple) {
      // Both PLE projections run `launch_affine8_gemv_pair_m` with K = ple_dim (BF16 or affine-8 rows).
      if (!ple_a8::gemv_k_ok(g_.ple_dim)) {
        throw std::runtime_error(lp + "ple: ple_embed_dim " + std::to_string(g_.ple_dim) +
                                 " must be a non-zero multiple of " +
                                 std::to_string(ple_a8::kGemvKAlign) +
                                 " (PLE projection GEMV row width)");
      }
      affine(lp + "ple.key_proj", g_.h_dim, g_.ple_dim);
      affine(lp + "ple.value_proj", g_.d, g_.ple_dim);
      bf16_1d(lp + "ple.norm_key.weight", g_.h_dim);
      bf16_1d(lp + "ple.norm_query.weight", g_.h_dim);
      bf16_1d(lp + "ple.norm_conv.weight", g_.h_dim);
      conv1d(lp + "ple.conv1d.weight", g_.h_dim, g_.ple_ck);
    }
    shared_expert(lp);
    const std::string sw = lp + "mlp.switch_mlp.";
    uint32_t gi = 0u, loaded = 0u;
    while (idx_.has(sw + "gate_proj.g" + std::to_string(gi) + ".trellis")) {
      loaded = add_moe_group_experts(
          loaded, moe_group(sw, ".g" + std::to_string(gi)), g_.ne,
          "MoE expert count exceeds num_experts at layer " + std::to_string(l));
      ++gi;
    }
    if (idx_.has(sw + "up_proj.g" + std::to_string(gi) + ".trellis") ||
        idx_.has(sw + "down_proj.g" + std::to_string(gi) + ".trellis")) {
      throw std::runtime_error("MoE group count mismatch between gate/up/down at layer " +
                               std::to_string(l));
    }
    if (loaded != g_.ne)
      throw std::runtime_error("MoE expert count mismatch at layer " + std::to_string(l));
    return a8;
  }
  void mtp_head(bool hc_splitk) {
    const std::string P = kMtpPrefix;
    bf16_1d(P + "pre_fc_norm_embedding.weight", g_.d);
    bf16_1d(P + "pre_fc_norm_hidden.weight", g_.h_dim);
    (void)affine_hc(P + "fc_embedding", g_.d, g_.d);
    (void)affine_hc(P + "fc_hidden", g_.d, g_.d);
    bf16_1d(P + "hyper_connection_mixer.hc_norm.weight", g_.h_dim);
    bool a8 = affine_hc(P + "hyper_connection_mixer.input_mix_weight_down", g_.hc_lr, g_.h_dim);
    a8 = affine_hc(P + "hyper_connection_mixer.input_mix_weight_up", g_.h_dim, g_.hc_lr) && a8;
    const std::string LP = P + "layers.0.";
    a8 = hyper_connections(LP) && a8;
    if (hc_splitk && !a8)
      throw std::runtime_error(
          "ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64 MTP HC linears");
    self_attn(LP + "self_attn.", false);
    bf16_2d_raw_only(LP + "mlp.gate", g_.ne, g_.d);
    bf16_2d_raw_only(LP + "mlp.shared_expert_gate", 1u, g_.d);
    shared_expert(LP);
    const std::string sw = LP + "mlp.switch_mlp.";
    uint32_t loaded = 0u;
    if (idx_.has(sw + "gate_proj.trellis")) {
      loaded = moe_group(sw, "");
    } else {
      uint32_t gi = 0u;
      for (; idx_.has(sw + "gate_proj.g" + std::to_string(gi) + ".trellis"); ++gi) {
        loaded = add_moe_group_experts(loaded, moe_group(sw, ".g" + std::to_string(gi)), g_.ne,
                                       "MTP switch_mlp expert count exceeds num_experts");
      }
      if (idx_.has(sw + "up_proj.g" + std::to_string(gi) + ".trellis") ||
          idx_.has(sw + "down_proj.g" + std::to_string(gi) + ".trellis")) {
        throw std::runtime_error("MTP switch_mlp group count mismatch between gate/up/down");
      }
    }
    if (loaded != g_.ne) {
      throw std::runtime_error("MTP switch_mlp expert count mismatch (" + std::to_string(loaded) +
                               " vs " + std::to_string(g_.ne) + ")");
    }
  }

  const Idx& idx_;
  const Dims& g_;
};

template <class V, class Idx, class Dims>
bool preflight_bundle(const Idx& idx, const Dims& g, uint32_t nl, const uint8_t* is_linear,
                      const uint8_t* has_ple, const InitEnv& env) {
  return BundlePreflight<V, Idx, Dims>(idx, g).run(nl, is_linear, has_ple, env);
}

}  // namespace w6pre
