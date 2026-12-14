// Wave 6 Astra R6 0-GPU checks: the host-only create preflight (`w6pre::BundlePreflight`, real code, fake index /
// validators) finds every missing required tensor (each layer, trunk head, optional MTP head) and every option
// conflict BEFORE the deferred drain and the first device selection (0 device calls, queue unchanged); explicit
// `ERALLM_CUDA_GRAPH=1` + `ERALLM_CUDA_PROFILE=1` is rejected while unset GRAPH + PROFILE selects eager; a failed
// create's engine is freed only on its own device by the real `UnwindDeleter` / `dispose_on_unwind` (or queued when
// that device cannot be selected), the caller keeps its device and the create error is preserved. The linked build
// (`ERALLM_TEST_LINK_CABI`) repeats the incomplete-bundle and GRAPH + PROFILE checks against the real create.
#pragma once

// clang-format off
#include "test_wave6_r5_ref.h"
#include "wave6_preflight.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6r6_test {

#define W6R6_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r6: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using w6r5_test::Dev5;
using w6r5_test::Eng5;
using w6r5_test::Queue5;

struct FakeTv {};
struct FakeQuant {
  int32_t bits = 8;
  int32_t group_size = 64;
};
// Same contract as `erallm::BundleTensorIndex`: `get` throws "missing tensor in bundle view: '<key>'".
struct FakeIdx {
  std::set<std::string> names;
  FakeTv tv;
  bool has(const std::string& k) const { return names.count(k) != 0u; }
  bool has_prefix(const std::string& p) const {
    const auto it = names.lower_bound(p);
    return it != names.end() && it->compare(0u, p.size(), p) == 0;
  }
  const FakeTv& get(const std::string& k) const {
    if (!has(k)) throw std::runtime_error("missing tensor in bundle view: '" + k + "'");
    return tv;
  }
  FakeQuant quant_for(const std::string&) const { return FakeQuant{}; }
};
struct FakeDims {
  uint32_t d = 256, hc = 4, h_dim = 1024, hc_lr = 64, moe_i = 256, ne = 4;
  uint32_t gdn_conv_dim = 512, gdn_val_dim = 256, gdn_nv = 4, gdn_ck = 4, gdn_dv = 64;
  uint32_t qsa_nq = 4, qsa_nkv = 1, qsa_hd = 64, idx_nh = 2, idx_nkv = 1, idx_hd = 64;
  uint32_t ple_dim = 128, ple_ck = 4, vocab_size = 1024;
};
// Shape checks always pass (shape validation itself is covered by the real-validator tests); every MoE group holds
// all `ne` experts; `rate_mismatch_key` makes that one STQ base report another rate.
struct FakeV {
  static const char*& rate_mismatch_key() {
    static const char* k = nullptr;
    return k;
  }
  static void bf16_1d(const FakeTv&, const char*, uint32_t) {}
  static void bf16_2d(const FakeTv&, const char*, uint32_t, uint32_t) {}
  static void conv1d(const FakeTv&, const char*, uint32_t, uint32_t) {}
  static uint32_t affine(const FakeTv&, const FakeTv&, const FakeTv&, int32_t, int32_t, const char*,
                         uint32_t, uint32_t cols) {
    return cols;
  }
  static int32_t stq(const FakeTv&, const FakeTv&, const FakeTv&, const char* base, uint32_t,
                     uint32_t) {
    return (rate_mismatch_key() != nullptr && std::strcmp(base, rate_mismatch_key()) == 0) ? 3 : 2;
  }
  static uint32_t moe(const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&,
                      const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&, uint32_t,
                      uint32_t) {
    return FakeDims{}.ne;
  }
};

constexpr uint32_t kNl = 2u;
const uint8_t kLinear[kNl] = {1u, 0u};  // layer 0 GDN, layer 1 QSA
const uint8_t kPle[kNl] = {0u, 1u};
const char* const kMtpProbe = "language_model.mtp.pre_fc_norm_embedding.weight";

inline bool preflight(const FakeIdx& idx) {
  return w6pre::preflight_bundle<FakeV>(idx, FakeDims{}, kNl, kLinear, kPle,
                                        w6pre::read_init_env());
}

// Affine-or-raw sites (`BundlePreflight::affine` / `affine_hc`): a lone `{base}.weight` reads as raw BF16, so the
// legacy discovery adds the full affine triple when one of these `.weight` keys is reported missing.
inline bool is_affine_site_weight(const std::string& k) {
  static const char* const kSites[] = {"input_mix_weight_down.weight",
                                       "input_mix_weight_up.weight",
                                       "in_proj_a.weight",
                                       "in_proj_b.weight",
                                       "ple.key_proj.weight",
                                       "ple.value_proj.weight",
                                       "fc_embedding.weight",
                                       "fc_hidden.weight"};
  for (const char* s : kSites) {
    const size_t n = std::strlen(s);
    if (k.size() >= n && k.compare(k.size() - n, n, s) == 0) return true;
  }
  return false;
}

// Discovers the complete required tensor set: seeds the group-probe keys, then adds each reported missing tensor.
// `raw_affine_sites`: affine-or-raw sites stay a lone raw BF16 `{base}.weight` (Recipe B) instead of the affine triple.
inline bool discover_full_bundle(bool with_mtp, FakeIdx& idx, bool raw_affine_sites = false) {
  idx.names.clear();
  for (uint32_t l = 0u; l < kNl; ++l) {
    idx.names.insert("language_model.model.layers." + std::to_string(l) +
                     ".mlp.switch_mlp.gate_proj.g0.trellis");
  }
  if (with_mtp) {
    idx.names.insert(kMtpProbe);
    idx.names.insert("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.trellis");
  }
  for (int i = 0; i < 1000; ++i) {
    try {
      return preflight(idx) == with_mtp;
    } catch (const std::runtime_error& e) {
      const char* m = std::strstr(e.what(), "missing tensor in bundle view: '");
      if (m == nullptr) return false;
      std::string k(m + std::strlen("missing tensor in bundle view: '"));
      if (k.empty() || k.back() != '\'') return false;
      k.pop_back();
      idx.names.insert(k);
      if (!raw_affine_sites && is_affine_site_weight(k)) {
        const std::string base = k.substr(0u, k.size() - std::strlen(".weight"));
        idx.names.insert(base + ".scales");
        idx.names.insert(base + ".biases");
      }
    }
  }
  return false;
}

// Runs the create mirror with the preflight on `idx`; expects `want` in the error, 0 device calls, queue unchanged.
inline bool create_rejected(Queue5& q, const FakeIdx& idx, const char* want) {
  static const int kView = 1;
  char err[512];
  const size_t pend = q.pending();
  const int queued_dtors = Eng5::dtors_by_id()[1];
  Dev5::reset_counters();
  Eng5* made = w6r5_test::create5(q, &kView, 2, [&] { (void)preflight(idx); }, err, sizeof(err));
  if (made != nullptr) w6r5_test::destroy5(q, made);
  W6R6_REQUIRE(made == nullptr && std::strstr(err, want) != nullptr);
  W6R6_REQUIRE(Dev5::calls() == 0 && q.pending() == pend && Eng5::dtors_by_id()[1] == queued_dtors);
  return true;
}

// ---- Major 1: incomplete bundle / every required tensor / option conflicts: rejected before drain and device -----
inline bool test_preflight_before_drain() {
  Queue5 q;
  w6r5_test::reset_engines();
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;
  q.retain(new Eng5(1, 3));  // selectable: any drain WOULD tear it down
  FakeIdx dummy;
  dummy.names.insert("dummy");  // the linked suite's incomplete bundle
  W6R6_REQUIRE(create_rejected(
      q, dummy, "'language_model.model.layers.0.attn_hyper_connection.hc_norm.weight'"));
  FakeIdx full, full_mtp;
  W6R6_REQUIRE(discover_full_bundle(false, full) && discover_full_bundle(true, full_mtp));
  W6R6_REQUIRE(full.names.size() > 100u && full_mtp.names.size() > full.names.size() + 50u);
  for (const std::string& k : full_mtp.names) {  // drop each required tensor once
    if (k.find(".switch_mlp.gate_proj.g0.trellis") != std::string::npos ||
        k.find("mtp.layers.0.mlp.switch_mlp.gate_proj.trellis") != std::string::npos) {
      continue;  // group probes: dropping one is a group-count mismatch, checked below (and in r7)
    }
    FakeIdx cut = full_mtp;
    cut.names.erase(k);
    W6R6_REQUIRE(create_rejected(q, cut, ("'" + k + "'").c_str()));
  }
  FakeIdx no_group = full;
  no_group.names.erase("language_model.model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis");
  W6R6_REQUIRE(
      create_rejected(q, no_group, "MoE group count mismatch between gate/up/down at layer 1"));
  FakeV::rate_mismatch_key() = "language_model.model.layers.0.linear_attn.in_proj_z";
  const bool rate_rejected = create_rejected(q, full, "in_proj_qkv/in_proj_z STQ rate mismatch");
  FakeV::rate_mismatch_key() = nullptr;
  W6R6_REQUIRE(rate_rejected);
  // `ERALLM_CUDA_MTP_GRAPH=1` vs a missing MTP head, MAX_DRAFTS=1, graphs off, profiling: all host-only rejects.
  W6R6_REQUIRE(setenv("ERALLM_CUDA_MTP_GRAPH", "1", 1) == 0);
  W6R6_REQUIRE(create_rejected(q, full, "the MTP head is inactive"));
  const char* conflicts[][3] = {{"ERALLM_CUDA_MTP_MAX_DRAFTS", "1", "no chain step"},
                                {"ERALLM_CUDA_GRAPH", "0", "CUDA graphs are disabled"},
                                {"ERALLM_CUDA_PROFILE", "1", "ERALLM_CUDA_PROFILE=1 forces eager"},
                                {"ERALLM_CUDA_MTP", "0", "the MTP head is inactive"}};
  for (const auto& c : conflicts) {
    W6R6_REQUIRE(setenv(c[0], c[1], 1) == 0);
    const bool ok = create_rejected(q, full_mtp, c[2]);
    W6R6_REQUIRE(unsetenv(c[0]) == 0 && ok);
  }
  W6R6_REQUIRE(preflight(
      full_mtp));  // MTP_GRAPH=1 with an active head and default graphs / drafts: accepted
  W6R6_REQUIRE(unsetenv("ERALLM_CUDA_MTP_GRAPH") == 0 && !preflight(full) && preflight(full_mtp));
  W6R6_REQUIRE(q.pending() == 1u && Eng5::dtors_by_id()[1] == 0 && Eng5::off_device_dtors() == 0);
  W6R6_REQUIRE(q.drain(w6r5_test::teardown5).destroyed == 1u && Dev5::cur() == 0);
  return true;
}

// ---- Major 3: explicit GRAPH=1 + PROFILE=1 rejected (0 device calls); unset / "" / 0 GRAPH + PROFILE=1 -> eager -----
inline bool test_graph_profile_conflict() {
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  bool threw = false;
  try {
    (void)w6pre::resolve_cuda_graph("1", true);
  } catch (const std::runtime_error& e) {
    threw = std::strstr(e.what(), "ERALLM_CUDA_GRAPH=1 conflicts with ERALLM_CUDA_PROFILE=1") !=
            nullptr;
  }
  W6R6_REQUIRE(threw && !w6pre::resolve_cuda_graph(nullptr, true) &&
               !w6pre::resolve_cuda_graph("", true));
  W6R6_REQUIRE(!w6pre::resolve_cuda_graph("0", true) && w6pre::resolve_cuda_graph("1", false));
  W6R6_REQUIRE(w6pre::resolve_cuda_graph(nullptr, false) && !w6pre::resolve_cuda_graph("0", false));
  Queue5 q;
  w6r5_test::reset_engines();
  Dev5::cur() = 0;
  q.retain(new Eng5(1, 3));
  FakeIdx full;
  W6R6_REQUIRE(discover_full_bundle(false, full));
  W6R6_REQUIRE(setenv("ERALLM_CUDA_PROFILE", "1", 1) == 0 &&
               setenv("ERALLM_CUDA_GRAPH", "1", 1) == 0);
  const bool rejected =
      create_rejected(q, full, "ERALLM_CUDA_GRAPH=1 conflicts with ERALLM_CUDA_PROFILE=1");
  W6R6_REQUIRE(unsetenv("ERALLM_CUDA_GRAPH") == 0 && rejected);
  const w6pre::InitEnv eager = w6pre::read_init_env();  // unset GRAPH + PROFILE=1: accepted, eager
  W6R6_REQUIRE(eager.profile && !eager.cuda_graph);
  static const int kView = 1;
  char err[256];
  Eng5* made = w6r5_test::create5(q, &kView, 2, [&] { (void)preflight(full); }, err, sizeof(err));
  W6R6_REQUIRE(unsetenv("ERALLM_CUDA_PROFILE") == 0);
  W6R6_REQUIRE(made != nullptr && err[0] == '\0' && Dev5::cur() == 0 && q.pending() == 0u);
  w6r5_test::destroy5(q, made);
  const w6pre::InitEnv deflt = w6pre::read_init_env();
  W6R6_REQUIRE(!deflt.profile && deflt.cuda_graph && Eng5::off_device_dtors() == 0);
  return true;
}

// ---- Major 2: device-aware owner: caller device 0, engine device 2, `finish()` throws after a failed exit `get` ----
inline bool test_unwind_owner_frees_on_engine_device() {
  static const int kView = 1;
  Queue5 q;
  char err[256];
  w6r5_test::reset_engines();
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;
  w6guard::tl_device_restore_failed() = false;
  Dev5::reset_counters();
  // (a) exit `get` fails, the repair selects device 0, `finish()` throws: the engine is deleted on device 2.
  auto fail_exit_get = [](Eng5&) { Dev5::fail_gets() = 1; };
  Eng5* made = w6r5_test::create5_with(q, &kView, 2, [] {}, fail_exit_get, err, sizeof(err));
  W6R6_REQUIRE(made == nullptr &&
               std::strstr(err, "verifying / restoring the caller's CUDA device failed") !=
                   nullptr);
  W6R6_REQUIRE(std::strstr(err, "fake get error") != nullptr &&
               std::strstr(err, "also failed") == nullptr);
  W6R6_REQUIRE(Eng5::dtors_by_id()[7] == 1 && Eng5::off_device_dtors() == 0 &&
               Dev5::sets_to()[2] == 2);
  W6R6_REQUIRE(Dev5::cur() == 0 && q.pending() == 0u && Dev5::fail_gets() == 0);
  // (b) same, but device 2 can no longer be selected: nothing destroyed (0 destructors on device 0), queued.
  auto fail_exit_and_dev2 = [](Eng5&) {
    Dev5::fail_gets() = 1;
    Dev5::fail_set_to() = 2;
  };
  w6r5_test::reports() = 0;
  made = w6r5_test::create5_with(q, &kView, 2, [] {}, fail_exit_and_dev2, err, sizeof(err));
  Dev5::fail_set_to() = -1;
  W6R6_REQUIRE(made == nullptr && std::strstr(err, "fake get error") != nullptr);
  W6R6_REQUIRE(Eng5::dtors_by_id()[7] == 1 && Eng5::off_device_dtors() == 0 && q.pending() == 1u);
  W6R6_REQUIRE(Dev5::cur() == 0 &&
               w6r5_test::reports() == 2);  // selection failure + "teardown deferred"
  W6R6_REQUIRE(q.drain(w6r5_test::teardown5).destroyed == 1u && Eng5::dtors_by_id()[7] == 2);
  W6R6_REQUIRE(Eng5::off_device_dtors() == 0 && Dev5::cur() == 0 && q.pending() == 0u);
  // (c) init throws after device 2 was selected: deleted on device 2, the init error is reported unchanged.
  made = w6r5_test::create5_with(
      q, &kView, 2, [] {}, [](Eng5&) { throw std::runtime_error("upload failed"); }, err,
      sizeof(err));
  W6R6_REQUIRE(made == nullptr && std::strcmp(err, "upload failed") == 0);
  W6R6_REQUIRE(Eng5::dtors_by_id()[7] == 3 && Eng5::off_device_dtors() == 0 && Dev5::cur() == 0);
  // (d) the caller-device restore after the unwind deletion fails: the original error is kept, the failure appended.
  auto fail_exit_then_restore = [](Eng5&) {
    Dev5::fail_gets() = 1;  // `finish()` throws after its repairing set(0) succeeded
    Eng5::fail_set_to_on_dtor() =
        0;  // then set(0) fails right after the engine was deleted on device 2
  };
  made = w6r5_test::create5_with(q, &kView, 2, [] {}, fail_exit_then_restore, err, sizeof(err));
  Dev5::fail_set_to() = -1;
  W6R6_REQUIRE(made == nullptr && std::strstr(err, "fake get error") != nullptr);
  W6R6_REQUIRE(std::strstr(err, "; restoring the caller's CUDA device also failed") != nullptr);
  W6R6_REQUIRE(Eng5::dtors_by_id()[7] == 4 && Eng5::off_device_dtors() == 0 && Dev5::cur() == 2);
  W6R6_REQUIRE(!w6guard::tl_device_restore_failed());  // consumed by the error formatter
  Dev5::cur() = 0;
  return true;
}

// Linked: the real create runs the whole host-only preflight before its drain and first device selection.
template <class MakeView, class CreateFn, class DestroyFn>
inline bool run_linked(MakeView mk_view, CreateFn p_create, DestroyFn p_destroy) {
  W6R6_REQUIRE(w6r5_test::run_linked_create_order(mk_view, p_create, p_destroy));
#if defined(ERALLM_TEST_LINK_CABI)
  ErallmCudaEngine* queued = erallm::create_uninit_engine_for_0gpu_test(128, 0);
  erallm::retain_deferred_for_0gpu_test(queued);
  const size_t pend = erallm::deferred_pending_for_0gpu_test();
  const uint64_t d0 = erallm::deferred_drains_for_0gpu_test();
  const uint64_t c0 = erallm::device_api_calls_for_0gpu_test();
  const char* cases[][4] = {
      {nullptr, nullptr, nullptr,
       "'language_model.model.layers.0.attn_hyper_connection.hc_norm.weight'"},
      {"ERALLM_CUDA_PROFILE", "1", nullptr,
       "'language_model.model.layers.0.attn_hyper_connection.hc_norm.weight'"},
      {"ERALLM_CUDA_PROFILE", "1", "1", "ERALLM_CUDA_GRAPH=1 conflicts with ERALLM_CUDA_PROFILE=1"},
  };
  for (const auto& c : cases) {
    if (c[0] != nullptr) W6R6_REQUIRE(setenv(c[0], c[1], 1) == 0);
    if (c[2] != nullptr) W6R6_REQUIRE(setenv("ERALLM_CUDA_GRAPH", c[2], 1) == 0);
    const auto v = mk_view(4096);  // the incomplete "dummy"-only bundle
    char err[512] = {};
    auto* eng = p_create(&v, err, sizeof(err));
    W6R6_REQUIRE(unsetenv("ERALLM_CUDA_PROFILE") == 0 && unsetenv("ERALLM_CUDA_GRAPH") == 0);
    if (eng != nullptr) p_destroy(eng);
    W6R6_REQUIRE(eng == nullptr && std::strstr(err, c[3]) != nullptr);
    W6R6_REQUIRE(erallm::deferred_drains_for_0gpu_test() == d0 &&
                 erallm::device_api_calls_for_0gpu_test() == c0);
    W6R6_REQUIRE(erallm::deferred_pending_for_0gpu_test() == pend);
  }
  p_destroy(
      nullptr);  // control: the destroy drain frees the queued (uninitialized) engine with 0 device calls
  W6R6_REQUIRE(erallm::deferred_drains_for_0gpu_test() == d0 + 1u &&
               erallm::deferred_pending_for_0gpu_test() == pend - 1u);
  W6R6_REQUIRE(erallm::device_api_calls_for_0gpu_test() == c0);
#endif
  return true;
}

inline bool run_all_wave6_r6_tests() {
  return test_preflight_before_drain() && test_graph_profile_conflict() &&
         test_unwind_owner_frees_on_engine_device();
}

#undef W6R6_REQUIRE

}  // namespace w6r6_test
