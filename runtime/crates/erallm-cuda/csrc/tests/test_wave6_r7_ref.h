// Wave 6 Astra R7 0-GPU checks (real `w6pre::BundlePreflight` / `w6frt1` policy code, fake index / validators, the
// r5 create mirror with a queued selectable engine): (1) a partial MTP head (any `language_model.mtp.` key present,
// e.g. 69 keys without `pre_fc_norm_embedding.weight`) fails create with a missing-tensor error, 0 device calls and
// an unchanged queue; (2) grouped MoE counts summing to 2^32 + num_experts (trunk and MTP) fail before the drain,
// and `add_moe_group_experts` (shared with both loaders, called before any upload) never wraps; (3)
// `ERALLM_CUDA_FRT1_DRAFT` is parsed once (Auto / Off / On); explicit `1` rejects an ineligible config in the host
// preflight and propagates an FRT1 init failure, while unset (Auto) skips / falls back. The linked build repeats the
// strict FRT1 env parse against the real create.
#pragma once

// clang-format off
#include "test_wave6_r6_ref.h"
#include "wave6_frt1_policy.h"
#include "wave6_preflight.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
// clang-format on

namespace w6r7_test {

#define W6R7_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r7: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using w6r5_test::Dev5;
using w6r5_test::Eng5;
using w6r5_test::Queue5;
using w6r6_test::FakeDims;
using w6r6_test::FakeIdx;
using w6r6_test::FakeTv;

// FakeV with a scripted MoE expert-count sequence (`plan`, then `ne`) and a scripted lm_head STQ rate.
struct FakeVW : w6r6_test::FakeV {
  static std::vector<uint32_t>& plan() {
    static std::vector<uint32_t> p;
    return p;
  }
  static size_t& next() {
    static size_t n = 0u;
    return n;
  }
  static int32_t& lm_rate() {
    static int32_t r = 2;
    return r;
  }
  static uint32_t moe(const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&,
                      const FakeTv&, const FakeTv&, const FakeTv&, const FakeTv&, uint32_t,
                      uint32_t) {
    return next() < plan().size() ? plan()[next()++] : FakeDims{}.ne;
  }
  static int32_t stq(const FakeTv&, const FakeTv&, const FakeTv&, const char* base, uint32_t,
                     uint32_t) {
    return std::strcmp(base, "language_model.lm_head") == 0 ? lm_rate() : 2;
  }
};

inline bool preflight_w(const FakeIdx& idx) {
  FakeVW::next() = 0u;
  return w6pre::preflight_bundle<FakeVW>(idx, FakeDims{}, w6r6_test::kNl, w6r6_test::kLinear,
                                         w6r6_test::kPle, w6pre::read_init_env());
}

// The r6 create mirror with `preflight_w`: expects `want` in the error, 0 device calls, queue unchanged.
inline bool rejected(Queue5& q, const FakeIdx& idx, const char* want) {
  static const int kView = 1;
  char err[512];
  const size_t pend = q.pending();
  const int queued_dtors = Eng5::dtors_by_id()[1];
  Dev5::reset_counters();
  Eng5* made = w6r5_test::create5(q, &kView, 2, [&] { (void)preflight_w(idx); }, err, sizeof(err));
  if (made != nullptr) w6r5_test::destroy5(q, made);
  W6R7_REQUIRE(made == nullptr && std::strstr(err, want) != nullptr);
  W6R7_REQUIRE(Dev5::calls() == 0 && q.pending() == pend && Eng5::dtors_by_id()[1] == queued_dtors);
  return true;
}

inline size_t count_prefix(const FakeIdx& idx, const std::string& p) {
  size_t n = 0u;
  for (const std::string& k : idx.names) n += k.compare(0u, p.size(), p) == 0 ? 1u : 0u;
  return n;
}

// Rewrites one switch_mlp (single group `""` or `.g0`) into groups `.g0 .. .g<n-1>`.
inline void regroup(FakeIdx& idx, const std::string& sw, const std::string& from, uint32_t n) {
  for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
    for (const char* part : {".trellis", ".suh", ".svh"}) {
      idx.names.erase(sw + p + from + part);
      for (uint32_t g = 0u; g < n; ++g) idx.names.insert(sw + p + ".g" + std::to_string(g) + part);
    }
  }
}

inline bool begin(Queue5& q) {
  w6r5_test::reset_engines();
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;
  q.retain(new Eng5(1, 3));  // selectable: any drain WOULD tear it down
  FakeVW::plan().clear();
  FakeVW::lm_rate() = 2;
  return true;
}

inline bool end(Queue5& q) {
  FakeVW::plan().clear();
  FakeVW::lm_rate() = 2;
  W6R7_REQUIRE(q.pending() == 1u && Eng5::dtors_by_id()[1] == 0 && Eng5::off_device_dtors() == 0);
  W6R7_REQUIRE(q.drain(w6r5_test::teardown5).destroyed == 1u && Dev5::cur() == 0);
  return true;
}

// ---- Major 1: a partial MTP head (any `language_model.mtp.` key) is validated as a whole, never skipped ----------
inline bool test_partial_mtp_head() {
  Queue5 q;
  W6R7_REQUIRE(begin(q));
  FakeIdx full, full_mtp;
  W6R7_REQUIRE(w6r6_test::discover_full_bundle(false, full) &&
               w6r6_test::discover_full_bundle(true, full_mtp));
  W6R7_REQUIRE(count_prefix(full_mtp, w6pre::kMtpPrefix) == 70u &&
               count_prefix(full, w6pre::kMtpPrefix) == 0u);
  FakeIdx cut = full_mtp;
  cut.names.erase(w6r6_test::kMtpProbe);
  W6R7_REQUIRE(count_prefix(cut, w6pre::kMtpPrefix) == 69u && w6pre::mtp_head_present(cut));
  W6R7_REQUIRE(rejected(
      q, cut, "missing tensor in bundle view: 'language_model.mtp.pre_fc_norm_embedding.weight'"));
  FakeIdx stray = full;  // one stray MTP key, no head: still a (partial) head
  stray.names.insert("language_model.mtp.layers.0.self_attn.q_norm.weight");
  W6R7_REQUIRE(rejected(q, stray, "'language_model.mtp.pre_fc_norm_embedding.weight'"));
  FakeIdx no_sw = full_mtp;  // the single-group probe missing and no `.g<i>` groups: 0 experts
  no_sw.names.erase("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.trellis");
  W6R7_REQUIRE(rejected(q, no_sw, "MTP switch_mlp expert count mismatch (0 vs 4)"));
  W6R7_REQUIRE(setenv("ERALLM_CUDA_MTP", "0", 1) ==
               0);  // MTP off: MTP keys are ignored (head not loaded)
  const bool off_ok = !preflight_w(cut) && !preflight_w(full_mtp);
  W6R7_REQUIRE(unsetenv("ERALLM_CUDA_MTP") == 0 && off_ok);
  W6R7_REQUIRE(preflight_w(full_mtp) && !preflight_w(full));
  return end(q);
}

// ---- Major 2: grouped expert counts are bounded per group before each addition (no uint32_t wraparound) ----------
inline bool test_moe_group_no_wrap() {
  constexpr uint32_t kHalf = 0x80000000u;
  const uint32_t ne = FakeDims{}.ne;
  W6R7_REQUIRE(static_cast<uint32_t>(kHalf + kHalf + ne) ==
               ne);  // the unchecked sum wraps onto num_experts
  bool threw = false;
  try {
    (void)w6pre::add_moe_group_experts(0u, kHalf, ne, "wrap");
  } catch (const std::runtime_error& e) {
    threw = std::strcmp(e.what(), "wrap") == 0;
  }
  W6R7_REQUIRE(threw);
  const uint32_t bad[][2] = {{0u, 0xFFFFFFFFu}, {3u, 2u}, {ne + 1u, 0u}, {1u, 0xFFFFFFFFu}};
  for (const auto& b : bad) {
    threw = false;
    try {
      (void)w6pre::add_moe_group_experts(b[0], b[1], ne, "x");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    W6R7_REQUIRE(threw);
  }
  W6R7_REQUIRE(w6pre::add_moe_group_experts(2u, 2u, ne, "x") == ne &&
               w6pre::add_moe_group_experts(ne, 0u, ne, "x") == ne);
  Queue5 q;
  W6R7_REQUIRE(begin(q));
  FakeIdx full_mtp;
  W6R7_REQUIRE(w6r6_test::discover_full_bundle(true, full_mtp));
  // MTP head with groups g0..g2 counting 2^31, 2^31, ne (trunk layers 0 / 1 hold ne each).
  FakeIdx mtp3 = full_mtp;
  regroup(mtp3, "language_model.mtp.layers.0.mlp.switch_mlp.", "", 3u);
  FakeVW::plan() = {ne, ne, kHalf, kHalf, ne};
  W6R7_REQUIRE(rejected(q, mtp3, "MTP switch_mlp expert count exceeds num_experts"));
  FakeVW::plan() = {ne, ne, 1u,
                    0xFFFFFFFFu};  // 1 + (2^32 - 1) wraps to 0 before the trailing groups
  W6R7_REQUIRE(rejected(q, mtp3, "MTP switch_mlp expert count exceeds num_experts"));
  FakeVW::plan() = {ne, ne, 1u, 1u, 2u};  // control: valid 3-group split
  W6R7_REQUIRE(preflight_w(mtp3));
  // Trailing up_proj / down_proj group mismatch in MTP must fail at host preflight before GPU alloc.
  FakeIdx mtp_extra_up = mtp3;
  mtp_extra_up.names.insert("language_model.mtp.layers.0.mlp.switch_mlp.up_proj.g3.trellis");
  FakeVW::plan() = {ne, ne, 1u, 1u, 2u};
  W6R7_REQUIRE(
      rejected(q, mtp_extra_up, "MTP switch_mlp group count mismatch between gate/up/down"));
  FakeIdx mtp_extra_dn = mtp3;
  mtp_extra_dn.names.insert("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.g3.trellis");
  FakeVW::plan() = {ne, ne, 1u, 1u, 2u};
  W6R7_REQUIRE(
      rejected(q, mtp_extra_dn, "MTP switch_mlp group count mismatch between gate/up/down"));
  // Trunk layer 1 with groups g0..g2 counting 2^31, 2^31, ne.
  FakeIdx trunk3 = full_mtp;
  regroup(trunk3, "language_model.model.layers.1.mlp.switch_mlp.", ".g0", 3u);
  FakeVW::plan() = {ne, kHalf, kHalf, ne};
  W6R7_REQUIRE(rejected(q, trunk3, "MoE expert count exceeds num_experts at layer 1"));
  FakeVW::plan() = {ne, 2u, 1u, 1u};
  W6R7_REQUIRE(preflight_w(trunk3));
  return end(q);
}

// ---- Major 3: `ERALLM_CUDA_FRT1_DRAFT` parsed once; explicit 1 fails fast, unset (Auto) skips / falls back ----------
inline bool test_frt1_explicit_vs_auto() {
  using w6env::Tri;
  W6R7_REQUIRE(w6env::parse_tri01("X", nullptr) == Tri::Auto &&
               w6env::parse_tri01("X", "") == Tri::Auto);
  W6R7_REQUIRE(w6env::parse_tri01("X", "0") == Tri::Off && w6env::parse_tri01("X", "1") == Tri::On);
  for (const char* bad : {"2", "on", " 1", "1 ", "01", "true"}) {
    bool threw = false;
    try {
      (void)w6env::parse_tri01("X", bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    W6R7_REQUIRE(threw);
  }
  W6R7_REQUIRE(w6pre::read_init_env().frt1_draft == Tri::Auto);
  W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "0", 1) == 0 &&
               w6pre::read_init_env().frt1_draft == Tri::Off);
  W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "1", 1) == 0 &&
               w6pre::read_init_env().frt1_draft == Tri::On);
  W6R7_REQUIRE(unsetenv("ERALLM_CUDA_FRT1_DRAFT") == 0);
  Queue5 q;
  W6R7_REQUIRE(begin(q));
  FakeIdx full, full_mtp;
  W6R7_REQUIRE(w6r6_test::discover_full_bundle(false, full) &&
               w6r6_test::discover_full_bundle(true, full_mtp));
  // Explicit 1: an incompatible lm_head rate or an inactive MTP head fails in the host preflight (0 device calls).
  W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "1", 1) == 0);
  bool ok = rejected(
      q, full_mtp,
      "ERALLM_CUDA_FRT1_DRAFT=1 but FRT1 cannot run: language_model.lm_head STQ rate is 2");
  FakeVW::lm_rate() = w6frt1::kRequiredLmRate;
  ok = ok &&
       rejected(q, full, "ERALLM_CUDA_FRT1_DRAFT=1 but FRT1 cannot run: the MTP head is inactive");
  ok = ok && preflight_w(full_mtp);  // eligible (rate 96, d 256, vocab 1024): accepted
  W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "yes", 1) == 0);
  ok = ok && rejected(q, full_mtp,
                      "ERALLM_CUDA_FRT1_DRAFT must be unset, empty, \"0\" or \"1\" (got \"yes\")");
  W6R7_REQUIRE(unsetenv("ERALLM_CUDA_FRT1_DRAFT") == 0 && ok);
  FakeVW::lm_rate() =
      2;  // unset (Auto) / 0: the incompatible rate is accepted (FRT1 init skips it)
  W6R7_REQUIRE(preflight_w(full_mtp) && !preflight_w(full));
  W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "0", 1) == 0);
  ok = preflight_w(full_mtp);
  W6R7_REQUIRE(unsetenv("ERALLM_CUDA_FRT1_DRAFT") == 0 && ok);
  W6R7_REQUIRE(end(q));
  // The FRT1 init decision (`should_build`) and build guard (`build_or_fallback`) used by `init_frt1_draft_state`.
  const std::string rate_bad =
      w6frt1::ineligible_reason(true, 2, 256u, 1024u, w6frt1::kMaxVocab, true);
  W6R7_REQUIRE(rate_bad.find("STQ rate is 2") != std::string::npos);
  W6R7_REQUIRE(w6frt1::ineligible_reason(true, 96, 256u, 1024u, w6frt1::kMaxVocab, true).empty());
  W6R7_REQUIRE(!w6frt1::ineligible_reason(true, 96, 200u, 1024u, w6frt1::kMaxVocab, true).empty());
  W6R7_REQUIRE(!w6frt1::ineligible_reason(true, 96, 256u, 1000u, w6frt1::kMaxVocab, true).empty());
  W6R7_REQUIRE(
      !w6frt1::ineligible_reason(true, 96, 256u, w6frt1::kMaxVocab + 128u, w6frt1::kMaxVocab, true)
           .empty());
  W6R7_REQUIRE(!w6frt1::ineligible_reason(true, 96, 256u, 1024u, w6frt1::kMaxVocab, false).empty());
  W6R7_REQUIRE(!w6frt1::should_build(Tri::Auto, rate_bad) &&
               !w6frt1::should_build(Tri::Off, std::string()));
  W6R7_REQUIRE(w6frt1::should_build(Tri::Auto, std::string()) &&
               w6frt1::should_build(Tri::On, std::string()));
  bool threw = false;
  try {
    (void)w6frt1::should_build(Tri::On, rate_bad);
  } catch (const std::runtime_error& e) {
    threw = std::strstr(e.what(), "ERALLM_CUDA_FRT1_DRAFT=1 but FRT1 cannot run") != nullptr;
  }
  W6R7_REQUIRE(threw);
  int releases = 0;
  auto fail_build = [] { throw std::runtime_error("cudaMalloc(frt1 p4): fake out of memory"); };
  auto release = [&] { ++releases; };
  threw = false;
  try {
    (void)w6frt1::build_or_fallback(Tri::On, fail_build,
                                    release);  // explicit 1: propagates, no release / clear
  } catch (const std::runtime_error& e) {
    threw = std::strcmp(e.what(), "cudaMalloc(frt1 p4): fake out of memory") ==
            0;  // rethrown unchanged (R8)
  }
  W6R7_REQUIRE(threw && releases == 0);
  threw = false;
  try {
    (void)w6frt1::build_or_fallback(Tri::On, [] { throw 7; }, release);
  } catch (int v) {
    threw = v == 7;
  }
  W6R7_REQUIRE(threw && releases == 0);
  W6R7_REQUIRE(!w6frt1::build_or_fallback(Tri::Auto, fail_build, release) &&
               releases == 1);  // Auto: falls back
  W6R7_REQUIRE(w6frt1::build_or_fallback(Tri::On, [] {}, release) && releases == 1);
  W6R7_REQUIRE(w6frt1::build_or_fallback(Tri::Auto, [] {}, release) && releases == 1);
  return true;
}

// Linked: the real create parses `ERALLM_CUDA_FRT1_DRAFT` strictly in its host-only preflight (0 device calls).
template <class MakeView, class CreateFn, class DestroyFn>
inline bool run_linked(MakeView mk_view, CreateFn p_create, DestroyFn p_destroy) {
  W6R7_REQUIRE(w6r6_test::run_linked(mk_view, p_create, p_destroy));
#if defined(ERALLM_TEST_LINK_CABI)
  const uint64_t d0 = erallm::deferred_drains_for_0gpu_test();
  const uint64_t c0 = erallm::device_api_calls_for_0gpu_test();
  const char* cases[][2] = {
      {"2", "ERALLM_CUDA_FRT1_DRAFT must be unset, empty, \"0\" or \"1\" (got \"2\")"},
      {"1", "'language_model.model.layers.0.attn_hyper_connection.hc_norm.weight'"}};
  for (const auto& c : cases) {
    W6R7_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", c[0], 1) == 0);
    const auto v = mk_view(4096);  // the incomplete "dummy"-only bundle
    char err[512] = {};
    auto* eng = p_create(&v, err, sizeof(err));
    W6R7_REQUIRE(unsetenv("ERALLM_CUDA_FRT1_DRAFT") == 0);
    if (eng != nullptr) p_destroy(eng);
    W6R7_REQUIRE(eng == nullptr && std::strstr(err, c[1]) != nullptr);
    W6R7_REQUIRE(erallm::deferred_drains_for_0gpu_test() == d0 &&
                 erallm::device_api_calls_for_0gpu_test() == c0);
  }
#endif
  return true;
}

inline bool run_all_wave6_r7_tests() {
  return test_partial_mtp_head() && test_moe_group_no_wrap() && test_frt1_explicit_vs_auto();
}

#undef W6R7_REQUIRE

}  // namespace w6r7_test
