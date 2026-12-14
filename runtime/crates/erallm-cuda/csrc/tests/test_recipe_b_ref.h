// Recipe B 0-GPU preflight checks (real `w6pre::BundlePreflight`, fake index / validators from r6):
// (1) a bundle whose affine-or-raw sites (HC mixers, GDN in_proj_a / b, PLE key / value, MTP fc) are a lone raw BF16
//     `{base}.weight` passes, and each raw site is validated as BF16 [rows, cols];
// (2) the 11 trunk dense suffixes as raw BF16 `{base}.weight` plus an affine-8b/g64 `lm_head` pass; raw trunk is
//     validated as BF16 [N, K]; dropping any required tensor still names it;
// (3) host-only rejects: `ERALLM_CUDA_WAVE5_HC_SPLITK=1` with raw HC, `ERALLM_CUDA_FRT1_DRAFT=1` with an affine
//     lm_head, a GDN qkv / z or QSA q / k / v pair mixing STQ and raw, a shared expert mixing STQ and raw, and an
//     affine dense linear that is not 8-bit / g64;
// (4) conflicting tensor families per linear (STQ + raw / affine companions, STQ at an affine-or-raw site) and a PLE
//     width that the paired PLE GEMV would reject (ple_dim % 8 != 0).
#pragma once

// clang-format off
#include "test_wave6_r6_ref.h"
#include "wave6_preflight.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
// clang-format on

namespace recipe_b_test {

#define RB_REQUIRE(cond)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      recipe_b: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using w6r6_test::FakeDims;
using w6r6_test::FakeIdx;
using w6r6_test::FakeTv;

// Records every `bf16_2d` validation as (key, rows, cols).
struct FakeVR : w6r6_test::FakeV {
  static std::vector<std::tuple<std::string, uint32_t, uint32_t>>& seen() {
    static std::vector<std::tuple<std::string, uint32_t, uint32_t>> v;
    return v;
  }
  static void bf16_2d(const FakeTv&, const char* k, uint32_t r, uint32_t c) {
    seen().emplace_back(k, r, c);
  }
};

// `quant_for` override for one base (other bases keep 8 / 64).
struct QuantIdx : FakeIdx {
  std::string odd_base;
  w6r6_test::FakeQuant odd;
  w6r6_test::FakeQuant quant_for(const std::string& b) const {
    return b == odd_base ? odd : w6r6_test::FakeQuant{};
  }
};

template <class Idx>
bool preflight_r(const Idx& idx, const FakeDims& g = FakeDims{}) {
  FakeVR::seen().clear();
  return w6pre::preflight_bundle<FakeVR>(idx, g, w6r6_test::kNl, w6r6_test::kLinear,
                                         w6r6_test::kPle, w6pre::read_init_env());
}

template <class Idx>
std::string preflight_error(const Idx& idx, const FakeDims& g = FakeDims{}) {
  try {
    (void)preflight_r(idx, g);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return std::string();
}

inline bool saw(const std::string& k, uint32_t r, uint32_t c) {
  for (const auto& t : FakeVR::seen()) {
    if (std::get<0>(t) == k && std::get<1>(t) == r && std::get<2>(t) == c) return true;
  }
  return false;
}

inline void to_raw(FakeIdx& idx, const std::string& base) {
  for (const char* p : {".trellis", ".suh", ".svh", ".scales", ".biases"})
    idx.names.erase(base + p);
  idx.names.insert(base + ".weight");
}
inline void to_affine(FakeIdx& idx, const std::string& base) {
  for (const char* p : {".trellis", ".suh", ".svh"}) idx.names.erase(base + p);
  for (const char* p : {".weight", ".scales", ".biases"}) idx.names.insert(base + p);
}

const char* const kL0 = "language_model.model.layers.0.";  // GDN
const char* const kL1 = "language_model.model.layers.1.";  // QSA + PLE

// Recipe B trunk: the 11 dense suffixes raw BF16 on both layers, affine-8b/g64 lm_head.
inline void recipe_b_trunk(FakeIdx& idx) {
  const std::string l0 = kL0, l1 = kL1;
  for (const char* s : {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"})
    to_raw(idx, l0 + s);
  for (const char* s : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                        "self_attn.o_proj", "self_attn.indexer.index_qk_proj"})
    to_raw(idx, l1 + s);
  for (const std::string& lp : {l0, l1}) {
    for (const char* s : {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                          "mlp.shared_expert.down_proj"})
      to_raw(idx, lp + s);
  }
  to_affine(idx, "language_model.lm_head");
}

inline bool test_raw_affine_sites() {
  FakeIdx raw;
  RB_REQUIRE(w6r6_test::discover_full_bundle(true, raw, true));
  const FakeDims g{};
  const std::string mx = "language_model.model.hyper_connection_mixer.";
  RB_REQUIRE(raw.has(mx + "input_mix_weight_down.weight") &&
             !raw.has(mx + "input_mix_weight_down.scales"));
  RB_REQUIRE(preflight_r(raw));
  RB_REQUIRE(saw(mx + "input_mix_weight_down.weight", g.hc_lr, g.h_dim));
  RB_REQUIRE(saw(mx + "input_mix_weight_up.weight", g.h_dim, g.hc_lr));
  RB_REQUIRE(saw(std::string(kL0) + "attn_hyper_connection.input_mix_weight_down.weight", g.hc_lr,
                 g.h_dim));
  RB_REQUIRE(
      saw(std::string(kL1) + "mlp_hyper_connection.input_mix_weight_up.weight", g.h_dim, g.hc_lr));
  RB_REQUIRE(saw(std::string(kL0) + "linear_attn.in_proj_a.weight", g.gdn_nv, g.d));
  RB_REQUIRE(saw(std::string(kL0) + "linear_attn.in_proj_b.weight", g.gdn_nv, g.d));
  RB_REQUIRE(saw(std::string(kL1) + "ple.key_proj.weight", g.h_dim, g.ple_dim));
  RB_REQUIRE(saw(std::string(kL1) + "ple.value_proj.weight", g.d, g.ple_dim));
  // A lone `.scales` (no weight) stays affine and names the missing weight.
  FakeIdx cut = raw;
  cut.names.insert(std::string(kL0) + "linear_attn.in_proj_a.scales");
  RB_REQUIRE(preflight_error(cut).find("'" + std::string(kL0) + "linear_attn.in_proj_a.biases'") !=
             std::string::npos);
  // Forced split-K HC needs affine-8b HC: raw HC is a host-only reject.
  RB_REQUIRE(setenv("ERALLM_CUDA_WAVE5_HC_SPLITK", "1", 1) == 0);
  const std::string e = preflight_error(raw);
  RB_REQUIRE(unsetenv("ERALLM_CUDA_WAVE5_HC_SPLITK") == 0);
  RB_REQUIRE(e.find("ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64") != std::string::npos);
  return true;
}

inline bool test_raw_trunk_affine_lm_head() {
  FakeIdx full;
  RB_REQUIRE(w6r6_test::discover_full_bundle(true, full));
  FakeIdx rb = full;
  recipe_b_trunk(rb);
  RB_REQUIRE(preflight_r(rb));
  const FakeDims g{};
  const std::string l0 = kL0, l1 = kL1;
  RB_REQUIRE(saw(l0 + "linear_attn.in_proj_qkv.weight", g.gdn_conv_dim, g.d));
  RB_REQUIRE(saw(l0 + "linear_attn.in_proj_z.weight", g.gdn_val_dim, g.d));
  RB_REQUIRE(saw(l0 + "linear_attn.out_proj.weight", g.d, g.gdn_val_dim));
  RB_REQUIRE(saw(l1 + "self_attn.q_proj.weight", g.qsa_nq * 2u * g.qsa_hd, g.d));
  RB_REQUIRE(saw(l1 + "self_attn.o_proj.weight", g.d, g.qsa_nq * g.qsa_hd));
  RB_REQUIRE(
      saw(l1 + "self_attn.indexer.index_qk_proj.weight", (g.idx_nh + g.idx_nkv) * g.idx_hd, g.d));
  RB_REQUIRE(saw(l1 + "mlp.shared_expert.down_proj.weight", g.d, g.moe_i));
  // Every required key of the Recipe B layout is still named when dropped.
  for (const std::string& k : rb.names) {
    if (k.find("switch_mlp.gate_proj") != std::string::npos) continue;  // group probes (r6 / r7)
    FakeIdx cut = rb;
    cut.names.erase(k);
    const std::string e = preflight_error(cut);
    // A dropped lone raw trunk `{base}.weight` leaves no codec key: the STQ lookup names `{base}.trellis`.
    const std::string wsuf = ".weight";
    const std::string base =
        k.size() > wsuf.size() && k.compare(k.size() - wsuf.size(), wsuf.size(), wsuf) == 0
            ? k.substr(0u, k.size() - wsuf.size())
            : std::string();
    const bool lone_raw_trunk = !base.empty() &&
                                w6pre::dense_codec(cut, base) == w6pre::LinearCodec::Stq &&
                                !cut.has(base + ".scales") && full.has(base + ".trellis");
    const std::string want = lone_raw_trunk ? base + ".trellis" : k;
    if (e.find("'" + want + "'") == std::string::npos)
      std::printf("      drop %s -> %s\n", k.c_str(), e.c_str());
    RB_REQUIRE(e.find("'" + want + "'") != std::string::npos);
  }
  // FRT1 forced ON needs a trellis-w15 lm_head.
  RB_REQUIRE(setenv("ERALLM_CUDA_FRT1_DRAFT", "1", 1) == 0);
  const std::string e_frt1 = preflight_error(rb);
  RB_REQUIRE(unsetenv("ERALLM_CUDA_FRT1_DRAFT") == 0);
  RB_REQUIRE(e_frt1.find("lm_head is not trellis-w15 STQ") != std::string::npos);
  // Mixed STQ / raw batched pairs and shared experts are rejected.
  FakeIdx mix_gdn = full;
  to_raw(mix_gdn, l0 + "linear_attn.in_proj_qkv");
  RB_REQUIRE(preflight_error(mix_gdn).find("in_proj_qkv/in_proj_z STQ rate mismatch") !=
             std::string::npos);
  FakeIdx mix_qsa = full;
  to_raw(mix_qsa, l1 + "self_attn.k_proj");
  RB_REQUIRE(preflight_error(mix_qsa).find("Q/K/V/indexer STQ rate mismatch") != std::string::npos);
  FakeIdx mix_sh = full;
  to_raw(mix_sh, l0 + "mlp.shared_expert.up_proj");
  RB_REQUIRE(preflight_error(mix_sh).find("mix STQ and non-STQ storage") != std::string::npos);
  // Affine dense linears must be 8-bit / g64.
  QuantIdx odd;
  odd.names = rb.names;
  odd.odd_base = "language_model.lm_head";
  odd.odd.bits = 4;
  RB_REQUIRE(preflight_error(odd).find("affine dense linear needs bits=8, group_size=64") !=
             std::string::npos);
  odd.odd.bits = 8;
  odd.odd.group_size = 128;
  RB_REQUIRE(preflight_error(odd).find("group_size=128") != std::string::npos);
  return true;
}

// Every linear carries exactly one complete permitted family: extra companion keys from another family fail
// preflight AND the shared loader classifier (never a silent pick of one family).
inline bool test_conflicting_families() {
  FakeIdx full, rb, raw_sites;
  RB_REQUIRE(w6r6_test::discover_full_bundle(true, full));
  RB_REQUIRE(w6r6_test::discover_full_bundle(true, raw_sites, true));
  rb = full;
  recipe_b_trunk(rb);
  RB_REQUIRE(preflight_r(full) && preflight_r(rb) && preflight_r(raw_sites));
  const std::string l0 = kL0, l1 = kL1;
  const std::string conflict = "conflicting tensor families";
  const auto rejects = [&](const FakeIdx& idx, const std::string& base, const std::string& a,
                           const std::string& b) {
    const std::string e = preflight_error(idx);
    bool cls_threw = false;
    try {
      (void)w6pre::dense_codec(idx, base);
    } catch (const std::runtime_error&) {
      cls_threw = true;
    }
    return cls_threw && e.find(conflict) != std::string::npos &&
           e.find("'" + base + a + "'") != std::string::npos &&
           e.find("'" + base + b + "'") != std::string::npos;
  };
  // (a) complete STQ triple + raw `.weight` (formerly selected STQ silently).
  FakeIdx stq_w = full;
  stq_w.names.insert(l1 + "self_attn.q_proj.weight");
  RB_REQUIRE(rejects(stq_w, l1 + "self_attn.q_proj", ".trellis", ".weight"));
  // (b) raw `.weight` + orphan `.suh` (formerly passed as raw BF16).
  FakeIdx w_suh = rb;
  w_suh.names.insert(l0 + "linear_attn.in_proj_qkv.suh");
  RB_REQUIRE(rejects(w_suh, l0 + "linear_attn.in_proj_qkv", ".suh", ".weight"));
  // (c) affine-8 lm_head + STQ `.trellis`; (d) STQ triple + affine `.scales`.
  FakeIdx aff_tr = rb;
  aff_tr.names.insert("language_model.lm_head.trellis");
  RB_REQUIRE(rejects(aff_tr, "language_model.lm_head", ".trellis", ".weight"));
  FakeIdx stq_sc = full;
  stq_sc.names.insert(l0 + "mlp.shared_expert.down_proj.scales");
  RB_REQUIRE(rejects(stq_sc, l0 + "mlp.shared_expert.down_proj", ".trellis", ".scales"));
  // (e) affine-or-raw sites (raw and affine) never accept an STQ key.
  for (const FakeIdx* base_idx : {&raw_sites, &full}) {
    FakeIdx site = *base_idx;
    site.names.insert(l0 + "linear_attn.in_proj_a.svh");
    RB_REQUIRE(preflight_error(site).find(
                   "'" + l0 + "linear_attn.in_proj_a.svh' is not permitted") != std::string::npos);
  }
  // (f) MoE expert groups (trunk and MTP) reject sibling `.weight` / `.scales` / `.biases`.
  {
    FakeIdx moe_w = full;
    const std::string g0 = l0 + "mlp.switch_mlp.gate_proj.g0";
    moe_w.names.insert(g0 + ".weight");
    RB_REQUIRE(rejects(moe_w, g0, ".trellis", ".weight"));
    FakeIdx mtp_sc = full;
    const std::string mg = "language_model.mtp.layers.0.mlp.switch_mlp.down_proj";
    mtp_sc.names.insert(mg + ".scales");
    RB_REQUIRE(rejects(mtp_sc, mg, ".trellis", ".scales"));
  }
  // (g) fixed BF16 sites (block_inject_weight, router gates) reject any non-raw companion key.
  for (const std::string& fixed_base : {
           l0 + "attn_hyper_connection.block_inject_weight",
           l0 + "mlp.gate",
           l0 + "mlp.shared_expert_gate",
           std::string("language_model.mtp.layers.0.mlp.gate"),
           std::string("language_model.mtp.layers.0.mlp.shared_expert_gate"),
       }) {
    FakeIdx bad_fixed = rb;
    bad_fixed.names.insert(fixed_base + ".scales");
    RB_REQUIRE(preflight_error(bad_fixed).find("is not permitted at a fixed BF16 site") !=
               std::string::npos);
  }
  return true;
}

// PLE projections run the paired GEMV with K = ple_dim, which needs K % 8 == 0 for BF16 and affine-8 rows alike.
inline bool test_ple_width() {
  FakeIdx raw_sites;
  RB_REQUIRE(w6r6_test::discover_full_bundle(true, raw_sites, true));
  FakeDims g{};
  for (uint32_t bad : {0u, 4u, 132u, 129u}) {
    g.ple_dim = bad;
    const std::string e = preflight_error(raw_sites, g);
    RB_REQUIRE(e.find("ple_embed_dim " + std::to_string(bad) +
                      " must be a non-zero multiple of 8") != std::string::npos);
  }
  g.ple_dim =
      136u;  // % 8 == 0: raw BF16 PLE passes (affine-8 additionally needs % 64 via its validator)
  RB_REQUIRE(preflight_r(raw_sites, g));
  RB_REQUIRE(ple_a8::gemv_k_ok(136u) && !ple_a8::gemv_k_ok(132u) && !ple_a8::gemv_k_ok(0u));
  return true;
}

inline bool run_all_recipe_b_tests() {
  RB_REQUIRE(test_raw_affine_sites());
  RB_REQUIRE(test_raw_trunk_affine_lm_head());
  RB_REQUIRE(test_conflicting_families());
  RB_REQUIRE(test_ple_width());
  return true;
}

#undef RB_REQUIRE

}  // namespace recipe_b_test
