// 0-GPU CPU unit tests for coalesced per-layer MoE slab planning (`moe_slab_plan.h`).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "moe_slab_plan.h"

namespace moe_slab_test {

inline bool expect_throws(const std::vector<erallm::MoeGroupSliceSpec>& specs) {
  try {
    (void)erallm::plan_moe_layer_slabs(specs);
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

inline bool run_all_moe_slab_plan_tests() {
  // 1. Empty spec list yields zero-sized plan cleanly.
  {
    const auto plan = erallm::plan_moe_layer_slabs({});
    if (!plan.slices.empty() || plan.total_tr_u32 != 0u || plan.total_su_u16 != 0u ||
        plan.total_sv_u16 != 0u) {
      std::fprintf(stderr, "[moe_slab_test] empty spec failed\n");
      return false;
    }
  }

  // 2. Multi-group mixed-rate layer (mirrors ragged 3/4/5-bit switch_mlp across gate/up/down):
  //    Verify 256-byte alignment, disjoint intervals, exact per-expert strides, and simulated
  //    byte-exact copy + expert pointer dereferencing.
  {
    constexpr uint32_t D = 256u;
    constexpr uint32_t I = 128u;
    const uint32_t egs[3] = {1u, 3u, 5u};
    const int32_t rns[3] = {48, 64, 80};

    // Store synthetic host payloads for 3 groups x 3 projections = 9 triples.
    struct HostTriple {
      std::vector<uint32_t> tr;
      std::vector<uint16_t> su;
      std::vector<uint16_t> sv;
      ErallmCudaTensorView v_tr{};
      ErallmCudaTensorView v_su{};
      ErallmCudaTensorView v_sv{};
    };
    std::vector<HostTriple> host(9);
    std::vector<erallm::MoeGroupSliceSpec> specs;
    specs.reserve(9);

    for (size_t g = 0; g < 3; ++g) {
      const uint32_t eg = egs[g];
      const int32_t rn = rns[g];
      for (uint8_t p = 0; p < 3; ++p) {
        const uint32_t K = (p == 2u) ? I : D;
        const uint32_t N = (p == 2u) ? D : I;
        const size_t tr_u32 =
            static_cast<size_t>(eg) * (K / 16u) * (N / 16u) * static_cast<size_t>(rn) / 2u;
        const size_t su_u16 = static_cast<size_t>(eg) * K;
        const size_t sv_u16 = static_cast<size_t>(eg) * N;

        HostTriple& h = host[g * 3u + p];
        h.tr.resize(tr_u32);
        h.su.resize(su_u16);
        h.sv.resize(sv_u16);
        for (size_t i = 0; i < tr_u32; ++i) {
          h.tr[i] = static_cast<uint32_t>((g << 24) | (p << 20) | (i & 0xFFFFFu));
        }
        for (size_t i = 0; i < su_u16; ++i) {
          h.su[i] = static_cast<uint16_t>((g << 12) | (p << 10) | (i & 0x3FFu));
        }
        for (size_t i = 0; i < sv_u16; ++i) {
          h.sv[i] = static_cast<uint16_t>(0x8000u | (g << 12) | (p << 10) | (i & 0x3FFu));
        }
        h.v_tr = ErallmCudaTensorView{"tr",
                                      reinterpret_cast<const uint8_t*>(h.tr.data()),
                                      tr_u32 * sizeof(uint32_t),
                                      ERALLM_CUDA_DTYPE_U16,
                                      4,
                                      {eg, K / 16u, N / 16u, rn}};
        h.v_su = ErallmCudaTensorView{"su",
                                      reinterpret_cast<const uint8_t*>(h.su.data()),
                                      su_u16 * sizeof(uint16_t),
                                      ERALLM_CUDA_DTYPE_F16,
                                      2,
                                      {eg, K, 0, 0}};
        h.v_sv = ErallmCudaTensorView{"sv",
                                      reinterpret_cast<const uint8_t*>(h.sv.data()),
                                      sv_u16 * sizeof(uint16_t),
                                      ERALLM_CUDA_DTYPE_F16,
                                      2,
                                      {eg, N, 0, 0}};

        specs.push_back(erallm::MoeGroupSliceSpec{&h.v_tr, &h.v_su, &h.v_sv, eg, rn, p});
      }
    }

    const auto plan = erallm::plan_moe_layer_slabs(specs);
    if (plan.slices.size() != specs.size()) return false;

    std::vector<uint32_t> tr_slab(plan.total_tr_u32, 0xDEADBEEFu);
    std::vector<uint16_t> su_slab(plan.total_su_u16, 0xBEEFu);
    std::vector<uint16_t> sv_slab(plan.total_sv_u16, 0xCAFEu);

    std::vector<std::pair<size_t, size_t>> tr_iv, su_iv, sv_iv;
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto& sp = specs[i];
      const auto& sl = plan.slices[i];
      // Every sub-slice starts on a 256-byte boundary.
      if ((sl.tr_off_u32 * sizeof(uint32_t)) % 256u != 0u) return false;
      if ((sl.su_off_u16 * sizeof(uint16_t)) % 256u != 0u) return false;
      if ((sl.sv_off_u16 * sizeof(uint16_t)) % 256u != 0u) return false;

      const size_t tr_cnt = sp.tr->nbytes / sizeof(uint32_t);
      const size_t su_cnt = sp.su->nbytes / sizeof(uint16_t);
      const size_t sv_cnt = sp.sv->nbytes / sizeof(uint16_t);
      if (sl.tr_off_u32 + tr_cnt > plan.total_tr_u32) return false;
      if (sl.su_off_u16 + su_cnt > plan.total_su_u16) return false;
      if (sl.sv_off_u16 + sv_cnt > plan.total_sv_u16) return false;

      tr_iv.emplace_back(sl.tr_off_u32, sl.tr_off_u32 + tr_cnt);
      su_iv.emplace_back(sl.su_off_u16, sl.su_off_u16 + su_cnt);
      sv_iv.emplace_back(sl.sv_off_u16, sl.sv_off_u16 + sv_cnt);

      std::memcpy(tr_slab.data() + sl.tr_off_u32, sp.tr->data, sp.tr->nbytes);
      std::memcpy(su_slab.data() + sl.su_off_u16, sp.su->data, sp.su->nbytes);
      std::memcpy(sv_slab.data() + sl.sv_off_u16, sp.sv->data, sp.sv->nbytes);
    }

    auto check_disjoint = [](std::vector<std::pair<size_t, size_t>> iv) {
      std::sort(iv.begin(), iv.end());
      for (size_t i = 1; i < iv.size(); ++i) {
        if (iv[i].first < iv[i - 1].second) return false;
      }
      return true;
    };
    if (!check_disjoint(tr_iv) || !check_disjoint(su_iv) || !check_disjoint(sv_iv)) return false;

    // Verify per-expert pointer math matches original host payload byte-for-byte.
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto& sp = specs[i];
      const auto& sl = plan.slices[i];
      const HostTriple& h = host[i];
      const size_t exp_tr_per_e = h.tr.size() / sp.eg;
      const size_t exp_su_per_e = h.su.size() / sp.eg;
      const size_t exp_sv_per_e = h.sv.size() / sp.eg;
      if (exp_tr_per_e == 0u || exp_su_per_e == 0u || exp_sv_per_e == 0u) return false;
      if (sl.tr_per_e_u32 != exp_tr_per_e || sl.su_per_e_u16 != exp_su_per_e ||
          sl.sv_per_e_u16 != exp_sv_per_e) {
        return false;
      }
      for (uint32_t e = 0; e < sp.eg; ++e) {
        const uint32_t* p_tr = tr_slab.data() + sl.tr_off_u32 + e * sl.tr_per_e_u32;
        const uint16_t* p_su = su_slab.data() + sl.su_off_u16 + e * sl.su_per_e_u16;
        const uint16_t* p_sv = sv_slab.data() + sl.sv_off_u16 + e * sl.sv_per_e_u16;
        if (!std::equal(p_tr, p_tr + exp_tr_per_e, h.tr.data() + e * exp_tr_per_e)) {
          return false;
        }
        if (!std::equal(p_su, p_su + exp_su_per_e, h.su.data() + e * exp_su_per_e)) {
          return false;
        }
        if (!std::equal(p_sv, p_sv + exp_sv_per_e, h.sv.data() + e * exp_sv_per_e)) {
          return false;
        }
      }
    }

    // Padding overhead across all 9 triples must stay <= 9 * 256 bytes per slab.
    size_t raw_tr_u32 = 0u, raw_su_u16 = 0u, raw_sv_u16 = 0u;
    for (const auto& sp : specs) {
      raw_tr_u32 += sp.tr->nbytes / sizeof(uint32_t);
      raw_su_u16 += sp.su->nbytes / sizeof(uint16_t);
      raw_sv_u16 += sp.sv->nbytes / sizeof(uint16_t);
    }
    if ((plan.total_tr_u32 - raw_tr_u32) * sizeof(uint32_t) > specs.size() * 256u) return false;
    if ((plan.total_su_u16 - raw_su_u16) * sizeof(uint16_t) > specs.size() * 256u) return false;
    if ((plan.total_sv_u16 - raw_sv_u16) * sizeof(uint16_t) > specs.size() * 256u) return false;
    // 2b. Non-256-byte-multiple slice sizes actually exercise 256-byte padding between slices.
    {
      std::vector<uint32_t> tr0(9u, 0x11223344u), tr1(13u, 0x55667788u);  // 36 B, 52 B
      std::vector<uint16_t> su0(9u, 0x1234u), su1(15u, 0x5678u);          // 18 B, 30 B
      std::vector<uint16_t> sv0(11u, 0x9ABCu), sv1(7u, 0xDEF0u);          // 22 B, 14 B
      ErallmCudaTensorView vtr0{"tr0",
                                reinterpret_cast<const uint8_t*>(tr0.data()),
                                tr0.size() * sizeof(uint32_t),
                                ERALLM_CUDA_DTYPE_U16,
                                4,
                                {1, 1, 1, 18}};
      ErallmCudaTensorView vsu0{"su0",
                                reinterpret_cast<const uint8_t*>(su0.data()),
                                su0.size() * sizeof(uint16_t),
                                ERALLM_CUDA_DTYPE_F16,
                                2,
                                {1, 9, 0, 0}};
      ErallmCudaTensorView vsv0{"sv0",
                                reinterpret_cast<const uint8_t*>(sv0.data()),
                                sv0.size() * sizeof(uint16_t),
                                ERALLM_CUDA_DTYPE_F16,
                                2,
                                {1, 11, 0, 0}};
      ErallmCudaTensorView vtr1{"tr1",
                                reinterpret_cast<const uint8_t*>(tr1.data()),
                                tr1.size() * sizeof(uint32_t),
                                ERALLM_CUDA_DTYPE_U16,
                                4,
                                {1, 1, 1, 26}};
      ErallmCudaTensorView vsu1{"su1",
                                reinterpret_cast<const uint8_t*>(su1.data()),
                                su1.size() * sizeof(uint16_t),
                                ERALLM_CUDA_DTYPE_F16,
                                2,
                                {1, 15, 0, 0}};
      ErallmCudaTensorView vsv1{"sv1",
                                reinterpret_cast<const uint8_t*>(sv1.data()),
                                sv1.size() * sizeof(uint16_t),
                                ERALLM_CUDA_DTYPE_F16,
                                2,
                                {1, 7, 0, 0}};
      const std::vector<erallm::MoeGroupSliceSpec> unaligned_specs = {
          {&vtr0, &vsu0, &vsv0, 1u, 18, 0u},
          {&vtr1, &vsu1, &vsv1, 1u, 26, 1u},
      };
      const auto p = erallm::plan_moe_layer_slabs(unaligned_specs);
      if (p.slices.size() != 2u) return false;
      // Each <256 B slice rounds up to 256 B -> slice 1 starts at 256 B, total is 512 B.
      if (p.slices[0].tr_off_u32 != 0u || p.slices[1].tr_off_u32 != 64u || p.total_tr_u32 != 128u) {
        return false;
      }
      if (p.slices[0].su_off_u16 != 0u || p.slices[1].su_off_u16 != 128u ||
          p.total_su_u16 != 256u) {
        return false;
      }
      if (p.slices[0].sv_off_u16 != 0u || p.slices[1].sv_off_u16 != 128u ||
          p.total_sv_u16 != 256u) {
        return false;
      }
      if (p.slices[0].tr_per_e_u32 != 9u || p.slices[1].tr_per_e_u32 != 13u ||
          p.slices[0].su_per_e_u16 != 9u || p.slices[1].su_per_e_u16 != 15u ||
          p.slices[0].sv_per_e_u16 != 11u || p.slices[1].sv_per_e_u16 != 7u) {
        return false;
      }
    }
  }

  // 3. Fail-closed validation checks.
  {
    uint8_t dummy_tr[32] = {};
    uint8_t dummy_su[16] = {};
    uint8_t dummy_sv[16] = {};
    ErallmCudaTensorView ok_tr{"tr", dummy_tr,    sizeof(dummy_tr), ERALLM_CUDA_DTYPE_U16,
                               4,    {2, 1, 1, 8}};
    ErallmCudaTensorView ok_su{"su", dummy_su,    sizeof(dummy_su), ERALLM_CUDA_DTYPE_F16,
                               2,    {2, 4, 0, 0}};
    ErallmCudaTensorView ok_sv{"sv", dummy_sv,    sizeof(dummy_sv), ERALLM_CUDA_DTYPE_F16,
                               2,    {2, 4, 0, 0}};

    // Null view or null data pointer
    if (!expect_throws({{nullptr, &ok_su, &ok_sv, 2u, 8, 0u}})) return false;
    ErallmCudaTensorView null_tr = ok_tr;
    null_tr.data = nullptr;
    if (!expect_throws({{&null_tr, &ok_su, &ok_sv, 2u, 8, 0u}})) return false;
    // eg == 0
    if (!expect_throws({{&ok_tr, &ok_su, &ok_sv, 0u, 8, 0u}})) return false;
    // proj > 2
    if (!expect_throws({{&ok_tr, &ok_su, &ok_sv, 2u, 8, 3u}})) return false;
    // Non-multiple of sizeof(uint32_t) for trellis
    ErallmCudaTensorView bad_tr_align = ok_tr;
    bad_tr_align.nbytes = 6u;
    if (!expect_throws({{&bad_tr_align, &ok_su, &ok_sv, 2u, 8, 0u}})) return false;
    // Not divisible by eg
    if (!expect_throws({{&ok_tr, &ok_su, &ok_sv, 3u, 8, 0u}})) return false;
    // Zero-byte tensor
    ErallmCudaTensorView zero_su = ok_su;
    zero_su.nbytes = 0u;
    if (!expect_throws({{&ok_tr, &zero_su, &ok_sv, 2u, 8, 0u}})) return false;
    // Single-slice byte overflow in align_up_256
    ErallmCudaTensorView huge_tr = ok_tr;
    huge_tr.nbytes = std::numeric_limits<size_t>::max() & ~static_cast<size_t>(3u);
    if (!expect_throws({{&huge_tr, &ok_su, &ok_sv, 1u, 8, 0u}})) return false;
    // Cumulative offset overflow across two individually valid slices
    ErallmCudaTensorView half_tr = ok_tr;
    half_tr.nbytes = (static_cast<size_t>(1) << (sizeof(size_t) * 8u - 1u));  // SIZE_MAX/2 + 1
    if (!expect_throws(
            {{&half_tr, &ok_su, &ok_sv, 1u, 8, 0u}, {&half_tr, &ok_su, &ok_sv, 1u, 8, 1u}})) {
      return false;
    }
  }

  return true;
}

}  // namespace moe_slab_test
