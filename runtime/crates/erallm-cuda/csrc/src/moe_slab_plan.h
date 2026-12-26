// Pure CPU-testable planner for coalescing per-layer MoE bit-group tensors into
// 3 contiguous 256-byte-aligned GPU slabs (`trellis`, `suh`, `svh`).
// Eliminates per-group `cudaMalloc` 2 MiB page-rounding VRAM fragmentation when
// checkpoints split experts across many bit-groups (e.g. mixed-rate STQ plans).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cuda_engine_arena.h"
#include "erallm_cuda.h"

namespace erallm {

struct MoeGroupSliceSpec {
  const ErallmCudaTensorView* tr = nullptr;
  const ErallmCudaTensorView* su = nullptr;
  const ErallmCudaTensorView* sv = nullptr;
  uint32_t eg = 0u;
  int32_t rate_n = 0;
  // Projection destination vector index: 0 = gate, 1 = up, 2 = down.
  uint8_t proj = 0u;
};

struct MoeGroupSliceLayout {
  size_t tr_off_u32 = 0u;
  size_t su_off_u16 = 0u;
  size_t sv_off_u16 = 0u;
  size_t tr_per_e_u32 = 0u;
  size_t su_per_e_u16 = 0u;
  size_t sv_per_e_u16 = 0u;
};

struct MoeLayerSlabPlan {
  std::vector<MoeGroupSliceLayout> slices;
  size_t total_tr_u32 = 0u;
  size_t total_su_u16 = 0u;
  size_t total_sv_u16 = 0u;
};

// Compute 256-byte-aligned sub-slab offsets and per-expert strides for all MoE
// group slices in a single layer. Pure CPU, overflow-safe, fail-closed.
inline MoeLayerSlabPlan plan_moe_layer_slabs(const std::vector<MoeGroupSliceSpec>& specs) {
  MoeLayerSlabPlan plan{};
  plan.slices.reserve(specs.size());

  size_t tr_bytes = 0u;
  size_t su_bytes = 0u;
  size_t sv_bytes = 0u;

  for (const MoeGroupSliceSpec& sp : specs) {
    if (sp.tr == nullptr || sp.su == nullptr || sp.sv == nullptr) {
      throw std::runtime_error("plan_moe_layer_slabs: null tensor view");
    }
    if (sp.eg == 0u) {
      throw std::runtime_error("plan_moe_layer_slabs: expert group count must be > 0");
    }
    if (sp.proj > 2u) {
      throw std::runtime_error("plan_moe_layer_slabs: projection index out of range 0..=2");
    }
    if (sp.tr->data == nullptr || sp.su->data == nullptr || sp.sv->data == nullptr) {
      throw std::runtime_error("plan_moe_layer_slabs: null tensor data pointer");
    }
    if (sp.tr->nbytes == 0u || (sp.tr->nbytes % sizeof(uint32_t)) != 0u || sp.su->nbytes == 0u ||
        (sp.su->nbytes % sizeof(uint16_t)) != 0u || sp.sv->nbytes == 0u ||
        (sp.sv->nbytes % sizeof(uint16_t)) != 0u) {
      throw std::runtime_error("plan_moe_layer_slabs: tensor byte size invalid or misaligned");
    }

    const size_t tr_cnt = sp.tr->nbytes / sizeof(uint32_t);
    const size_t su_cnt = sp.su->nbytes / sizeof(uint16_t);
    const size_t sv_cnt = sp.sv->nbytes / sizeof(uint16_t);
    if ((tr_cnt % sp.eg) != 0u || (su_cnt % sp.eg) != 0u || (sv_cnt % sp.eg) != 0u) {
      throw std::runtime_error(
          "plan_moe_layer_slabs: tensor element count not divisible by group expert count");
    }

    MoeGroupSliceLayout sl{};
    sl.tr_off_u32 = arena_bump(tr_bytes, tr_cnt, sizeof(uint32_t)) / sizeof(uint32_t);
    sl.su_off_u16 = arena_bump(su_bytes, su_cnt, sizeof(uint16_t)) / sizeof(uint16_t);
    sl.sv_off_u16 = arena_bump(sv_bytes, sv_cnt, sizeof(uint16_t)) / sizeof(uint16_t);
    sl.tr_per_e_u32 = tr_cnt / sp.eg;
    sl.su_per_e_u16 = su_cnt / sp.eg;
    sl.sv_per_e_u16 = sv_cnt / sp.eg;
    plan.slices.push_back(sl);
  }

  plan.total_tr_u32 = tr_bytes / sizeof(uint32_t);
  plan.total_su_u16 = su_bytes / sizeof(uint16_t);
  plan.total_sv_u16 = sv_bytes / sizeof(uint16_t);
  return plan;
}

}  // namespace erallm
