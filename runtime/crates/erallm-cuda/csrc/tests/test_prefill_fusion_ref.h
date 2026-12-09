// 0-GPU checks of the bit-identical kernel changes:
// (1) `union_lpt_slot`: the longest-first union batch order is a bijection on [0, n) (later query blocks first),
//     and `union_slot_offset` forms slot * stride in 64 bits; every slot of a `union_batch_blocks` batch stays
//     inside its u_pool / u_mask region and the batch inside the scratch;
// (2) `union_gqa_args_ok`: the direct union launcher's self-validation rejects each null pointer, zero / ragged
//     head shape, nq > 65535, kpool == 0, T == 0, top_m == 0, a selection byte extent past PTRDIFF_MAX, positions
//     past INT32_MAX, a u32 stride wrap, a scratch byte extent past PTRDIFF_MAX and a scratch without room for
//     one block (the launcher folds Q / K / V 16-byte alignment into `ptrs_ok`); accepts the engine shape;
// (3) linked: `launch_qsa_prefill_union_gqa` returns cudaErrorInvalidValue for those cases before any CUDA call
//     (CUDA_VISIBLE_DEVICES="": a launch would return a device error instead);
// (4) GDN gated norm + STQ prep fusion: the fused kernel's element maps equal the former kernels' (warp-of-head
//     slot q = gated-norm thread 32 q + lane = prep pass-2 lane slot; pass-1 order tid + 256 j), each a bijection on
//     the row; 64-bit row bases; `gdn_norm_prep_plan` accepts the engine shape and rejects each null / misaligned
//     pointer, dv != 128, nv outside [1, 32], k_out != nv * dv, T == 0 and T > 2^31 - 1; linked, the launcher
//     returns cudaErrorInvalidValue for those before any CUDA call;
// (5) MoE multi-N-block STQ-MMA: `moe_nb_for` gives nb in {1, 2, 4} dividing the column blocks with ms = 4 / nb >=
//     the tile's subtiles (3 / 4 subtiles keep pv2's nb = 1), accumulator slots m * nb + b form a bijection onto
//     [0, 4) and the active CTAs (n_blk % nb == 0) compute every column block exactly once; `moe_nb_plan` accepts
//     the engine gate / up / down shapes and rejects each null / misaligned operand, K or N outside the multiples
//     of 128 in [128, 65536], max_tiles outside [1, 65535] and a scatter topk of 0; `moe_nb_route_ok` routes the
//     pv2 mode 1 to the former kernels (before its prep) when any plan rejects; linked, both launchers return
//     cudaErrorInvalidValue for such arguments before any CUDA call.
#pragma once

#include "prefill_fusion_plan.h"
#include "qsa_prefill_gqa.h"
#include "test_qsa_v2_ref.h"  // V2_CHECK
#if defined(ERALLM_HAS_CUDA)
#include "prefill_fusion_kernels.h"
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pfuse_test {

inline bool test_union_lpt_slot() {
  for (const uint32_t n : {1u, 2u, 3u, 127u, 128u, 129u, 4096u}) {
    std::vector<uint8_t> seen(n, 0u);
    for (uint32_t bid = 0u; bid < n; ++bid) {
      const uint32_t s = q4qsa2::union_lpt_slot(n, bid);
      V2_CHECK(s < n && seen[s] == 0u);
      seen[s] = 1u;
      if (bid > 0u)
        V2_CHECK(s + 1u == q4qsa2::union_lpt_slot(n, bid - 1u));  // later query blocks first
    }
    V2_CHECK(q4qsa2::union_lpt_slot(n, 0u) == n - 1u && q4qsa2::union_lpt_slot(n, n - 1u) == 0u);
  }
  // slot * stride past 2^32 stays exact (a u32 product would wrap onto another block's row).
  V2_CHECK(q4qsa2::union_slot_offset(3u, 0x80000000u) == size_t{0x180000000ull});
  V2_CHECK(q4qsa2::union_slot_offset(0xFFFFFFFFu, 0xFFFFFFFFu) == size_t{0xFFFFFFFE00000001ull});
  // Every slot of a batch reads inside its region: u_n [n], u_pool [n * stride], u_mask [n * stride] <= cap.
  for (const uint64_t stride : {1ull, 1024ull, 0x10001ull}) {
    for (const size_t cap : {size_t{3}, size_t{1} << 20, size_t{1} << 26}) {
      const uint32_t n = q4qsa2::union_batch_blocks(cap, stride, 4096u);
      if (n == 0u) continue;
      V2_CHECK(static_cast<uint64_t>(n) * (2ull * stride + 1ull) <= cap);
      for (uint32_t bid = 0u; bid < n; bid += (n > 64u) ? 37u : 1u) {
        const size_t off = q4qsa2::union_slot_offset(q4qsa2::union_lpt_slot(n, bid),
                                                     static_cast<uint32_t>(stride));
        V2_CHECK(off + stride <= static_cast<uint64_t>(n) * stride);
      }
    }
  }
  return true;
}

inline bool test_union_gqa_args_ok() {
  using q4qsa2::union_gqa_args_ok;
  const size_t cap = size_t{1} << 22;
  V2_CHECK(union_gqa_args_ok(true, cap, 2048u, 2048u, 16u, 2u, 4u, 8u));  // engine pf_c1 shape
  V2_CHECK(union_gqa_args_ok(true, cap, 1u, 0u, 1u, 1u, 1u, 8u));
  V2_CHECK(!union_gqa_args_ok(false, cap, 2048u, 2048u, 16u, 2u, 4u, 8u));  // any null pointer
  V2_CHECK(!union_gqa_args_ok(true, cap, 0u, 2048u, 16u, 2u, 4u, 8u));      // T == 0
  V2_CHECK(!union_gqa_args_ok(true, cap, 2048u, 2048u, 16u, 2u, 0u, 8u));   // kpool == 0
  V2_CHECK(!union_gqa_args_ok(true, cap, 2048u, 2048u, 0u, 2u, 4u, 8u));    // nq == 0
  V2_CHECK(
      !union_gqa_args_ok(true, cap, 2048u, 2048u, 16u, 0u, 4u, 8u));  // nkv == 0 (gqa = nq / nkv)
  V2_CHECK(!union_gqa_args_ok(true, cap, 2048u, 2048u, 16u, 3u, 4u, 8u));     // nq % nkv != 0
  V2_CHECK(!union_gqa_args_ok(true, cap, 2048u, 2048u, 65536u, 1u, 4u, 8u));  // nq > 65535
  V2_CHECK(
      !union_gqa_args_ok(true, cap, 1u, 0x7FFFFFFFu, 16u, 2u, 4u, 8u));  // pos0 + T > INT32_MAX
  V2_CHECK(union_gqa_args_ok(true, size_t{1} << 40, 1u, 0x7FFFFFFEu, 1u, 1u, 1u,
                             8u));  // stride 2^31 - 1: fits u32
  const size_t ptr_max_elems = static_cast<size_t>(PTRDIFF_MAX) / sizeof(uint32_t);
  V2_CHECK(union_gqa_args_ok(true, ptr_max_elems, 2048u, 2048u, 16u, 2u, 4u, 8u));
  V2_CHECK(!union_gqa_args_ok(true, ptr_max_elems + 1u, 2048u, 2048u, 16u, 2u, 4u,
                              8u));  // bytes > PTRDIFF_MAX
  // Room for one block: u_n (1) + u_pool + u_mask (2 * stride), stride = (pos0 + T) / kpool = 1024.
  V2_CHECK(union_gqa_args_ok(true, 2049u, 2048u, 2048u, 16u, 2u, 4u, 8u));
  V2_CHECK(!union_gqa_args_ok(true, 2048u, 2048u, 2048u, 16u, 2u, 4u, 8u));
  // top_m: 0 rejected; selection bytes T * top_m * 4 <= PTRDIFF_MAX (T = 2^30: top_m 2^31 - 1 fits, 2^31 not).
  V2_CHECK(!union_gqa_args_ok(true, cap, 2048u, 2048u, 16u, 2u, 4u, 0u));
  V2_CHECK(union_gqa_args_ok(true, size_t{1} << 40, 1u << 30, 0u, 1u, 1u, 1u, 0x7FFFFFFFu));
  V2_CHECK(!union_gqa_args_ok(true, size_t{1} << 40, 1u << 30, 0u, 1u, 1u, 1u, 0x80000000u));
  return true;
}

inline bool test_gnp_maps() {
  using namespace pfuse;
  for (const uint32_t nv : {1u, 3u, 8u, 9u, 32u}) {
    const uint32_t K = nv * kGnpDv;
    std::vector<uint8_t> seen(K, 0u);
    for (uint32_t h = 0u; h < nv; ++h) {
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t q = 0u; q < 4u; ++q) {
          const uint32_t e = gnp_head_elem(h, lane, q);
          // former gated-norm CTA (t, h): thread i = 32 q + lane reads (t * nv + h) * dv + i;
          // former prep pass 2: block h, lane `lane`, component q reads col + lane + 32 q.
          V2_CHECK(e == h * kGnpDv + (32u * q + lane) && e < K && seen[e] == 0u);
          seen[e] = 1u;
        }
      }
    }
    std::vector<uint8_t> hit(K, 0u);
    for (uint32_t tid = 0u; tid < kGnpThreads; ++tid) {
      uint32_t prev = 0u;
      for (uint32_t j = 0u; gnp_n2_elem(tid, j) < K;
           ++j) {  // former pass 1: i = tid; i < K; i += 256
        const uint32_t i = gnp_n2_elem(tid, j);
        V2_CHECK(i == tid + 256u * j && hit[i] == 0u && (j == 0u || i > prev));
        hit[i] = 1u;
        prev = i;
      }
    }
    for (uint32_t i = 0u; i < K; ++i) V2_CHECK(hit[i] == 1u);
  }
  V2_CHECK(gnp_row_base(0x7FFFFFFFu, kGnpMaxK) ==
           size_t{0x7FFFFFFF000ull});  // past 2^32: no u32 wrap
  return true;
}

inline bool test_gnp_plan() {
  using pfuse::gdn_norm_prep_plan;
  using pfuse::GnpVerdict;
  alignas(16) static float f[16];
  alignas(16) static uint16_t u[16];
  const float* fm = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(f) + 2);
  const uint16_t* um = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(u) + 1);
  const auto plan = [&](const float* y, const float* z, const float* w, const uint16_t* s,
                        const uint16_t* o, const float* rs, uint32_t T, uint32_t nv, uint32_t dv,
                        uint32_t k) { return gdn_norm_prep_plan(y, z, w, s, o, rs, T, nv, dv, k); };
  V2_CHECK(plan(f, f, f, u, u, f, 2048u, 32u, 128u, 4096u) ==
           GnpVerdict::launch);  // engine GDN shape
  V2_CHECK(plan(f, f, f, u, u, f, 1u, 1u, 128u, 128u) == GnpVerdict::launch);
  V2_CHECK(plan(f, f, f, u, u, f, 0x7FFFFFFFu, 3u, 128u, 384u) == GnpVerdict::launch);
  V2_CHECK(plan(f, f, f, u, u, f, 0x80000000u, 32u, 128u, 4096u) == GnpVerdict::grid_overflow);
  V2_CHECK(plan(nullptr, f, f, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(f, nullptr, f, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(f, f, nullptr, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(f, f, f, nullptr, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(f, f, f, u, nullptr, f, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(f, f, f, u, u, nullptr, 2u, 32u, 128u, 4096u) == GnpVerdict::null_ptr);
  V2_CHECK(plan(fm, f, f, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, fm, f, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, f, fm, u, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, f, f, um, u, f, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, f, f, u, um, f, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, f, f, u, u, fm, 2u, 32u, 128u, 4096u) == GnpVerdict::misaligned);
  V2_CHECK(plan(f, f, f, u, u, f, 0u, 32u, 128u, 4096u) == GnpVerdict::bad_shape);
  V2_CHECK(plan(f, f, f, u, u, f, 2u, 0u, 128u, 0u) == GnpVerdict::bad_shape);
  V2_CHECK(plan(f, f, f, u, u, f, 2u, 32u, 64u, 2048u) == GnpVerdict::bad_shape);  // dv != 128
  V2_CHECK(plan(f, f, f, u, u, f, 2u, 33u, 128u, 4224u) ==
           GnpVerdict::bad_shape);  // K > 4096 (16 KB row)
  V2_CHECK(plan(f, f, f, u, u, f, 2u, 32u, 128u, 2048u) ==
           GnpVerdict::bad_shape);  // k_out != nv * dv
  // Extents: T <= 2^31 - 1 and K <= 4096 bound every byte extent by 2^45 < PTRDIFF_MAX (the check stays).
  return true;
}

inline bool test_moe_nb_map() {
  using namespace pfuse;
  for (const uint32_t nblk : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 16u, 512u}) {
    for (uint32_t m = 0u; m <= 4u; ++m) {
      const uint32_t nb = moe_nb_for(m, nblk);
      const uint32_t ms = moe_ms_for(nb);
      V2_CHECK((nb == 1u || nb == 2u || nb == 4u) && nblk % nb == 0u && ms * nb == 4u && ms >= m);
      V2_CHECK(m < 3u ||
               nb == 1u);  // 3 / 4 subtiles: one column block per CTA, all 4 slots (pv2 shape)
      uint32_t seen = 0u;  // accumulator slots: a bijection onto [0, 4)
      for (uint32_t i = 0u; i < ms; ++i) {
        for (uint32_t b = 0u; b < nb; ++b) {
          const uint32_t s = moe_nb_slot(i, b, nb);
          V2_CHECK(s < 4u && ((seen >> s) & 1u) == 0u);
          seen |= 1u << s;
        }
      }
      V2_CHECK(seen == 15u);
      std::vector<uint8_t> cov(nblk, 0u);  // every column block computed by exactly one active CTA
      for (uint32_t n = 0u; n < nblk; ++n) {
        if (n % nb != 0u) continue;
        for (uint32_t b = 0u; b < nb; ++b) {
          V2_CHECK(n + b < nblk && cov[n + b] == 0u);
          cov[n + b] = 1u;
        }
      }
      for (const uint8_t c : cov) V2_CHECK(c == 1u);
    }
  }
  V2_CHECK(moe_nb_for(1u, 4u) == 4u && moe_nb_for(2u, 4u) == 2u &&
           moe_nb_for(1u, 16u) == 4u);  // engine I / D
  V2_CHECK(moe_nb_for(1u, 6u) == 2u && moe_nb_for(1u, 3u) == 1u && moe_nb_for(2u, 3u) == 1u);
  return true;
}

inline bool test_moe_nb_plan() {
  using namespace pfuse;
  alignas(16) static uint8_t buf[64];
  const void* a = buf;
  const void* m2 = buf + 2;  // misaligned for every 4-byte operand
  const void* m4 =
      buf + 4;  // 4-byte aligned only: misaligned for A (16) and the pointer tables (8)
  const MoeNbTiles tl{a, a, a, a};
  const MoeNbOperand op{a, a, a, a, a, a};
  const MoeNbScatter sc{a, a, a};
  V2_CHECK(moe_nb_plan(tl, op, nullptr, 512u, 2048u, 512u, 1u) ==
           MoeNbVerdict::launch);  // engine gate / up
  V2_CHECK(moe_nb_plan(tl, op, &sc, 512u, 512u, 2048u, 8u) == MoeNbVerdict::launch);  // engine down
  V2_CHECK(moe_nb_plan(tl, op, nullptr, 65535u, 65536u, 65536u, 0u) == MoeNbVerdict::launch);
  for (int i = 0; i < 4; ++i) {
    MoeNbTiles t = tl;
    const void** f[] = {&t.d_num_tiles, &t.tile_e, &t.tile_start, &t.tile_len};
    *f[i] = nullptr;
    V2_CHECK(moe_nb_plan(t, op, &sc, 512u, 512u, 2048u, 8u) == MoeNbVerdict::null_ptr);
    *f[i] = m2;
    V2_CHECK(moe_nb_plan(t, op, &sc, 512u, 512u, 2048u, 8u) == MoeNbVerdict::misaligned);
  }
  for (int i = 0; i < 6; ++i) {
    MoeNbOperand o = op;
    const void** f[] = {&o.a_f16, &o.row_scales, &o.rates, &o.trellis_p, &o.svh_p, &o.y_out};
    *f[i] = nullptr;
    V2_CHECK(moe_nb_plan(tl, o, nullptr, 512u, 2048u, 512u, 1u) == MoeNbVerdict::null_ptr);
    *f[i] = (i == 0 || i == 3 || i == 4) ? m4 : m2;
    V2_CHECK(moe_nb_plan(tl, o, nullptr, 512u, 2048u, 512u, 1u) == MoeNbVerdict::misaligned);
  }
  for (int i = 0; i < 3; ++i) {
    MoeNbScatter s = sc;
    const void** f[] = {&s.perm_tok, &s.perm_slot, &s.perm_wt};
    *f[i] = nullptr;
    V2_CHECK(moe_nb_plan(tl, op, &s, 512u, 512u, 2048u, 8u) == MoeNbVerdict::null_ptr);
    *f[i] = m2;
    V2_CHECK(moe_nb_plan(tl, op, &s, 512u, 512u, 2048u, 8u) == MoeNbVerdict::misaligned);
  }
  for (const uint32_t bad : {0u, 64u, 2112u, 65664u}) {  // not a multiple of 128 in [128, 65536]
    V2_CHECK(moe_nb_plan(tl, op, nullptr, 512u, bad, 512u, 1u) == MoeNbVerdict::bad_shape);
    V2_CHECK(moe_nb_plan(tl, op, nullptr, 512u, 2048u, bad, 1u) == MoeNbVerdict::bad_shape);
  }
  V2_CHECK(moe_nb_plan(tl, op, nullptr, 0u, 2048u, 512u, 1u) == MoeNbVerdict::bad_shape);
  V2_CHECK(moe_nb_plan(tl, op, nullptr, 65536u, 2048u, 512u, 1u) ==
           MoeNbVerdict::bad_shape);  // grid y
  V2_CHECK(moe_nb_plan(tl, op, &sc, 512u, 512u, 2048u, 0u) ==
           MoeNbVerdict::bad_shape);  // scatter topk 0
  // pv2 mode-1 route (decided before the prep launch): engine shape -> multi-N-block; D = 128, I = 65664 (past
  // kNbMaxDim) or a null down scatter -> the former pv2 FP32 kernels.
  V2_CHECK(moe_nb_route_ok(tl, op, op, op, sc, 512u, 2048u, 512u, 8u));
  V2_CHECK(!moe_nb_route_ok(tl, op, op, op, sc, 512u, 128u, 65664u, 8u));
  V2_CHECK(!moe_nb_route_ok(tl, op, op, op, MoeNbScatter{a, nullptr, a}, 512u, 2048u, 512u, 8u));
  // Extents: max_tiles * 64 rows <= 2^22 and K, N <= 2^16 bound every byte extent by 2^40 (the check stays).
  return true;
}
#if defined(ERALLM_HAS_CUDA)
inline bool test_gnp_launcher_rejects() {
  alignas(16) static float f[16];
  alignas(16) static uint16_t u[16];
  const auto run = [&](const float* y, uint16_t* o, uint32_t T, uint32_t nv, uint32_t dv,
                       uint32_t k) {
    return pfuse::launch_gdn_norm_prep(y, f, f, u, o, f, T, nv, dv, k, 1e-6f, nullptr);
  };
  V2_CHECK(run(nullptr, u, 2u, 32u, 128u, 4096u) == cudaErrorInvalidValue);
  V2_CHECK(run(f, nullptr, 2u, 32u, 128u, 4096u) == cudaErrorInvalidValue);
  V2_CHECK(run(f, u, 0u, 32u, 128u, 4096u) == cudaErrorInvalidValue);
  V2_CHECK(run(f, u, 2u, 32u, 64u, 2048u) == cudaErrorInvalidValue);
  V2_CHECK(run(f, u, 2u, 33u, 128u, 4224u) == cudaErrorInvalidValue);
  V2_CHECK(run(f, u, 0x80000000u, 32u, 128u, 4096u) == cudaErrorInvalidValue);
  V2_CHECK(pfuse::launch_gdn_norm_prep(f, f, f, u, u, reinterpret_cast<float*>(u + 1), 2u, 32u,
                                       128u, 4096u, 1e-6f,
                                       nullptr) == cudaErrorInvalidValue);  // misaligned row_scales
  return true;
}

inline bool test_moe_nb_launcher_rejects() {
  alignas(16) static uint16_t h[16];
  alignas(16) static float f[16];
  alignas(16) static uint32_t u[16];
  alignas(16) static int32_t i[16];
  alignas(16) static int64_t l[16];
  const auto gu = [&](const uint16_t* ag, const uint16_t* au, const int64_t* tp, uint32_t mt,
                      uint32_t D, uint32_t I) {
    return pfuse::launch_moe_gu_nb(ag, au, f, f, u, i, u, u, i, tp, l, i, l, l, f, f, mt, D, I,
                                   nullptr);
  };
  const auto dn = [&](const int32_t* ps, const int64_t* tp, uint32_t mt, uint32_t I, uint32_t D,
                      uint32_t topk) {
    return pfuse::launch_moe_dn_nb(h, f, u, i, u, u, i, ps, f, i, tp, l, f, mt, I, D, topk,
                                   nullptr);
  };
  V2_CHECK(gu(nullptr, h, l, 512u, 2048u, 512u) == cudaErrorInvalidValue);  // null gate A
  V2_CHECK(gu(h, h + 1, l, 512u, 2048u, 512u) ==
           cudaErrorInvalidValue);  // up A not 16-byte aligned
  V2_CHECK(gu(h, h, reinterpret_cast<const int64_t*>(i + 1), 512u, 2048u, 512u) ==
           cudaErrorInvalidValue);
  V2_CHECK(gu(h, h, l, 0u, 2048u, 512u) == cudaErrorInvalidValue);           // max_tiles 0
  V2_CHECK(gu(h, h, l, 512u, 2112u, 512u) == cudaErrorInvalidValue);         // D % 128 != 0
  V2_CHECK(gu(h, h, l, 512u, 2048u, 65664u) == cudaErrorInvalidValue);       // I > 65536
  V2_CHECK(dn(nullptr, l, 512u, 512u, 2048u, 8u) == cudaErrorInvalidValue);  // null perm_slot
  V2_CHECK(dn(i, l, 65536u, 512u, 2048u, 8u) == cudaErrorInvalidValue);      // grid y > 65535
  V2_CHECK(dn(i, l, 512u, 512u, 2048u, 0u) == cudaErrorInvalidValue);        // topk 0
  V2_CHECK(dn(i, nullptr, 512u, 512u, 2048u, 8u) ==
           cudaErrorInvalidValue);  // null down trellis table
  return true;
}

inline bool test_union_launcher_rejects() {
  alignas(16) static uint16_t qkv[64];
  alignas(16) static float gate_o[8];
  alignas(16) static int32_t sel[4];
  alignas(16) static uint32_t scr[4];
  const size_t big = size_t{1} << 30;
  const auto run = [&](const uint16_t* q, float* o, uint32_t* s, size_t cap, uint32_t nq,
                       uint32_t nkv) {
    return q4qsa2::launch_qsa_prefill_union_gqa(q, qkv + 8, qkv + 16, gate_o, sel, o, s, cap, 32u,
                                                2048u, nq, nkv, 4u, 512u, nullptr);
  };
  V2_CHECK(run(nullptr, gate_o, scr, big, 16u, 2u) == cudaErrorInvalidValue);  // null Q
  V2_CHECK(run(qkv + 1, gate_o, scr, big, 16u, 2u) ==
           cudaErrorInvalidValue);  // Q not 16-byte aligned
  V2_CHECK(q4qsa2::launch_qsa_prefill_union_gqa(qkv, nullptr, qkv + 16, gate_o, sel, gate_o, scr,
                                                big, 32u, 2048u, 16u, 2u, 4u, 512u,
                                                nullptr) == cudaErrorInvalidValue);  // null K
  V2_CHECK(q4qsa2::launch_qsa_prefill_union_gqa(qkv, qkv + 8, nullptr, gate_o, sel, gate_o, scr,
                                                big, 32u, 2048u, 16u, 2u, 4u, 512u,
                                                nullptr) == cudaErrorInvalidValue);  // null V
  V2_CHECK(run(qkv, nullptr, scr, big, 16u, 2u) == cudaErrorInvalidValue);           // null O
  V2_CHECK(run(qkv, gate_o, nullptr, big, 16u, 2u) == cudaErrorInvalidValue);        // null scratch
  V2_CHECK(run(qkv, gate_o, scr, big, 16u, 0u) == cudaErrorInvalidValue);            // nkv == 0
  V2_CHECK(run(qkv, gate_o, scr, big, 16u, 3u) == cudaErrorInvalidValue);  // nq % nkv != 0
  V2_CHECK(run(qkv, gate_o, scr, static_cast<size_t>(PTRDIFF_MAX) / 4u + 1u, 16u, 2u) ==
           cudaErrorInvalidValue);
  V2_CHECK(run(qkv, gate_o, scr, 2u, 16u, 2u) == cudaErrorInvalidValue);  // no room for one block
  return true;
}
#endif

inline bool run_all_prefill_fusion_tests() {
  bool ok = test_union_lpt_slot() && test_union_gqa_args_ok() && test_gnp_maps() &&
            test_gnp_plan() && test_moe_nb_map() && test_moe_nb_plan();
#if defined(ERALLM_HAS_CUDA)
  ok = ok && test_union_launcher_rejects() && test_gnp_launcher_rejects() &&
       test_moe_nb_launcher_rejects();
#endif
  return ok;
}

}  // namespace pfuse_test
