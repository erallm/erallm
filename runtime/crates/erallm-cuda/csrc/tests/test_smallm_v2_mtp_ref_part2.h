// Textual continuation of test_smallm_v2_mtp_ref.h (split to satisfy the 800-line source limit).
// Included exactly once by test_smallm_v2_mtp_ref.h; not a standalone header.

// Last-CTA protocol (one 128-col CTA): splits arrive in `perm` order, store (v, e) partials at
// PART_STRIDE, bump the counter; the CTA that observes split_k - 1 folds 0..split_k-1 in ascending
// order and resets the counter.
inline bool protocol_run(const ChunkData& cd, uint32_t K, uint32_t sk,
                         const std::vector<uint32_t>& perm, uint32_t& ctr, Acc& out) {
  std::vector<float> ws(static_cast<size_t>(sk) * smv2::PART_STRIDE,
                        std::numeric_limits<float>::quiet_NaN());
  bool finished = false;
  for (uint32_t a = 0u; a < sk; ++a) {
    const uint32_t s = perm[a];
    for (uint32_t t = 0u; t < MT; ++t) {
      for (uint32_t n = 0u; n < NC; ++n) {
        const Partial pt = split_partial(cd, K, sk, s, t, n);
        ws[s * smv2::PART_STRIDE + t * NC + n] = pt.tot;
        ws[s * smv2::PART_STRIDE + smv2::PART_FLOATS + t * NC + n] = pt.e;
      }
    }
    if (ctr++ == sk - 1u) {
      out.acc.assign(static_cast<size_t>(MT) * NC, 0.0f);
      out.ex.assign(static_cast<size_t>(MT) * NC, smv2::EXP_ZERO);
      for (uint32_t i = 0u; i < MT * NC; ++i) {
        for (uint32_t q = 0u; q < sk; ++q) {
          smv2::xf_fold(out.acc[i], out.ex[i], ws[q * smv2::PART_STRIDE + i],
                        ws[q * smv2::PART_STRIDE + smv2::PART_FLOATS + i]);
        }
      }
      ctr = 0u;
      finished = (a == sk - 1u);
    }
  }
  return finished;
}

struct RateReport {
  double v1 = 0.0, m1 = 0.0, m2 = 0.0;
};

template <uint32_t R>
bool verify_rate(uint64_t seed, RateReport& worst) {
  const uint32_t sks[4] = {1u, 2u, 4u, 8u};
  const Kind kinds[3] = {Kind::Normal, Kind::Spike, Kind::Small};
  SplitMix64 rng(seed ^ (static_cast<uint64_t>(R) << 24u));
  Problem p;
  p.K = 4096u;  // 8 full chunks -> split_k up to 8 with >= 1 chunk per split
  decode_weights<R>(p, rng);
  for (const Kind kind : kinds) {
    fill_inputs(p, kind, rng);
    std::vector<double> y_ref, pre;
    oracle(p, y_ref, pre);
    const ChunkData c1 = compute_chunks(p, smv2::MODE_HILO);
    const ChunkData c2 = compute_chunks(p, smv2::MODE_SINGLE);
    const ChunkData cv = compute_chunks(p, MODE_V1);
    SMV2_REQUIRE(track_finite(worst.v1, rel_l2(run_kernel_model(p, cv, 1u), y_ref, MT)));
    for (const uint32_t sk : sks) {
      SMV2_REQUIRE(smv2::normalize_split_k(p.K, sk) == sk);
      const double e1 = rel_l2(run_kernel_model(p, c1, sk), y_ref, MT);
      const double e2 = rel_l2(run_kernel_model(p, c2, sk), y_ref, MT);
      SMV2_REQUIRE(track_finite(worst.m1, e1));
      SMV2_REQUIRE(track_finite(worst.m2, e2));
      SMV2_REQUIRE(e1 < 1e-5);
      SMV2_REQUIRE(e2 < 5e-4);
    }
  }
  // Arrival-order determinism (normal inputs, mode 1 and 2): every permutation is bit-identical and
  // the counter returns to 0 after each launch (graph replay safe).
  fill_inputs(p, Kind::Normal, rng);
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    for (const uint32_t sk : {2u, 4u, 8u}) {
      const Acc ref = reduce_fixed_order(cd, p.K, sk);
      std::vector<uint32_t> perm(sk);
      for (uint32_t i = 0u; i < sk; ++i) perm[i] = i;
      uint32_t ctr = 0u;
      for (uint32_t trial = 0u; trial < 6u; ++trial) {
        for (uint32_t i = sk - 1u; i > 0u; --i) std::swap(perm[i], perm[rng.next_u64() % (i + 1u)]);
        Acc acc;
        SMV2_REQUIRE(protocol_run(cd, p.K, sk, perm, ctr, acc));
        SMV2_REQUIRE(ctr == 0u);
        SMV2_REQUIRE(std::memcmp(acc.acc.data(), ref.acc.data(), ref.acc.size() * sizeof(float)) ==
                     0);
        SMV2_REQUIRE(std::memcmp(acc.ex.data(), ref.ex.data(), ref.ex.size() * sizeof(float)) == 0);
      }
    }
  }
  return true;
}

// Extreme (|x| = 1e37), zero and non-finite rows for one rate.
template <uint32_t R>
bool verify_edge_rows(uint64_t seed, double& ext_m1, double& ext_m2, double& ext_y_max) {
  SplitMix64 rng(seed ^ (static_cast<uint64_t>(R) << 40u));
  Problem p;
  p.K = 2048u;
  decode_weights<R>(p, rng);

  // (a) Extreme: v1 operands / accumulators go non-finite; v2 operands stay < 2^15 and the
  // (v, e) accumulator v x 2^e matches FP64. The true output itself exceeds FLT_MAX at this scale
  // (svh ~ 1); the svh = 1/128 case with a representable output is `test_astra_epilogue_overflow`.
  fill_inputs(p, Kind::Extreme, rng);
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  for (const double v : y_ref) ext_y_max = std::max(ext_y_max, std::fabs(v));
  float op_v1 = 0.0f, op_m1 = 0.0f, op_m2 = 0.0f;
  const ChunkData cv = compute_chunks(p, MODE_V1, &op_v1);
  const ChunkData c1 = compute_chunks(p, smv2::MODE_HILO, &op_m1);
  const ChunkData c2 = compute_chunks(p, smv2::MODE_SINGLE, &op_m2);
  SMV2_REQUIRE(op_m1 <= 32768.0f && op_m2 <= 32768.0f);
  const Acc av = reduce_fixed_order(cv, p.K, 1u);
  bool v1_nonfinite = false;
  for (const float v : av.acc) v1_nonfinite = v1_nonfinite || !std::isfinite(v);
  SMV2_REQUIRE(v1_nonfinite);
  for (const uint32_t sk : {1u, 2u, 4u}) {
    const Acc a1 = reduce_fixed_order(c1, p.K, sk);
    const Acc a2 = reduce_fixed_order(c2, p.K, sk);
    for (size_t i = 0u; i < a1.acc.size(); ++i)
      SMV2_REQUIRE(std::isfinite(a1.acc[i]) && std::isfinite(a2.acc[i]));
    for (const float e : a1.ex)
      SMV2_REQUIRE(e == smv2::EXP_ZERO || (std::isfinite(e) && e == std::floor(e)));
    SMV2_REQUIRE(track_finite(ext_m1, rel_l2(acc_pre_domain(a1), pre, MT)));
    SMV2_REQUIRE(track_finite(ext_m2, rel_l2(acc_pre_domain(a2), pre, MT)));
  }
  SMV2_REQUIRE(ext_m1 < 1e-5 && ext_m2 < 5e-4);

  // (b) Zero row -> exact 0; NaN row and +inf row -> all-NaN outputs; other rows stay finite.
  fill_inputs(p, Kind::Normal, rng);
  for (uint32_t k = 0u; k < p.K; ++k) p.x[k] = 0.0f;
  p.x[static_cast<size_t>(1u) * p.K + 777u] = std::numeric_limits<float>::quiet_NaN();
  p.x[static_cast<size_t>(2u) * p.K + 1500u] = std::numeric_limits<float>::infinity();
  for (const int mode : {MODE_V1, smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    for (const uint32_t sk : {1u, 2u, 4u}) {
      if (mode == MODE_V1 && sk > 1u) continue;
      const std::vector<float> y = run_kernel_model(p, cd, sk);
      for (uint32_t n = 0u; n < NC; ++n) {
        SMV2_REQUIRE(y[n] == 0.0f);
        SMV2_REQUIRE(std::isnan(y[NC + n]) && std::isnan(y[2u * NC + n]));
        for (uint32_t t = 3u; t < MT; ++t) SMV2_REQUIRE(std::isfinite(y[t * NC + n]));
      }
    }
  }
  return true;
}

inline bool test_planning_env_probe_gate5() {
  // Recommended split-K on 4090-shaped verify GEMMs (K = 2560 -> 5 full chunks).
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(20u, 2560u) ==
               5u);  // gdn.out N=2560: 20 -> 100 CTAs
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(4u, 2560u) == 5u);  // attn.k/v N=512
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(8u, 2560u) == 5u);  // shared_expert N=1024
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(64u, 4096u) == 2u);
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(128u, 4096u) == 1u);
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(1200u, 2560u) == 1u);  // lm_head
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(4u, 640u) == 1u);      // < 2 full chunks
  SMV2_REQUIRE(smv2::recommended_smallm_split_k(0u, 4096u) == 1u);
  for (uint32_t K = 128u; K <= 8192u; K += 128u) {
    const uint32_t nch = smv2::num_chunks(K);
    for (uint32_t blks = 1u; blks <= 200u; ++blks) {
      const uint32_t sk = smv2::recommended_smallm_split_k(blks, K);
      SMV2_REQUIRE(sk >= 1u && sk <= smv2::MAX_SPLIT_K);
      SMV2_REQUIRE(sk == 1u || sk <= K / smv2::CHUNK_K);
      SMV2_REQUIRE((sk - 1u) * smv2::chunks_per_split(K, sk) < nch);  // no empty split
      SMV2_REQUIRE(blks >= smv2::TARGET_CTAS ? sk == 1u : true);
      const size_t groups = blks;
      const uint32_t cl = smv2::clamp_split_k_to_scratch(K, sk, groups, 4096u, 1u << 14u);
      SMV2_REQUIRE(cl >= 1u && cl <= sk && (cl == 1u || groups * cl * smv2::PART_STRIDE <= 4096u));
      SMV2_REQUIRE(smv2::clamp_split_k_to_scratch(K, sk, groups, smv2::WS_FLOATS, 0u) == 1u);
      SMV2_REQUIRE(smv2::plan_split_k(smv2::Ws{}, blks, groups, K) ==
                   1u);  // no scratch -> no split
    }
  }
  // Strict env parsing and Gate 5 sizing.
  SMV2_REQUIRE(trellis::pv2::parse_mode_value(nullptr, 2) == 0 &&
               trellis::pv2::parse_mode_value("", 2) == 0);
  SMV2_REQUIRE(trellis::pv2::parse_mode_value("0", 2) == 0 &&
               trellis::pv2::parse_mode_value("1", 2) == 1);
  SMV2_REQUIRE(trellis::pv2::parse_mode_value("2", 2) == 2 &&
               trellis::pv2::parse_mode_value("3", 2) == -1);
  SMV2_REQUIRE(trellis::pv2::parse_mode_value("12", 2) == -1 &&
               trellis::pv2::parse_mode_value("x", 2) == -1);
  SMV2_REQUIRE(smv2::ws_floats_for_mode(0) == 0u && smv2::ctr_slots_for_mode(0) == 0u);
  SMV2_REQUIRE(smv2::ws_floats_for_mode(-1) == 0u && smv2::ctr_slots_for_mode(3) == 0u);
  SMV2_REQUIRE(smv2::ws_floats_for_mode(1) == smv2::WS_FLOATS &&
               smv2::ctr_slots_for_mode(2) == smv2::CTR_SLOTS);
  SMV2_REQUIRE(erallm::mtpc::ctl_words_for_graph(false) == 0u &&
               erallm::mtpc::ctl_words_for_graph(true) == 4u);
  bool invalid = true;
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts(nullptr, &invalid) == 2u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("", &invalid) == 2u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("3", &invalid) == 3u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("4", &invalid) == 4u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("1", &invalid) == 1u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("2", &invalid) == 2u && !invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("0", &invalid) == 2u && invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts(" 1", &invalid) == 2u && invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("5", &invalid) == 2u && invalid);
  SMV2_REQUIRE(erallm::mtpc::resolve_mtp_max_drafts("44", &invalid) == 2u && invalid);
  SMV2_REQUIRE(erallm::mtpc::parse_mtp_graph(nullptr) == 0 &&
               erallm::mtpc::parse_mtp_graph("0") == 0);
  SMV2_REQUIRE(erallm::mtpc::parse_mtp_graph("1") == 1 && erallm::mtpc::parse_mtp_graph("2") == -1);
  SMV2_REQUIRE(erallm::mtpc::parse_mtp_graph("on") == -1);

  // sm80 probe reuse: below sm80 never queries the image; sm_75 PTX on sm_89 rejected; errors propagate
  // without poisoning the cache.
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  bool ok = true;
  int func_calls = 0;
  int e = trellis::pv2::probe_sm80_mma_impl(
      0, cache,
      [](int, int* m) {
        *m = 7;
        return 0;
      },
      [&](int*, int*) {
        ++func_calls;
        return 0;
      },
      &ok);
  SMV2_REQUIRE(e == 0 && !ok && func_calls == 0 && cache[0].load() == 2);
  e = trellis::pv2::probe_sm80_mma_impl(
      1, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int* pv, int* bv) {
        *pv = 75;
        *bv = 89;
        return 0;
      },
      &ok);
  SMV2_REQUIRE(e == 0 && !ok && cache[1].load() == 2);
  e = trellis::pv2::probe_sm80_mma_impl(
      2, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int*, int*) { return 700; }, &ok);
  SMV2_REQUIRE(e == 700 && cache[2].load() == 0);
  e = trellis::pv2::probe_sm80_mma_impl(
      2, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int* pv, int* bv) {
        *pv = 89;
        *bv = 89;
        return 0;
      },
      &ok);
  SMV2_REQUIRE(e == 0 && ok && cache[2].load() == 1);
  SMV2_REQUIRE(smv2::smem_bytes(smv2::MODE_HILO) == 17796u &&
               smv2::smem_bytes(smv2::MODE_SINGLE) == 9604u);
  return true;
}

// ---------------------------------------------------------------------------------------------
// MTP chain state machine (mirrors `run_mtp_chain` + commit / draft_initial KV bookkeeping).
// ---------------------------------------------------------------------------------------------
struct MtpModel {
  int32_t max_seq = 0, pos = 0, kv_len = 0;
  std::vector<int64_t> tok;   // token written at KV row (-1 = never)
  std::vector<int32_t> rope;  // RoPE position used for that row
  std::vector<uint8_t> committed;
};

inline uint32_t synth_draft(uint32_t prev) {
  return (prev * 2654435761u + 12345u) % 50000u;
}

// Chain steps 1..limit-1 after d1 = drafts[0]; checks indexing, causal context and invariants.
inline bool run_chain(MtpModel& m, uint32_t limit, uint32_t* drafts, uint32_t& produced) {
  const int32_t kv0 = m.kv_len;
  produced = 1u;
  for (uint32_t s = 1u; s < limit; ++s) {
    const erallm::mtpc::ChainStep cs = erallm::mtpc::chain_step_plan(m.kv_len, m.pos, s, m.max_seq);
    const bool expect_ok = (m.kv_len + static_cast<int32_t>(s) - 1 < m.max_seq) &&
                           (m.pos + static_cast<int32_t>(s) - 1 < m.max_seq);
    SMV2_REQUIRE(cs.ok == expect_ok);
    if (!cs.ok) break;
    SMV2_REQUIRE(cs.kv_base == static_cast<uint32_t>(m.kv_len) + s - 1u);
    SMV2_REQUIRE(cs.rope_base == static_cast<uint32_t>(m.pos) + s - 1u);
    SMV2_REQUIRE(erallm::mtpc::graph_step_eligible(cs) == (m.kv_len == m.pos));
    for (uint32_t j = 0u; j + 1u < s; ++j) {  // context: earlier speculative rows of this chain
      SMV2_REQUIRE(m.tok[static_cast<size_t>(m.kv_len) + j] == drafts[j] &&
                   !m.committed[static_cast<size_t>(m.kv_len) + j]);
    }
    m.tok[cs.kv_base] = drafts[s - 1u];
    m.rope[cs.kv_base] = static_cast<int32_t>(cs.rope_base);
    m.committed[cs.kv_base] = 0u;
    drafts[s] = synth_draft(drafts[s - 1u]);
    produced = s + 1u;
  }
  SMV2_REQUIRE(m.kv_len == kv0);  // speculative drafts never advance mtp_kv_len
  return true;
}

inline bool prefix_valid(const MtpModel& m) {
  for (int32_t r = 0; r < m.kv_len; ++r) {
    if (!m.committed[static_cast<size_t>(r)] || m.rope[static_cast<size_t>(r)] != r) return false;
  }
  return true;
}

inline bool test_mtp_chain_state_machine() {
  // Legacy d2 equivalence at the default cap: step 1 == (kv < max_seq && pos < max_seq) at (kv, pos).
  SplitMix64 rng(0xD1D4u);
  for (uint32_t i = 0u; i < 20000u; ++i) {
    const int32_t ms = 1 + static_cast<int32_t>(rng.next_u64() % 64u);
    const int32_t kv = static_cast<int32_t>(rng.next_u64() % 70u),
                  ps = static_cast<int32_t>(rng.next_u64() % 70u);
    const erallm::mtpc::ChainStep cs = erallm::mtpc::chain_step_plan(kv, ps, 1u, ms);
    SMV2_REQUIRE(cs.ok == (kv < ms && ps < ms));
    SMV2_REQUIRE(!cs.ok || (cs.kv_base == static_cast<uint32_t>(kv) &&
                            cs.rope_base == static_cast<uint32_t>(ps)));
  }
  SMV2_REQUIRE(!erallm::mtpc::chain_step_plan(3, 3, 0u, 16).ok &&
               !erallm::mtpc::chain_step_plan(-1, 3, 1u, 16).ok);

  uint64_t drafts_total = 0u, rejections = 0u, boundary_stops = 0u;
  for (uint32_t trial = 0u; trial < 400u; ++trial) {
    MtpModel m;
    m.max_seq = 24 + static_cast<int32_t>(rng.next_u64() % 40u);
    m.tok.assign(static_cast<size_t>(m.max_seq), -1);
    m.rope.assign(static_cast<size_t>(m.max_seq), -1);
    m.committed.assign(static_cast<size_t>(m.max_seq), 0u);
    const int32_t p0 =
        1 + static_cast<int32_t>(rng.next_u64() % 8u);  // prefill rows 0..p0-2, last_h at p0-1
    for (int32_t r = 0; r + 1 < p0; ++r) {
      m.tok[static_cast<size_t>(r)] = 7;
      m.rope[static_cast<size_t>(r)] = r;
      m.committed[static_cast<size_t>(r)] = 1u;
    }
    m.kv_len = p0 - 1;
    m.pos = p0;
    const uint32_t limit = 1u + static_cast<uint32_t>(rng.next_u64() % 4u);  // caps 1..4
    uint32_t drafts[erallm::mtpc::MAX_DRAFTS_CAP] = {};
    uint32_t produced = 0u;
    // mtp_draft_initial: anchor row at (kv_len, pos - 1), then chain from (kv_len + 1, pos).
    m.tok[static_cast<size_t>(m.kv_len)] = 9;
    m.rope[static_cast<size_t>(m.kv_len)] = m.pos - 1;
    m.committed[static_cast<size_t>(m.kv_len)] = 1u;
    m.kv_len += 1;
    drafts[0] = synth_draft(9u);
    if (!run_chain(m, limit, drafts, produced)) return false;
    SMV2_REQUIRE(prefix_valid(m));
    while (m.pos < m.max_seq) {
      // Verify accepts 1..(produced + 1) tokens (bonus included), capped by max_seq; commit rows
      // overwrite speculative rows from kv_len on (requires kv_len == pos).
      SMV2_REQUIRE(m.kv_len == m.pos);
      uint32_t acc = 1u + static_cast<uint32_t>(rng.next_u64() % (produced + 1u));
      acc = std::min<uint32_t>(acc, static_cast<uint32_t>(m.max_seq - m.pos));
      if (acc < produced + 1u) ++rejections;
      for (uint32_t i = 0u; i < acc; ++i) {
        const size_t r = static_cast<size_t>(m.kv_len) + i;
        m.tok[r] = (i + 1u < acc) ? drafts[i] : 4242;
        m.rope[r] = m.pos + static_cast<int32_t>(i);
        m.committed[r] = 1u;
      }
      m.kv_len += static_cast<int32_t>(acc);
      m.pos += static_cast<int32_t>(acc);
      SMV2_REQUIRE(prefix_valid(m));
      if (m.pos >= m.max_seq) break;
      drafts[0] = synth_draft(4242u + acc);
      if (!run_chain(m, limit, drafts, produced)) return false;
      if (produced < limit) ++boundary_stops;
      drafts_total += produced;
      SMV2_REQUIRE(prefix_valid(m));
      for (int32_t r = m.kv_len; r < m.max_seq;
           ++r) {  // only speculative or untouched rows past the prefix
        SMV2_REQUIRE(m.tok[static_cast<size_t>(r)] == -1 || !m.committed[static_cast<size_t>(r)] ||
                     r < m.kv_len + 1);
      }
    }
  }
  std::printf(
      "      mtp chain: 400 sequences, %llu drafts, %llu partial rejections, %llu max_seq-clamped "
      "chains\n",
      static_cast<unsigned long long>(drafts_total), static_cast<unsigned long long>(rejections),
      static_cast<unsigned long long>(boundary_stops));
  SMV2_REQUIRE(rejections > 0u && boundary_stops > 0u);
  return true;
}

}  // namespace smv2_test

// clang-format off
#include "test_smallm_v2_edge_ref.h"
#include "test_smallm_v2_r2_ref.h"
#include "test_smallm_v2_r5_ref.h"
#include "test_smallm_v2_r6_ref.h"
#include "test_smallm_v2_r8_ref.h"
// clang-format on

namespace smv2_test {

inline bool run_all_smallm_v2_mtp_tests() {
  RateReport worst;
  double ext_m1 = 0.0, ext_m2 = 0.0, ext_y = 0.0;
#define SMV2_RATE(R)                                             \
  if (!verify_rate<R##u>(0x5A11u, worst) ||                      \
      !verify_edge_rows<R##u>(0xED6Eu, ext_m1, ext_m2, ext_y)) { \
    std::fprintf(stderr, "[smv2] rate %u failed\n", R##u);       \
    return false;                                                \
  }
  TRELLIS_FOR_EACH_STQ_RATE(SMV2_RATE)
#undef SMV2_RATE
  std::printf(
      "      9 rates x {normal,spike,small} K=4096, worst rel_l2 vs FP64: v1 %.2e | mode1 %.2e (sk "
      "1/2/4/8) | mode2 %.2e\n",
      worst.v1, worst.m1, worst.m2);
  std::printf(
      "      |x|=1e37: v1 accum non-finite; v2 accum v x 2^e rel_l2 mode1 %.2e mode2 %.2e; FP64 "
      "max|y| %.2e (> FLT_MAX: %s)\n",
      ext_m1, ext_m2, ext_y, ext_y > static_cast<double>(FLT_MAX) ? "yes" : "no");
  if (!run_all_smallm_v2_edge_tests() || !run_all_smallm_v2_r2_tests() ||
      !run_all_smallm_v2_r5_tests() || !run_all_smallm_v2_r6_tests() ||
      !run_all_smallm_v2_r8_tests()) {
    return false;
  }
  if (!test_planning_env_probe_gate5()) return false;
  return test_mtp_chain_state_machine();
}

}  // namespace smv2_test
