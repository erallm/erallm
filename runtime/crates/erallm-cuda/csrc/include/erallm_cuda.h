#ifndef ERALLM_CUDA_H
#define ERALLM_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ErallmCudaEngine ErallmCudaEngine;

enum {
  ERALLM_CUDA_DTYPE_F32 = 0,
  ERALLM_CUDA_DTYPE_F16 = 1,
  ERALLM_CUDA_DTYPE_BF16 = 2,
  ERALLM_CUDA_DTYPE_U16 = 3,
  ERALLM_CUDA_DTYPE_I32 = 4,
  ERALLM_CUDA_DTYPE_U32 = 5,
  ERALLM_CUDA_DTYPE_I64 = 6,
  ERALLM_CUDA_DTYPE_U8 = 7
};

enum {
  ERALLM_CUDA_PROBIT_FLAG_CHEAP = 1u << 0,
  ERALLM_CUDA_PROBIT_FLAG_TAPER = 1u << 1,
  ERALLM_CUDA_PROBIT_FLAG_STATS = 1u << 2,
  ERALLM_CUDA_PROBIT_FLAG_K10 = 1u << 3
};

typedef struct ErallmCudaTensorView {
  const char* name;
  const uint8_t* data;
  size_t nbytes;
  int32_t dtype;
  int32_t ndim;
  int64_t shape[4];
} ErallmCudaTensorView;

typedef struct ErallmCudaQuantHint {
  const char* name;
  int32_t bits;
  int32_t group_size;
} ErallmCudaQuantHint;

typedef struct ErallmCudaModelConfig {
  int32_t num_hidden_layers;
  int32_t hidden_size;
  int32_t hc_count;
  int32_t hc_lowrank;
  int32_t moe_intermediate_size;
  int32_t num_experts;
  int32_t num_experts_per_tok;
  int32_t norm_topk_prob;
  float rms_norm_eps;
  float ple_weight_scale;

  int32_t linear_num_key_heads;
  int32_t linear_num_value_heads;
  int32_t linear_key_head_dim;
  int32_t linear_value_head_dim;
  int32_t linear_conv_kernel_dim;

  int32_t num_attention_heads;
  int32_t num_key_value_heads;
  int32_t head_dim;
  int32_t rot_dim;
  int32_t indexer_n_heads;
  int32_t indexer_kv_heads;
  int32_t indexer_head_dim;
  int32_t indexer_compress_ratio;
  int32_t indexer_budget;

  int32_t ple_conv_kernel_size;
  int32_t ple_dilation;
  int32_t ple_embed_dim;
  int32_t vocab_size;
  int32_t max_seq;
  int32_t device_id;
  int32_t default_quant_bits;
  int32_t default_quant_group_size;
  uint64_t host_ram_ple_embed_bytes;
  // 1 = the 12 plus-one RMSNorm families store zero-centred HF `w` (`norm_convention = "zero_centred"`): the loader
  // uploads `1.0f + w` in FP32. 0 = folded `bf16(1 + w)` (default v1). `linear_attn.norm.weight` is never shifted.
  int32_t norm_zero_centred;
  int32_t reserved_cfg;  // must be 0
} ErallmCudaModelConfig;

typedef int32_t (*ErallmEmbedLookupBf16Fn)(void* ctx, const uint32_t* token_ids, size_t n,
                                           uint16_t* dst_bf16);

typedef int32_t (*ErallmPleStepBatchBf16Fn)(void* ctx, const uint32_t* token_ids, size_t n,
                                            uint32_t reset_hasher, uint16_t* dst_bf16);

typedef struct ErallmCudaBundleView {
  ErallmCudaModelConfig config;
  const uint8_t* layer_is_linear;
  const uint8_t* layer_has_ple;
  const float* rope_cos;
  const float* rope_sin;
  size_t rope_len;
  const ErallmCudaTensorView* tensors;
  size_t num_tensors;
  const ErallmCudaQuantHint* quant_overrides;
  size_t num_quant_overrides;
  void* host_ctx;
  ErallmEmbedLookupBf16Fn embed_lookup_bf16;
  ErallmPleStepBatchBf16Fn ple_step_batch_bf16;
  // 1 = load and draft with the MTP head when the bundle carries one; 0 = never load it.
  // Resolved from the CLI `--speculative` mode by the Rust caller; `ERALLM_CUDA_MTP=0` can only
  // further disable it (dev knob).
  int32_t mtp_enabled;
  int32_t reserved_flags;  // must be 0
  // Opt-in calibrated probit soft-boundary MoE routing (`_v5`). Off: `probit_sigmas == NULL`,
  // `probit_num_sigmas == 0`, `probit_tau == 0`, `probit_flags == 0`, `probit_taper_lo == 0` (hard top-K).
  // On: `probit_num_sigmas == num_hidden_layers` per-layer `sigma_l` (finite, >= 0, at least one > 0), `probit_tau`
  // finite > 0, `probit_flags` subset of `ERALLM_CUDA_PROBIT_FLAG_*` (`FLAG_CHEAP` and `FLAG_K10` mutually
  // exclusive), `probit_taper_lo` in `[0, probit_tau)` when `ERALLM_CUDA_PROBIT_FLAG_TAPER` is set (else 0);
  // requires `num_experts_per_tok == 8`, `norm_topk_prob == 1`, and `num_experts` in `9..=256` (`10..=256` with
  // `FLAG_K10`). The engine routes `num_experts_per_tok + 1` (or `+ 2` with `FLAG_K10`) experts per token; MTP stays
  // hard top-8 with dead-slot sentinels in extra slots.
  const float* probit_sigmas;
  size_t probit_num_sigmas;
  float probit_tau;
  uint32_t probit_flags;
  float probit_taper_lo;
  uint32_t reserved_probit;  // must be 0
} ErallmCudaBundleView;

typedef struct ErallmCudaProbitStats {
  uint64_t extra_dispatches;
  uint64_t total_token_layers;
} ErallmCudaProbitStats;

typedef struct ErallmCudaMemStats {
  double vram_weights_gib;
  double vram_allocated_gib;
  double vram_peak_gib;
  double host_ram_ple_embed_gib;
  double host_ram_peak_gib;
  int32_t cuda_graph_enabled;
  int32_t reserved;
} ErallmCudaMemStats;

/* `_v5`: 280-byte ErallmCudaBundleView (144-byte config; probit mode/taper/stats fields appended). The `_v4`
 * (272-byte), `_v3` (248-byte), and `_v2` symbols are intentionally not exported, so a stale caller fails to link
 * instead of reading shifted pointers. */
ErallmCudaEngine* erallm_cuda_engine_create_v5(const ErallmCudaBundleView* view, char* err_buf,
                                               size_t err_cap);

void erallm_cuda_engine_destroy(ErallmCudaEngine* eng);

int32_t erallm_cuda_engine_reset(ErallmCudaEngine* eng, char* err_buf, size_t err_cap);

int32_t erallm_cuda_prefill(ErallmCudaEngine* eng, const uint32_t* token_ids, size_t n_tokens,
                            uint32_t* out_next_token, char* err_buf, size_t err_cap);

int32_t erallm_cuda_decode_step(ErallmCudaEngine* eng, uint32_t token_id, uint32_t* out_next_token,
                                char* err_buf, size_t err_cap);

int32_t erallm_cuda_prefill_logits(ErallmCudaEngine* eng, const uint32_t* token_ids,
                                   size_t n_tokens, float* out_logits, size_t logits_len,
                                   char* err_buf, size_t err_cap);

int32_t erallm_cuda_decode_step_logits(ErallmCudaEngine* eng, uint32_t token_id, float* out_logits,
                                       size_t logits_len, char* err_buf, size_t err_cap);

/* A latched (`engine_corrupted`) engine fails every entry below until `erallm_cuda_engine_reset` succeeds:
 * memory_stats -> -1 with a message, vocab_size -> 0, has_mtp -> -1, mtp_max_drafts -> 0. */
int32_t erallm_cuda_memory_stats(const ErallmCudaEngine* eng, ErallmCudaMemStats* out_stats,
                                 char* err_buf, size_t err_cap);

/* Exact native 9th-expert dispatch telemetry accumulated across routed trunk token-layers.
 * Returns {0, 0} without touching CUDA when probit routing is off; if `reset != 0`, zeros the counters after read. */
int32_t erallm_cuda_probit_stats(ErallmCudaEngine* eng, ErallmCudaProbitStats* out_stats,
                                 int32_t reset, char* err_buf, size_t err_cap);

int32_t erallm_cuda_vocab_size(const ErallmCudaEngine* eng);

/* Speculative Multi-Row Verify (M=1..6), Delayed-Commit GDN, & Native Qwen4 MTP */
int32_t erallm_cuda_has_mtp(
    const ErallmCudaEngine* eng); /* 1 | 0; -1 for a null or latched engine */
/* This engine's validated ERALLM_CUDA_MTP_MAX_DRAFTS (1..4, parsed once at init); 0 for a null or latched engine.
 * The single source of the draft cap for the host adapter and for the `want_drafts` checks below. */
int32_t erallm_cuda_mtp_max_drafts(const ErallmCudaEngine* eng);

int32_t erallm_cuda_verify_step(ErallmCudaEngine* eng, const uint32_t* cand_tokens, size_t n_cand,
                                uint32_t* out_greedy_tokens, char* err_buf, size_t err_cap);

int32_t erallm_cuda_verify_step_logits(ErallmCudaEngine* eng, const uint32_t* cand_tokens,
                                       size_t n_cand, float* out_logits, size_t logits_len,
                                       char* err_buf, size_t err_cap);

int32_t erallm_cuda_spec_commit_and_draft(ErallmCudaEngine* eng, size_t accepted_count,
                                          const uint32_t* accepted_greedy, size_t want_drafts,
                                          uint32_t* out_drafts, float* out_probs,
                                          size_t* out_drafts_len, char* err_buf, size_t err_cap);

int32_t erallm_cuda_mtp_draft_initial(ErallmCudaEngine* eng, uint32_t anchor_token,
                                      size_t want_drafts, uint32_t* out_drafts, float* out_probs,
                                      size_t* out_drafts_len, char* err_buf, size_t err_cap);

int32_t erallm_cuda_flush_spec(ErallmCudaEngine* eng, char* err_buf, size_t err_cap);

/* Hybrid Prefix Cache (GDN + Conv + PLE + QSA KV + Indexer + MTP KV Snapshot/Restore) */
typedef struct ErallmCudaPrefixSnapshot ErallmCudaPrefixSnapshot;

ErallmCudaPrefixSnapshot* erallm_cuda_prefix_snapshot_create(ErallmCudaEngine* eng,
                                                             uint32_t last_next_token,
                                                             char* err_buf, size_t err_cap);

int32_t erallm_cuda_prefix_snapshot_restore(ErallmCudaEngine* eng,
                                            const ErallmCudaPrefixSnapshot* snap,
                                            uint32_t* out_last_next_token, char* err_buf,
                                            size_t err_cap);

size_t erallm_cuda_prefix_snapshot_bytes(const ErallmCudaPrefixSnapshot* snap);

void erallm_cuda_prefix_snapshot_destroy(ErallmCudaPrefixSnapshot* snap);

#ifdef __cplusplus
}
#endif

#endif /* ERALLM_CUDA_H */
