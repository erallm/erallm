# EraLLM Checkpoint Format Contract (`erallm-checkpoint` v1)

This document is the normative contract shared by **Quantization** (`erallm-quant`) and **Runtime** (`erallm-format` / `erallm`).

## 1. Checkpoint Directory Layout

Every **Checkpoint** is an immutable directory centered on `manifest.json`:

1. `manifest.json`: Root **Manifest** declaring `"format": "erallm-checkpoint"`, `"format_version": 1`, **Architecture** metadata (including `topology`), per-tensor **Codec** declarations, `eos_token_ids`, `aux_containers`, and integrity digests (codec codebook digest and optional auxiliary container SHA-256).
2. One or more Safetensors shard files containing **Encoded Tensors** (for example `model-00001-of-0000N.safetensors`, or `weights_00001.bin` in `format/vectors/minimal_checkpoint`). Every manifest-declared tensor shard MUST be a valid Safetensors file regardless of filename extension and is validated identically by `erallm-format` and `erallm-assets`.
3. Auxiliary container payloads referenced by `aux_containers` (for example a `Q4PLES1\0` **PLE** table `ple_table.bin`, or `{}` when unused).
4. Release checkpoint metadata: `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` (whose `eos_token_id` list MUST equal `manifest.eos_token_ids`), optional `chat_template.jinja` / `tiktoken.model`, and `LICENSE`. Minimal synthetic conformance vectors omit tokenizer assets. Legacy `config.json` and `model.safetensors.index.json` are forbidden in native v1 checkpoints.

## 2. Manifest Schema (`format_version = 1`)

Required top-level JSON keys:

- `format`: MUST equal `"erallm-checkpoint"`.
- `format_version`: Positive integer, MUST equal `1`. (`erallm-quant` unified `schema_version = 2` recipes also emit native `erallm-checkpoint` `format_version = 1` checkpoints.)
- `architecture`: Object with non-empty `id` (e.g. `"qwen4_moe"`), positive `num_layers`, positive `hidden_size`, and `topology` object (covering `vocab_size`, `layer_types`, `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`, attention/linear/indexer/RoPE/PLE hyperparameters where `ple_layer_ids` are 1-based layer numbers in `1..=num_layers`, `ple_eos_token_id` as a strict `u32` when `ple_layer_ids` is non-empty, and `rms_norm_eps`). Optional `architecture.topology.norm_convention` selects the plus-one RMSNorm weight convention: absent or `"plus_one_bf16"` (default v1) stores folded `bf16(1 + w)`, while `"zero_centred"` stores raw zero-centred `w` and runtimes add `1.0` in FP32 across the 12 plus-one RMSNorm sites (leaving `linear_attn.norm.weight` unshifted); any other value fails closed.
- `codecs`: Mapping from canonical **Codec** ID to codec metadata:
  - `"trellis-w15"`: MUST declare `{ "codebook_digest": "<64-hex sha256>", "digest_prefix": "<8-hex>" }` matching the pinned **Codebook**.
  - `"affine"` and `"raw"`: MUST omit codebook digest fields (`{}`).
- `tensors`: Mapping from logical parameter name to an **Encoded Tensor** descriptor with `codec` and positive variable-rank `shape`:
  - Dense `"trellis-w15"`: requires even `rate_n` in `16..=128`, 2D `shape` `[out, in]` where both dims are positive multiples of `128`, and safe relative `shard`.
  - Ragged MoE `"trellis-w15"`: requires `architecture.topology.num_experts`, 3D `shape` `[num_experts, out, in]` (`out % 128 == 0`, `in % 128 == 0`), omits top-level `rate_n` and `shard`, and declares `groups` (`1..=32` entries with contiguous `group_id` `0..G`, positive `count` summing to `num_experts`, even `rate_n` in `16..=128`, and per-group safe relative `shard`). Paired `*.gate_proj` and `*.up_proj` ragged tensors MUST share identical `(group_id, count, rate_n)` splits.
  - `"affine"`: requires `bits` in `{4, 8}`, `group_size` in `{32, 64, 128}`, rank `>= 2` with `shape[-1] % group_size == 0`, and safe relative `shard`. Used for `embed_tokens`, auxiliary projections (`aux_codec = "affine"`, 8-bit `group_size = 64`, with `linear_attn.in_proj_{a,b}` at `group_size = 128`), and high-rate 8-bit `group_size = 64` dense trunk or `lm_head` projections.
  - `"raw"`: requires `dtype` in `{"BF16", "F16", "I64", "U16", "U32"}`, positive non-empty `shape` (1D/2D/3D+), and safe relative `shard`. Raw `"BF16"` tensors cover norms, MoE routers, auxiliary projections when `aux_codec = "raw"`, BF16 prefix layers, and raw BF16 dense trunk or `lm_head` projections. Per-layer codec selection (including prefix layers and auxiliary codecs) is self-described per tensor via `tensors.<name>.codec` with no separate prefix-layer manifest key; runtime preflight rejects mixed tensor families for the same logical parameter site.
- `eos_token_ids`: Non-empty list of unsigned integer EOS token IDs (single authoritative list; readers MUST NOT guess fallback EOS IDs).
- `aux_containers`: Mapping (`{}` when unused) from logical container name (e.g. `"ple"`) to `{ "container": "Q4PLES1", "version": 1, "file": "ple_table.bin", "codec": "trellis-w15", "codebook_digest": "<64-hex>", "code_bits": <mult-of-8>, "scale_bits": 8, "total_rows": <u64>, "n_heads": 16, "head_dim": 128, "sha256": "<optional 64-hex>" }`. Standard `Q4PLES1` PLE bit-widths map `3`/`4`/`5`/`6`-bit tables to `code_bits` `384`/`512`/`640`/`768` (see [CONTAINER.md](containers/q4ples1/CONTAINER.md)).

Readers MUST fail closed on unknown `format`, unsupported `format_version`, missing required top-level or architecture fields, unknown codecs, unsafe or symlinked relative paths, missing shards/containers, invalid tensor parameters, invalid or non-Safetensors shard headers/dtypes/shapes/offsets or cross-shard duplicate keys, mismatched `codebook_digest`, or corrupt `Q4PLES1` headers/offsets/CRC32/SHA-256.

## 3. Conformance & Determinism

- `format/vectors/MANIFEST.json` enforces cross-language manifest, Safetensors shard (`minimal_checkpoint/weights_00001.bin` is a deterministic valid Safetensors file validated identically by `erallm-format` and `erallm-assets`), `Q4PLES1` container, and codebook-digest conformance across Python and Rust; bit-exact decoded FP32 tensor conformance vectors are planned.
- Floating-point LUT construction and reduction order are pinned by each **Codec** contract; C++ reference builds MUST compile with `-ffp-contract=off`.
