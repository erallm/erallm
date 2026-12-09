# Runtime

The context that loads a validated **Checkpoint** and executes token **Generation** natively across hardware **Backends**.

## Language

**Backend**:
A hardware-specific execution adapter implementing an **Architecture** on a target accelerator or in-memory mock.
_Avoid_: platform

**Generation**:
A complete text-generation lifecycle from prompt tokens through sampling and stop resolution to a terminal finish reason.

**Step**:
A single pass of the network executed by a **Backend**, either **Prefill** or **Decode**. When speculating, one **Decode** step verifies and emits 1 to M tokens.
_Avoid_: tick

**Prefill** and **Decode**:
**Prefill** ingests prompt tokens (`prefill_step`) to populate recurrent and KV state. **Decode** advances generation from the last emitted token (`decode_step` or optional `decode_spec_sampled_step`).

**Lane**:
The execution path selected for a **Generation** step: `Greedy` (device emits argmax or verified token IDs directly) or `Logits` (device returns full-vocabulary FP32 logits sampled by the shared Rust sampler).

**Speculative Decoding**:
A decoding mode (`--speculative <auto|off|mtp|pld|mtp+pld>`) that drafts multiple point-mass candidate tokens and verifies them in one **Step**. At `temperature > 0`, exact rejection sampling preserves the output distribution of single-token **Decode**; in the HTTP API, a fixed `seed` reproduces a stream per configuration, not across `--speculative` on vs off (unseeded CLI `run` sampling uses a fixed default seed). Under greedy decoding (`temperature = 0`), outputs match except at occasional FP16 near-tie differences between single-token `M=1` `--speculative off` and batched verification on Metal.
_Avoid_: spec, draft mode

**MTP Head** and **Prompt Lookup Drafter (PLD)**:
The two draft sources for **Speculative Decoding**. An **MTP Head** is the checkpoint-native multi-token-prediction head (`language_model.mtp.*`); **PLD** proposes n-gram copy continuations from the prompt/context without requiring a draft head. `--speculative auto` resolves to `mtp+pld` when an MTP head is present and supported by the loaded backend/kernel configuration (and PLD is enabled), falling back to `pld` when MTP is unavailable.

## Model Topology Terms

**HC (Hyper-Connection)**:
A multi-stream residual mixing block (`hc_count = 4`, `hc_lowrank`, `*_hyper_connection` tensors) surrounding attention and mixture-of-experts sublayers.

**GDN (Gated DeltaNet)**:
A recurrent linear-attention sublayer maintaining fixed-size state across sequence length.

**Sparse-Indexed Full Attention**:
The full-attention sublayer (every `full_attn_interval`-th layer) paired with a compressed-score sparse indexer (compression ratio `4`, budget `indexer_budget = 2048` tokens per query); contexts up to `indexer_budget` run exact dense attention.

**PLE (Per-Layer Embedding)**:
See [format/GLOSSARY.md](../format/GLOSSARY.md). `ple_layer_ids` are 1-based layer numbers (`1..=num_layers`). Metal reads `ple_table.bin` by zero-copy mmap; CUDA decodes rows on the host with overlapped pinned DMA.
