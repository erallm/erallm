---
license: apache-2.0
library_name: erallm
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - multilingual
tags:
  - erallm
  - quantized
  - moe
  - trellis-w15
  - cuda
  - metal
---

<p align="center">
  <img alt="Qwen4-35B-A3B EraLLM 3.3bpw (3.3030 bpw measured): 21.70 GiB on disk, 14.38 GiB non-PLE shards, mean KL 0.079905 vs BF16 (-12.01% vs ggml Q4_K_M), 216.2 tok/s decode and 15.16 GiB peak VRAM on RTX 4090, 23.1 GiB peak RSS on Apple M4 Max (prior release checkpoint of the same size class)." src="assets/card-hero-3.3bpw-light.svg" width="100%">
</p>

**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in 21.70 GiB: -12.01% mean KL vs ggml Q4_K_M and 13.04 GiB smaller. Fits 32 GB Apple Silicon (Metal) and leaves the most KV headroom on a single RTX 4090 (CUDA).**

[erallm.dev](https://erallm.dev) · [GitHub](https://github.com/erallm/erallm) · [Collection](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) · Sibling: [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · Apache-2.0

<table>
  <tr>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Disk footprint against 530k-token mean KL divergence" src="https://erallm.dev/fig/pareto-frontier-1600.webp"></a></td>
    <td width="50%"><a href="https://erallm.dev/#results"><img alt="Decode throughput and peak VRAM on RTX 4090, and speedup ratios on Apple M4 Max" src="https://erallm.dev/fig/speed-and-hardware-1600.webp"></a></td>
  </tr>
</table>

## Pick a variant

| Repository | Measured rate | Disk | Non-PLE shards | Mean KL vs BF16 | RTX 4090 decode · peak VRAM | Apple Silicon peak RSS ‡ | Manifest |
|---|---:|---:|---:|---:|---:|---:|---|
| [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 4.2401 bpw | 27.85 GiB | 18.14 GiB | 0.049016 | 214.0 tok/s · 18.62 GiB | 29.0 GiB | `ce52126f` |
| **[3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) (this repo)** | **3.3030 bpw** | **21.70 GiB** | **14.38 GiB** | **0.079905** | **216.2 tok/s · 15.16 GiB** | **23.1 GiB** | `6931dcaa` |

- **Apple Silicon, 32 GB:** this repo (23.1 GiB peak RSS in this size class).
- **RTX 4090 (24 GB):** this repo (15.16 GiB peak) leaves generous VRAM headroom for long context. Choose [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) (18.62 GiB peak) for highest fidelity.
- **24 GB Macs:** too tight for either variant.

<sub>Mean KL against BF16 over 530k tokens. RTX 4090: decode and peak VRAM at a 512-token prompt, MTP off. ‡ Apple M4 Max, prior release checkpoints of the same size class, not yet re-measured on final exports. Task accuracy (EvalScope 1.15.1) pending.</sub>

## Quickstart

Install `erallm` `v0.1.4` from [crates.io](https://crates.io/crates/erallm) (or download prebuilt macOS Metal / Linux `-nocuda` binaries from [GitHub Releases](https://github.com/erallm/erallm/releases/tag/v0.1.4)):

```bash
cargo install --locked erallm --features cuda   # Linux NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
cargo install --locked erallm                   # Apple Silicon Metal (on by default)
```

Download and verify the checkpoint:

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw --local-dir Qwen4-35B-A3B-EraLLM-3.3bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-3.3bpw --json
```

Generate, or serve the OpenAI-compatible HTTP API (`/v1/chat/completions`):

```bash
# NVIDIA CUDA
erallm run Qwen4-35B-A3B-EraLLM-3.3bpw --backend cuda --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-3.3bpw --backend cuda --port 8080

# Apple Silicon Metal
erallm run Qwen4-35B-A3B-EraLLM-3.3bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-3.3bpw --backend metal --port 8080
```

`erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only); native built-in Hub download without the `hf` CLI is planned ([ADR-0004](https://github.com/erallm/erallm/blob/main/docs/adr/0004-single-brand-public-surface.md)). These files load only through `erallm`; `transformers` cannot read them directly.

## Limitations

- KL divergence measures distribution closeness to BF16, not task accuracy. Task accuracy is pending.
- Measured hardware is one RTX 4090 and one Apple M4 Max. Other GPUs and Macs are untested.
- Quantization inherits the base model's behavior, biases and safety properties, and can change them in ways KL divergence does not capture.

<details>
<summary><b>Full fidelity and throughput tables</b></summary>

### Fidelity

530k tokens (1,038 sequences x 512 tokens). Mean KL divergence of each checkpoint's next-token distribution against the BF16 reference over the reference's top 256 tokens. Same token set and scoring rule for every row.

| Checkpoint | Disk GiB | Mean KL (all) | WikiText-2 | FLORES 7-lang | FLORES zh | Top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| EraLLM 4.2bpw | 27.85 | **0.049016** | 0.047759 | 0.050609 | 0.056433 | 90.30 |
| **EraLLM 3.3bpw** | 21.70 | **0.079905** | 0.078892 | 0.081187 | 0.105849 | 87.84 |
| Unsloth UD-Q4_K_XL | 35.62 | 0.051801 | 0.051065 | 0.052732 | 0.056638 | 89.78 |
| ggml Q4_K_M | 34.74 | 0.090807 | | | | 86.53 |
| ExLlamaV3 4.17bpw | 38.28 | 0.057604 | 0.057362 | 0.057911 | 0.062704 | 89.05 |

- 3.3bpw vs ggml Q4_K_M: -12.01% overall KL, 13.04 GiB smaller.
- UD-Q4_K_XL needed partial CPU offload (`ngl 36`) on 24 GiB for the KL run; this changes speed, not outputs.

### Throughput

**RTX 4090, frozen exports (MTP off, apples-to-apples).** Mean of 2 warm runs, 128 generated tokens, 128-token greedy output parity passes on text and code.

| Checkpoint | 512-token text | 512-token code | 4K text | Peak VRAM (512) |
|---|---:|---:|---:|---:|
| EraLLM 4.2bpw | 214.0 tok/s | 214.5 | 204.8 | 18.62 GiB |
| **EraLLM 3.3bpw** | 216.2 tok/s | 217.5 | 207.2 | 15.16 GiB |
| ExLlamaV3 4.17bpw | 172.1 tok/s | 172.0 | 167.0 | 20.79 GiB |
| llama.cpp UD-Q4_K_XL, `-ncmoe 4` | 126.2 tok/s | | | 21.88 GiB |

ExLlamaV3 4.17bpw is a speed reference, not an equal-fidelity comparison. UD-Q4_K_XL runs out of memory at full GPU offload (23.53 GiB peak).

‡ **Apple M4 Max, prior release checkpoints of the same size class** (interleaved 12-arm ABBA runs, not yet re-measured on final exports): decode 1.82x llama.cpp and 1.68x mlx with MTP on, 1.19x llama.cpp with MTP off; 4K end-to-end 1.27x llama.cpp and 1.08x mlx; mlx leads pure prefill by 16-25%; needle retrieval at 128K 12/12; peak RSS 23.1 GiB (3.3bpw class) and 29.0 GiB (4.2bpw class).

### Task accuracy

Pending. Task-accuracy evaluation (EvalScope 1.15.1) on both EraLLM exports and baselines will be published once the full run completes under one pinned protocol.

</details>

<details>
<summary><b>Checkpoint layout and how it is built</b></summary>

### Files

This repository holds one native `erallm-checkpoint` v1 directory directly on `main`:

| File | Content |
|---|---|
| `manifest.json` | Root manifest (`6931dcaa`): format version 1, architecture topology, per-tensor codec declarations, `eos_token_ids`, auxiliary containers, codec codebook digest and PLE SHA-256 |
| `model-00001-of-00004.safetensors` .. `model-00004-of-00004.safetensors` | Encoded tensors (4 shards, 14.38 GiB) |
| `ple_table.bin` | Per-layer embedding table in the `Q4PLES1` container (7.30 GiB) |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` | Tokenizer assets and generation stop tokens (matching `manifest.eos_token_ids`) |
| `chat_template.jinja`, `tiktoken.model`, `LICENSE` | Upstream chat template, tiktoken vocabulary and Apache-2.0 license text |

There is no `config.json` or `model.safetensors.index.json`: `manifest.json` is the single entry point, and `transformers` cannot load these files directly.

### Build

- **Codec:** `trellis-w15`, a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps (even `rate_n = 16..=128`); codebook digest `37f72431`.
- **Allocation:** one global rate budget across layers and parameter groups, assigned by dynamic programming over sensitivity measured on a calibration set audited for zero 16-gram overlap against the public KLD evaluation corpus. Routed MoE experts share at most 8 `(gate/up, down)` rate pairs per layer.
- **PLE table:** the 38.15 GiB BF16 per-layer embedding table is stored in the `Q4PLES1` container (7.30 GiB). Metal reads it by zero-copy mmap; CUDA decodes it on the host with overlapped pinned DMA.
- **Rate and disk size:** `8 * (shard bytes + PLE bytes) / 56,376,690,595` parameters (`3.3030 bpw`). Disk GiB reports the full directory including manifest and tokenizer assets (`21.70 GiB`). The native v1 repack (`6931dcaa`) preserves every tensor payload and `ple_table.bin` SHA-256 bit-for-bit against the frozen export used for the KL and RTX 4090 measurements above.

Format contract: [format/FORMAT.md](https://github.com/erallm/erallm/blob/main/format/FORMAT.md).

</details>

<details>
<summary><b>License, third-party notices and citation</b></summary>

- Checkpoint weights: derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), licensed under the Apache License 2.0, Copyright 2026 Alibaba Cloud. The upstream repository ships no `NOTICE` file. These checkpoints are quantized from the 2026-12-04 upstream snapshot; the 2026-12-07 upstream update changed the MTP module and kept the license.
- EraLLM format, runtime and tools: Apache-2.0, see [THIRD_PARTY_NOTICES.md](https://github.com/erallm/erallm/blob/main/THIRD_PARTY_NOTICES.md).
- EraLLM is not affiliated with or endorsed by Alibaba Cloud (Qwen), NVIDIA, Apple, Unsloth, or the ExLlamaV3, llama.cpp, ggml or mlx projects.

```bibtex
@software{erallm2026,
  title   = {EraLLM: Frontier Quantization and Multi-Platform Native Runtime},
  author  = {{EraLLM Contributors}},
  year    = {2026},
  url     = {https://github.com/erallm/erallm},
  license = {Apache-2.0}
}
```

</details>
