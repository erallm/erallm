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

# Qwen4-35B-A3B EraLLM 6.1bpw (v2)

**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in 40.33 GiB (`6.1430 bpw` measured): -5.4% Public 530k KL vs ExLlamaV3 6.08bpw while 5.72 GiB smaller, and -3.2% Public 530k KL vs GGUF Q8_0 while 15.54 GiB smaller, tying both on Chat macro within 95% CI. Designed for >=64 GB Apple Silicon (Metal) and >=32 GB / multi-GPU CUDA setups.**

**Minimum runtime:** `erallm >= v0.1.5` is required for this v2 checkpoint (`architecture.topology.norm_convention = "zero_centred"` and 6-bit 8-shard `Q4PLES1` PLE support); `v0.3.0` is recommended (native Windows x64 CUDA + MoE slab coalescing). Earlier versions (`< v0.1.5`) cannot load this checkpoint.

[erallm.dev](https://erallm.dev) · [GitHub](https://github.com/erallm/erallm) · [Releases](https://github.com/erallm/erallm/releases) · [Collection](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) · Siblings: [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) · [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) · Apache-2.0

## Pick a variant

| Repository | Measured rate | Disk | Non-PLE shards + PLE | Public 530k KL | Chat 152i macro KL | RTX 4090 CUDA (Hard) | Manifest |
|---|---:|---:|---|---:|---:|---|---|
| [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) | 3.3030 bpw | 21.70 GiB | 14.38 GiB + 7.30 GiB | 0.082364 | 0.069777 | 215.6 tok/s · 14.51 GiB VRAM | `efee59b2` |
| [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 4.2401 bpw | 27.85 GiB | 18.14 GiB + 9.69 GiB | 0.047462 | 0.035512 | 213.2 tok/s · 18.18 GiB VRAM | `fc16d853` |
| [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) | 5.0988 bpw | 33.48 GiB | 21.39 GiB + 12.07 GiB | 0.033720 | 0.024894 | 147.3 tok/s · 21.50 GiB VRAM | `a7cb3b23` |
| **[6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) (this repo)** | **6.1430 bpw** | **40.33 GiB** | **25.86 GiB + 14.45 GiB** | **0.026333** | **0.017965** | **>24 GiB VRAM (32+ GB GPU / >=64 GB Mac)** | `78351087` |

- **>=64 GB Apple Silicon:** choose this repo (`6.1bpw`) for the highest published fidelity. Metal reads the `14.45 GiB` 6-bit `Q4PLES1` PLE table via zero-copy mmap.
- **CUDA:** passes `erallm check` on `v0.3.0`; the `25.86 GiB` non-PLE shards exceed a single 24 GiB GPU for full GPU offload. Use a >=32 GB GPU (host-PLE CUDA) or multi-GPU setup; for a single 24 GB GPU (such as RTX 4090), choose [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw), [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw), or [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw).

<sub>KL measured against FP32-evaluated BF16 teacher (`base_fp32`, `TF32=off`), FP64 full-vocab reduction, Hard Top-8 routing. Sibling RTX 4090 CUDA numbers are `erallm v0.3.0` (`93ac691`) zero-offload 40-layer runs with `--speculative off` (`11.0k-12.5k tok/s` prefill on 3.3/4.2bpw; MoE slab coalescing lowers peak VRAM by `0.93–1.11 GiB` vs `v0.2.0`).</sub>

## Quickstart (`erallm >= v0.1.5`)

Install `erallm` (requires `>= v0.1.5`) from [crates.io](https://crates.io/crates/erallm), download prebuilt macOS Metal, Linux `-nocuda`, or Windows x64 CUDA/`-nocuda` archives from [GitHub Releases](https://github.com/erallm/erallm/releases), or install Python format/quant/eval tools from [PyPI](https://pypi.org/project/erallm/):

```bash
cargo install --locked erallm                   # Apple Silicon Metal (on by default)
cargo install --locked erallm --features cuda   # Linux NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX; requires >=32 GB VRAM or multi-GPU for 6.1bpw)
uv pip install erallm                           # Optional Python tools (erallm-format, erallm-quant, erallm-eval)
```

Download and verify the checkpoint:

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw --local-dir Qwen4-35B-A3B-EraLLM-6.1bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-6.1bpw --json
```

Run generation or serve the OpenAI-compatible HTTP API (`/v1/chat/completions`):

```bash
# Apple Silicon Metal (>=64 GB unified memory)
erallm run Qwen4-35B-A3B-EraLLM-6.1bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-6.1bpw --backend metal --port 8080

# NVIDIA CUDA (>=32 GB VRAM or multi-GPU, host-PLE)
erallm run Qwen4-35B-A3B-EraLLM-6.1bpw --backend cuda --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-6.1bpw --backend cuda --port 8080
```

`erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only); native built-in Hub download without the `hf` CLI is planned ([ADR-0004](https://github.com/erallm/erallm/blob/main/docs/adr/0004-single-brand-public-surface.md)). These files load only through `erallm`; `transformers` cannot read them directly.

## Limitations and Scope Notes

- **Minimum version:** `erallm >= v0.1.5` is required because this checkpoint uses zero-centred RMSNorm weights (`norm_convention = "zero_centred"`), BF16 prefix dense projections, affine-8 `lm_head`, and a 6-bit `Q4PLES1` PLE container.
- **Single 24 GiB GPU limit:** `25.86 GiB` of non-PLE shards exceeds a single 24 GiB GPU for full GPU offload. Use `>=64 GB` Apple Silicon or `>=32 GB` / multi-GPU CUDA with host-resident PLE.
- **Timing and task-eval scope:** Apple Silicon Metal timing and peak RSS on the final v2 `6.1bpw` export have not yet been re-benchmarked. On the completed 5-benchmark paired `EvalScope 1.15.1` matrix (`n=4,958` common items across Global-MMLU-Lite, GSM8K, IFEval, MATH-500, GPQA Diamond), `6.1bpw` scores `84.69%` pooled / `83.80%` macro (statistically tied across all 8 evaluated checkpoints, McNemar `p >= 0.0829`); full 6-benchmark `16,551`-item EvalScope (`MMLU-Pro`, `LiveCodeBench v5`, paired BF16) remains pending.
- **PLE architecture note:** non-PLE weights live in 8 Safetensors shards (`25.86 GiB`) while the per-layer embedding table (`14.45 GiB`) lives in `ple_table.bin` (`Q4PLES1`, host/mmap decoded).
- **Inherited behavior:** quantization inherits the base model's capabilities, biases, and safety properties, and can alter outputs in ways KL divergence does not capture.

<details>
<summary><b>Full fidelity table</b></summary>

### Fidelity (Hard Top-8 vs `base_fp32`)

Evaluated against the FP32-evaluated BF16 reference (`base_fp32`, `TF32=off`) with FP64 full-vocabulary KL reduction. Public 530k covers `1,038` blocks (`530,418` tokens) with 92-chunk 95% bootstrap CIs (`ci95_c92`). Chat 152i macro is the equal-weighted average of four within-stratum token-weighted mean KLs across `330,812` response tokens (`think_long`, `think_short`, `cot_nothink`, `ifeval`).

| Checkpoint | Disk GiB | Public 530k KL | Chat 152i macro KL | Relative comparison (`6.1bpw` vs baseline) |
|---|---:|---:|---:|---|
| **EraLLM 6.1bpw** | **40.33** | **0.026333** | **0.017965** | Reference row |
| EraLLM 5.1bpw | 33.48 | 0.033720 | 0.024894 | Smaller sibling (`-6.85 GiB`) |
| EraLLM 4.2bpw | 27.85 | 0.047462 | 0.035512 | Smaller sibling (`-12.49 GiB`) |
| EraLLM 3.3bpw | 21.70 | 0.082364 | 0.069777 | Smaller sibling (`-18.64 GiB`) |
| Unsloth UD-Q5_K_XL | 40.23 | 0.035162 | 0.024083 | Public `-25.1%`; Chat `-25.4%`; matched disk size |
| ExLlamaV3 5.13bpw | 42.10 | 0.035115 | 0.023511 | Public `-25.0%`; Chat `-23.6%`; `1.77 GiB` smaller |
| ExLlamaV3 6.08bpw | 46.06 | 0.027825 | 0.018724 | Public `-5.4%` (`0.9464x`, CI `[0.9358, 0.9568]`); Chat tie (`0.9595x`, CI `[0.9112, 1.0055]`); `5.72 GiB` smaller (`5.20 GiB` excl. vision) |
| Unsloth UD-Q6_K_XL | 48.63 | 0.029554 | 0.020590 | Public `-10.9%`; Chat `-12.7%`; `8.29 GiB` smaller |
| GGUF Q8_0 | 55.87 | 0.027190 | 0.017840 | Public `-3.2%` (`0.9685x`, CI `[0.9590, 0.9779]`); Chat tie (`1.0070x`, CI `[0.9667, 1.0497]`); `15.54 GiB` smaller |

</details>

<details>
<summary><b>Checkpoint layout and build details</b></summary>

### Files

This repository holds one native `erallm-checkpoint` v1 directory directly on `main`:

| File | Content |
|---|---|
| `manifest.json` | Root manifest (`78351087`): format version 1, `1,047` tensors, `norm_convention = "zero_centred"`, `eos_token_ids`, auxiliary container metadata, codec digest `37f72431`, and PLE SHA-256 |
| `model-00001-of-00008.safetensors` .. `model-00008-of-00008.safetensors` | Non-PLE encoded tensors (8 shards, `25.86 GiB`) |
| `ple_table.bin` | Per-layer embedding table in the `Q4PLES1` container (6-bit, `code_bits = 768`, `14.45 GiB`) |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` | Tokenizer assets and generation stop tokens |
| `chat_template.jinja`, `tiktoken.model`, `LICENSE` | Upstream chat template, tiktoken vocabulary, and Apache-2.0 license text |

There is no `config.json` or `model.safetensors.index.json`: `manifest.json` is the single entry point, and `transformers` cannot load these files directly.

### Build

- **Codec:** `trellis-w15`, a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps; codebook digest `37f72431`.
- **Norm convention:** zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) across all 12 plus-one RMSNorm families excluding `linear_attn.norm.weight`.
- **Allocation:** global rate budget assigned by dynamic programming over sensitivity measured on a calibration bundle audited for zero 16-gram overlap against Public 530k and scored Chat assistant responses. Routed MoE experts share at most 3 `(gate/up, down)` rate pairs per layer (strictly `<= 8`), with 6 BF16 prefix layers (`L00-L05`) and affine-8 `lm_head`.
- **PLE table:** the 38.15 GiB BF16 per-layer embedding table is compressed to `14.45 GiB` in `Q4PLES1` (`ple_table.bin`, 6-bit). Metal reads it by zero-copy mmap across up to 8 shards; CUDA decodes it on the host with overlapped pinned DMA.
- **Rate and disk size:** `8 * (shard bytes + PLE bytes) / 56,376,690,595` parameters = `6.1430 bpw`. Disk size (`40.33 GiB`) is the full directory including manifest and tokenizer assets.

Format contract: [format/FORMAT.md](https://github.com/erallm/erallm/blob/main/format/FORMAT.md).

</details>

<details>
<summary><b>License, third-party notices, and citation</b></summary>

- Checkpoint weights: derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), licensed under the Apache License 2.0, Copyright 2026 Alibaba Cloud. The upstream repository ships no `NOTICE` file. These checkpoints are quantized from the 2026-12-04 upstream snapshot; the 2026-12-07 upstream update changed the MTP module and kept the license.
- EraLLM format, runtime, and tools: Apache-2.0, see [THIRD_PARTY_NOTICES.md](https://github.com/erallm/erallm/blob/main/THIRD_PARTY_NOTICES.md).
- EraLLM is not affiliated with or endorsed by Alibaba Cloud (Qwen), NVIDIA, Apple, Unsloth, or the ExLlamaV3, llama.cpp, ggml, or mlx projects.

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
