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

# Qwen4-35B-A3B EraLLM 3.3bpw (v2)

**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in 21.70 GiB (`3.3030 bpw` measured): -12.0% Public 530k KL and -18.7% Chat macro KL vs GGUF Q4_K_M while 11.84 GiB smaller (13.04 GiB smaller including MTP). One checkpoint directory runs natively on a single RTX 4090 (CUDA) and on 32 GB Apple Silicon (Metal).**

**Minimum runtime:** `erallm >= v0.1.5` is required for this v2 checkpoint (`architecture.topology.norm_convention = "zero_centred"`); `v0.3.0` is recommended (native Windows x64 CUDA + MoE slab coalescing). Earlier versions (`< v0.1.5`) cannot load v2 checkpoints.

[erallm.dev](https://erallm.dev) · [GitHub](https://github.com/erallm/erallm) · [Releases](https://github.com/erallm/erallm/releases) · [Collection](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) · Siblings: [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) · [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) · Apache-2.0

## Pick a variant

| Repository | Measured rate | Disk | Non-PLE shards + PLE | Public 530k KL | Chat 152i macro KL | RTX 4090 CUDA (Hard) | Manifest |
|---|---:|---:|---|---:|---:|---|---|
| **[3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) (this repo)** | **3.3030 bpw** | **21.70 GiB** | **14.38 GiB + 7.30 GiB** | **0.082364** | **0.069777** | **215.6 tok/s · 14.51 GiB VRAM** | `efee59b2` |
| [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 4.2401 bpw | 27.85 GiB | 18.14 GiB + 9.69 GiB | 0.047462 | 0.035512 | 213.2 tok/s · 18.18 GiB VRAM | `fc16d853` |
| [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) | 5.0988 bpw | 33.48 GiB | 21.39 GiB + 12.07 GiB | 0.033720 | 0.024894 | 147.3 tok/s · 21.50 GiB VRAM | `a7cb3b23` |
| [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) | 6.1430 bpw | 40.33 GiB | 25.86 GiB + 14.45 GiB | 0.026333 | 0.017965 | >24 GiB VRAM (32+ GB GPU / >=64 GB Mac) | `78351087` |

- **32 GB Apple Silicon:** choose this repo (`3.3bpw`). Prior v1 same-size-class Metal measurements observed ~23.1 GiB peak RSS; v2 Metal timing and RSS are not yet re-benchmarked. 24 GB Macs are too tight for any variant.
- **RTX 4090 (24 GB):** this repo uses `14.51 GiB` peak VRAM at 512 tokens (`14.83 GiB` at 4k), leaving the most KV-cache headroom for long context. Choose [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) (`18.18 GiB` peak VRAM at 512 tokens, `18.51 GiB` at 4k) for higher fidelity on a single 24 GB GPU.
- **>=64 GB Apple Silicon or >=32 GB GPU:** choose [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) for highest fidelity.

<sub>KL measured against FP32-evaluated BF16 teacher (`base_fp32`, `TF32=off`), FP64 full-vocab reduction, Hard Top-8 routing. RTX 4090 CUDA numbers are `erallm v0.3.0` (`93ac691`) zero-offload 40-layer native runs with `--speculative off`, mean of 2 warm reps, 128 generated tokens, `nvidia-smi` total GPU peak VRAM (`11.0k-12.5k tok/s` prefill; `-1.11 GiB` peak VRAM vs `v0.2.0` from MoE slab coalescing, 9/9 bitwise hash parity).</sub>

## Quickstart (`erallm >= v0.1.5`)

Install `erallm` (requires `>= v0.1.5`) from [crates.io](https://crates.io/crates/erallm), download prebuilt macOS Metal, Linux `-nocuda`, or Windows x64 CUDA/`-nocuda` archives from [GitHub Releases](https://github.com/erallm/erallm/releases), or install Python format/quant/eval tools from [PyPI](https://pypi.org/project/erallm/):

```bash
cargo install --locked erallm --features cuda   # Linux NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
cargo install --locked erallm                   # Apple Silicon Metal (on by default)
uv pip install erallm                           # Optional Python tools (erallm-format, erallm-quant, erallm-eval)
```

Download and verify the checkpoint:

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw --local-dir Qwen4-35B-A3B-EraLLM-3.3bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-3.3bpw --json
```

Run generation or serve the OpenAI-compatible HTTP API (`/v1/chat/completions`):

```bash
# NVIDIA CUDA
erallm run Qwen4-35B-A3B-EraLLM-3.3bpw --backend cuda --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-3.3bpw --backend cuda --port 8080

# Apple Silicon Metal
erallm run Qwen4-35B-A3B-EraLLM-3.3bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-3.3bpw --backend metal --port 8080
```

`erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only); native built-in Hub download without the `hf` CLI is planned ([ADR-0004](https://github.com/erallm/erallm/blob/main/docs/adr/0004-single-brand-public-surface.md)). These files load only through `erallm`; `transformers` cannot read them directly.

## Limitations and Scope Notes

- **Minimum version:** `erallm >= v0.1.5` is required because v2 checkpoints store zero-centred RMSNorm weights (`norm_convention = "zero_centred"`).
- **Size vs fidelity tradeoff:** `3.3bpw` (`21.70 GiB`) outperforms `GGUF Q4_K_M` (`33.54 GiB` main / `34.74 GiB` with MTP), while trailing larger checkpoints such as `Unsloth UD-Q4_K_XL` (`33.75 GiB`, `+12.06 GiB` larger) and `ExLlamaV3 4.17bpw` (`38.28 GiB`, `+16.58 GiB` larger).
- **Task-eval scope:** 5-benchmark paired `EvalScope 1.15.1` (`n=4,958` common items across Global-MMLU-Lite, GSM8K, IFEval, MATH-500, GPQA Diamond) yields `85.24%` pooled / `84.62%` macro for `3.3bpw` (statistically tied across all 8 evaluated checkpoints, McNemar `p >= 0.0829`). Full 6-benchmark `16,551`-item EvalScope (`MMLU-Pro`, `LiveCodeBench v5`, paired BF16) remains pending. The 100-item sanity pilot below is retained as a historical smoke check.
- **PLE packaging note:** non-PLE weights live in Safetensors shards (`14.38 GiB`, GPU-resident on CUDA) while the per-layer embedding table (`7.30 GiB`) lives in `ple_table.bin` (`Q4PLES1`, host/mmap decoded). Packaging of this v2 `3.3bpw` export reused the verified 3-bit `Q4PLES1` PLE binary.
- **Hardware coverage:** CUDA throughput was measured on one RTX 4090. Apple Silicon Metal timing and peak RSS have not yet been re-benchmarked on all v2 exports.
- **Inherited behavior:** quantization inherits the base model's capabilities, biases, and safety properties, and can alter outputs in ways KL divergence does not capture.

<details>
<summary><b>Full fidelity, throughput, and pilot tables</b></summary>

### Fidelity (Hard Top-8 vs `base_fp32`)

Evaluated against the FP32-evaluated BF16 reference (`base_fp32`, `TF32=off`) with FP64 full-vocabulary KL reduction. Public 530k covers `1,038` blocks (`530,418` tokens) with 92-chunk 95% bootstrap CIs (`ci95_c92`). Chat 152i macro is the equal-weighted average of four within-stratum token-weighted mean KLs across `330,812` response tokens (`think_long`, `think_short`, `cot_nothink`, `ifeval`).

| Checkpoint | Disk GiB | Public 530k KL | Chat 152i macro KL | Relative comparison (`3.3bpw` vs baseline) |
|---|---:|---:|---:|---|
| **EraLLM 3.3bpw** | **21.70** | **0.082364** | **0.069777** | Reference row |
| EraLLM 4.2bpw | 27.85 | 0.047462 | 0.035512 | Larger sibling (`+6.15 GiB`) |
| EraLLM 5.1bpw | 33.48 | 0.033720 | 0.024894 | Larger sibling (`+11.79 GiB`) |
| EraLLM 6.1bpw | 40.33 | 0.026333 | 0.017965 | Larger sibling (`+18.64 GiB`) |
| GGUF Q2_K | 25.95 | 0.240409 | 0.183022 | Public `-65.7%`, Chat `-61.9%`, `4.26 GiB` smaller |
| Unsloth UD-Q2_K_XL | 25.78 | 0.121310 | 0.089428 | Public `-32.1%`, Chat `-22.0%`, `4.09 GiB` smaller |
| GGUF Q4_K_M | 33.54 (34.74 w/ MTP) | 0.093589 | 0.085815 | Public `-12.0%` (`0.8801x`, CI `[0.8649, 0.8971]`); Chat `-18.7%` (`0.8131x`, CI `[0.7633, 0.8712]`) |
| ExLlamaV3 3.17bpw | 34.13 | 0.119544 | 0.083386 | Public `-31.1%`, Chat `-16.3%`, `12.43 GiB` smaller |
| ISTA GSQ-RCO IQ3_XXS | 34.74 | 0.166718 | 0.117557 | Public `-50.6%`, Chat `-40.6%`, `13.04 GiB` smaller |
| Unsloth UD-Q4_K_XL | 33.75 | 0.050064 | 0.033355 | Larger peer (`+12.06 GiB`) |
| ExLlamaV3 4.17bpw | 38.28 | 0.056493 | 0.038452 | Larger peer (`+16.58 GiB`) |

### Native CUDA Throughput (`erallm v0.3.0`, RTX 4090, 40L zero-offload, `--speculative off`)

| Checkpoint | Prefill 512 (tok/s) | Prefill 4k (tok/s) | Decode 512 (tok/s) | 512 code (tok/s) | 4k text (tok/s) | Peak VRAM (512) | Peak VRAM (4k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EraLLM 3.3bpw** | **11503.0** | **12509.5** | **215.6** | **214.8** | **206.0** | **14.51 GiB** (`14,856 MiB`) | **14.83 GiB** (`15,190 MiB`) |
| EraLLM 4.2bpw | 11023.9 | 12535.1 | 213.2 | 213.7 | 204.4 | 18.18 GiB (`18,616 MiB`) | 18.51 GiB (`18,950 MiB`) |
| EraLLM 5.1bpw | 8525.6 | 9958.9 | 147.3 | 147.1 | 142.9 | 21.50 GiB (`22,020 MiB`) | 21.83 GiB (`22,354 MiB`) |

Measured on `erallm v0.3.0` (`93ac691`, driver 610.57.04, 9 MiB idle GPU), mean of 2 warm reps after 1 cold rep, 128 generated tokens, deterministic output hashes matching `v0.2.0` on 9/9 workloads, `nvidia-smi` total GPU peak VRAM. MoE slab coalescing lowers peak VRAM by `0.93–1.11 GiB` vs `v0.2.0`.

### Native CUDA `n=100` Sanity Pilot (RTX 4090, Hard Top-8, greedy, `max_tokens=1024`, `--speculative off`)

This is a 100-item sanity pilot on decontaminated GSM8K-100 and IFEval-100 suites, not a powered full-suite benchmark:

| Suite (`n=100`) | Metric | EraLLM 3.3bpw (v2) | Notes |
|---|---|---:|---|
| GSM8K-100 | Exact / Strict `####` | **97.0% / 86.0%** | `11/100` fallback, `0` parse fail, `0` trunc, `204.36 tok/s` |
| IFEval-100 | Strict / Loose prompt | **80.0% / 85.0%** | `85.81% / 89.68%` inst, `9/100` trunc, `207.59 tok/s` |

</details>

<details>
<summary><b>Checkpoint layout and build details</b></summary>

### Files

This repository holds one native `erallm-checkpoint` v1 directory directly on `main`:

| File | Content |
|---|---|
| `manifest.json` | Root manifest (`efee59b2`): format version 1, `1,047` tensors, `norm_convention = "zero_centred"`, `eos_token_ids`, auxiliary container metadata, codec digest `37f72431`, and PLE SHA-256 |
| `model-00001-of-00004.safetensors` .. `model-00004-of-00004.safetensors` | Non-PLE encoded tensors (4 shards, `14.38 GiB`) |
| `ple_table.bin` | Per-layer embedding table in the `Q4PLES1` container (3-bit, `code_bits = 384`, `7.30 GiB`) |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` | Tokenizer assets and generation stop tokens |
| `chat_template.jinja`, `tiktoken.model`, `LICENSE` | Upstream chat template, tiktoken vocabulary, and Apache-2.0 license text |

There is no `config.json` or `model.safetensors.index.json`: `manifest.json` is the single entry point, and `transformers` cannot load these files directly.

### Build

- **Codec:** `trellis-w15`, a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps; codebook digest `37f72431`.
- **Norm convention:** zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) across all 12 plus-one RMSNorm families excluding `linear_attn.norm.weight`.
- **Allocation:** global rate budget assigned by dynamic programming over sensitivity measured on a calibration bundle audited for zero 16-gram overlap against Public 530k and scored Chat assistant responses. Routed MoE experts share at most 6 `(gate/up, down)` rate pairs per layer (strictly `<= 8`).
- **PLE table:** the 38.15 GiB BF16 per-layer embedding table is compressed to `7.30 GiB` in `Q4PLES1` (`ple_table.bin`). Packaging reused the verified 3-bit PLE binary. Metal reads it by zero-copy mmap; CUDA decodes it on the host with overlapped pinned DMA.
- **Rate and disk size:** `8 * (shard bytes + PLE bytes) / 56,376,690,595` parameters = `3.3030 bpw`. Disk size (`21.70 GiB`) is the full directory including manifest and tokenizer assets.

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
