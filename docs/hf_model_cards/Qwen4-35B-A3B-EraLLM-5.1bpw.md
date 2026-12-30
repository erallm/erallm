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

# Qwen4-35B-A3B EraLLM 5.1bpw (v2)

**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in 33.48 GiB (`5.0988 bpw` measured): -32.6% Public 530k KL and -25.4% Chat macro KL vs iso-disk Unsloth UD-Q4_K_XL (`33.75 GiB`), and -40.3% Public 530k KL / -35.3% Chat macro KL vs ExLlamaV3 4.17bpw (`38.28 GiB`) while 4.80 GiB smaller. Highest-fidelity v2 checkpoint that runs zero-offload on a single 24 GB RTX 4090 (`21.50 GiB` peak VRAM at 512, `21.83 GiB` at 4k).**

**Minimum runtime:** `erallm >= v0.1.5` is required for this v2 checkpoint (`architecture.topology.norm_convention = "zero_centred"` and 5-bit `Q4PLES1` PLE support); `v0.3.0` is recommended (native Windows x64 CUDA + MoE slab coalescing, `-1.11 GiB` VRAM on 5.1bpw). Earlier versions (`< v0.1.5`) cannot load v2 checkpoints.

[erallm.dev](https://erallm.dev) · [GitHub](https://github.com/erallm/erallm) · [Releases](https://github.com/erallm/erallm/releases) · [Collection](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) · Siblings: [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) · [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) · [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) · Apache-2.0

## Pick a variant

| Repository | Measured rate | Disk | Non-PLE shards + PLE | Public 530k KL | Chat 152i macro KL | RTX 4090 CUDA (Hard) | Manifest |
|---|---:|---:|---|---:|---:|---|---|
| [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) | 3.3030 bpw | 21.70 GiB | 14.38 GiB + 7.30 GiB | 0.082364 | 0.069777 | 215.6 tok/s · 14.51 GiB VRAM | `efee59b2` |
| [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) | 4.2401 bpw | 27.85 GiB | 18.14 GiB + 9.69 GiB | 0.047462 | 0.035512 | 213.2 tok/s · 18.18 GiB VRAM | `fc16d853` |
| **[5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) (this repo)** | **5.0988 bpw** | **33.48 GiB** | **21.39 GiB + 12.07 GiB** | **0.033720** | **0.024894** | **147.3 tok/s · 21.50 GiB VRAM** | `a7cb3b23` |
| [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) | 6.1430 bpw | 40.33 GiB | 25.86 GiB + 14.45 GiB | 0.026333 | 0.017965 | >24 GiB VRAM (32+ GB GPU / >=64 GB Mac) | `78351087` |

- **RTX 4090 (24 GB), max single-GPU fidelity:** this repo (`5.1bpw`) is the highest-fidelity variant that fits a single 24 GB GPU zero-offload (`21.50 GiB` peak VRAM at 512 tokens, `21.83 GiB` at 4k leaving `2.16 GiB` headroom, `147.3 tok/s` decode, `8.5k-10.0k tok/s` prefill). Choose [4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) (`213.2 tok/s`, `18.18 GiB` VRAM) for higher decode throughput or [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) (`215.6 tok/s`, `14.51 GiB` VRAM) for maximum KV headroom.
- **Apple Silicon (>=48 GB):** choose this repo (`5.1bpw`) or [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) (>=64 GB). v2 Metal timing and RSS are pending.
- **32 GB Macs:** choose [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw). 24 GB Macs are too tight for any variant.

<sub>KL measured against FP32-evaluated BF16 teacher (`base_fp32`, `TF32=off`), FP64 full-vocab reduction, Hard Top-8 routing. RTX 4090 CUDA numbers are `erallm v0.3.0` (`93ac691`) zero-offload 40-layer native runs with `--speculative off`, mean of 2 warm reps, 128 generated tokens, `nvidia-smi` total GPU peak VRAM (`-1.11 GiB` peak VRAM vs `v0.2.0` from MoE slab coalescing, 9/9 bitwise hash parity).</sub>

## Quickstart (`erallm >= v0.1.5`)

Install `erallm` (requires `>= v0.1.5`) from [crates.io](https://crates.io/crates/erallm), download prebuilt macOS Metal, Linux `-nocuda`, or Windows x64 CUDA/`-nocuda` archives from [GitHub Releases](https://github.com/erallm/erallm/releases), or install Python format/quant/eval tools from [PyPI](https://pypi.org/project/erallm/):

```bash
cargo install --locked erallm --features cuda   # Linux NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
cargo install --locked erallm                   # Apple Silicon Metal (on by default)
uv pip install erallm                           # Optional Python tools (erallm-format, erallm-quant, erallm-eval)
```

Download and verify the checkpoint:

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw --local-dir Qwen4-35B-A3B-EraLLM-5.1bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-5.1bpw --json
```

Run generation or serve the OpenAI-compatible HTTP API (`/v1/chat/completions`):

```bash
# NVIDIA CUDA
erallm run Qwen4-35B-A3B-EraLLM-5.1bpw --backend cuda --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-5.1bpw --backend cuda --port 8080

# Apple Silicon Metal (>=48 GB unified memory)
erallm run Qwen4-35B-A3B-EraLLM-5.1bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-5.1bpw --backend metal --port 8080
```

`erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only); native built-in Hub download without the `hf` CLI is planned ([ADR-0004](https://github.com/erallm/erallm/blob/main/docs/adr/0004-single-brand-public-surface.md)). These files load only through `erallm`; `transformers` cannot read them directly.

## Limitations and Scope Notes

- **Minimum version:** `erallm >= v0.1.5` is required because v2 checkpoints store zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) and a 5-bit `Q4PLES1` PLE container.
- **24 GB GPU headroom and throughput tradeoff:** `5.1bpw` keeps `21.39 GiB` of non-PLE shards GPU-resident (`21.50 GiB` peak VRAM at 512 tokens, `21.83 GiB` at 4k leaving `2.16 GiB` headroom on a 24 GiB RTX 4090) and uses BF16 dense/trunk projections, delivering `147.3 tok/s` decode (`142.9 tok/s` at 4k). For higher throughput (`213.2 tok/s`) or longer KV contexts on 24 GB GPUs, choose `4.2bpw` or `3.3bpw`.
- **PLE architecture note:** non-PLE weights live in 7 Safetensors shards (`21.39 GiB`, GPU-resident on CUDA) while the per-layer embedding table (`12.07 GiB`) lives in `ple_table.bin` (`Q4PLES1`, 5-bit, host/mmap decoded).
- **Hardware and task-eval scope:** CUDA throughput was measured on one RTX 4090. Apple Silicon Metal timing and peak RSS on `5.1bpw` v2 are pending. On the completed 5-benchmark paired `EvalScope 1.15.1` matrix (`n=4,958` common items across Global-MMLU-Lite, GSM8K, IFEval, MATH-500, GPQA Diamond), `5.1bpw` scores `84.59%` pooled / `84.30%` macro (statistically tied across all 8 evaluated checkpoints, McNemar `p >= 0.0829`); full 6-benchmark `16,551`-item EvalScope (`MMLU-Pro`, `LiveCodeBench v5`, paired BF16) remains pending.
- **Inherited behavior:** quantization inherits the base model's capabilities, biases, and safety properties, and can alter outputs in ways KL divergence does not capture.

<details>
<summary><b>Full fidelity and throughput tables</b></summary>

### Fidelity (Hard Top-8 vs `base_fp32`)

Evaluated against the FP32-evaluated BF16 reference (`base_fp32`, `TF32=off`) with FP64 full-vocabulary KL reduction. Public 530k covers `1,038` blocks (`530,418` tokens) with 92-chunk 95% bootstrap CIs (`ci95_c92`). Chat 152i macro is the equal-weighted average of four within-stratum token-weighted mean KLs across `330,812` response tokens (`think_long`, `think_short`, `cot_nothink`, `ifeval`).

| Checkpoint | Disk GiB | Public 530k KL | Chat 152i macro KL | Relative comparison (`5.1bpw` vs baseline) |
|---|---:|---:|---:|---|
| EraLLM 3.3bpw | 21.70 | 0.082364 | 0.069777 | Smaller sibling (`-11.79 GiB`) |
| EraLLM 4.2bpw | 27.85 | 0.047462 | 0.035512 | Smaller sibling (`-5.64 GiB`) |
| **EraLLM 5.1bpw** | **33.48** | **0.033720** | **0.024894** | Reference row |
| EraLLM 6.1bpw | 40.33 | 0.026333 | 0.017965 | Larger sibling (`+6.85 GiB`) |
| Unsloth UD-Q4_K_XL | 33.75 | 0.050064 | 0.033355 | Public `-32.6%` (`0.6735x`, CI `[0.6652, 0.6815]`); Chat `-25.4%` (`0.7463x`, CI `[0.7101, 0.7813]`); `0.27 GiB` smaller |
| ExLlamaV3 4.17bpw | 38.28 | 0.056493 | 0.038452 | Public `-40.3%` (`0.5969x`, CI `[0.5876, 0.6054]`); Chat `-35.3%` (`0.6474x`, CI `[0.6111, 0.6820]`); `4.80 GiB` smaller |
| Unsloth UD-Q5_K_XL | 40.23 | 0.035162 | 0.024083 | Public `-4.1%` while `6.75 GiB` smaller (`+3.4%` Chat macro) |
| ExLlamaV3 5.13bpw | 42.10 | 0.035115 | 0.023511 | Public `-4.0%` while `8.62 GiB` smaller (`+5.9%` Chat macro) |
| ISTA GSQ-RCO Q4_K_S | 39.75 | 0.063830 | 0.044202 | Public `-47.2%`; Chat `-43.7%`; `6.27 GiB` smaller |

### Native CUDA Throughput (`erallm v0.3.0`, RTX 4090, 40L zero-offload, `--speculative off`)

| Checkpoint | Prefill 512 (tok/s) | Prefill 4k (tok/s) | Decode 512 (tok/s) | 512 code (tok/s) | 4k text (tok/s) | Peak VRAM (512) | Peak VRAM (4k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EraLLM 5.1bpw** | **8525.6** | **9958.9** | **147.3** | **147.1** | **142.9** | **21.50 GiB** (`22,020 MiB`) | **21.83 GiB** (`22,354 MiB`) |
| EraLLM 4.2bpw | 11023.9 | 12535.1 | 213.2 | 213.7 | 204.4 | 18.18 GiB (`18,616 MiB`) | 18.51 GiB (`18,950 MiB`) |
| EraLLM 3.3bpw | 11503.0 | 12509.5 | 215.6 | 214.8 | 206.0 | 14.51 GiB (`14,856 MiB`) | 14.83 GiB (`15,190 MiB`) |

Measured on `erallm v0.3.0` (`93ac691`, driver 610.57.04, 9 MiB idle GPU), mean of 2 warm reps after 1 cold rep, 128 generated tokens, deterministic output hashes matching `v0.2.0` on 9/9 workloads, `nvidia-smi` total GPU peak VRAM. MoE slab coalescing lowers peak VRAM by `0.93–1.11 GiB` vs `v0.2.0`.

</details>

<details>
<summary><b>Checkpoint layout and build details</b></summary>

### Files

This repository holds one native `erallm-checkpoint` v1 directory directly on `main`:

| File | Content |
|---|---|
| `manifest.json` | Root manifest (`a7cb3b23`): format version 1, `1,047` tensors, `norm_convention = "zero_centred"`, `eos_token_ids`, auxiliary container metadata, codec digest `37f72431`, and PLE SHA-256 |
| `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` | Non-PLE encoded tensors (7 shards, `21.39 GiB`) |
| `ple_table.bin` | Per-layer embedding table in the `Q4PLES1` container (5-bit, `code_bits = 640`, `12.07 GiB`) |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` | Tokenizer assets and generation stop tokens |
| `chat_template.jinja`, `tiktoken.model`, `LICENSE` | Upstream chat template, tiktoken vocabulary, and Apache-2.0 license text |

There is no `config.json` or `model.safetensors.index.json`: `manifest.json` is the single entry point, and `transformers` cannot load these files directly.

### Build

- **Codec:** `trellis-w15`, a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps; codebook digest `37f72431`.
- **Norm convention:** zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) across all 12 plus-one RMSNorm families excluding `linear_attn.norm.weight`.
- **Allocation:** global rate budget assigned by dynamic programming over sensitivity measured on a calibration bundle audited for zero 16-gram overlap against Public 530k and scored Chat assistant responses, paired with 6-layer BF16 trunk/dense projections (`ple5_trk6_rest_norms`).
- **PLE table:** the 38.15 GiB BF16 per-layer embedding table is compressed to `12.07 GiB` in `Q4PLES1` (`ple_table.bin`, 5-bit). Metal reads it by zero-copy mmap; CUDA decodes it on the host with overlapped pinned DMA.
- **Rate and disk size:** `8 * (shard bytes + PLE bytes) / 56,376,690,595` parameters = `5.0988 bpw`. Disk size (`33.48 GiB`) is the full directory including manifest and tokenizer assets.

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
