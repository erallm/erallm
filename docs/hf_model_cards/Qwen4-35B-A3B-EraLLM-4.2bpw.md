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

# Qwen4-35B-A3B EraLLM 4.2bpw (v2)

**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in 27.85 GiB (`4.2401 bpw` measured): -16.0% Public 530k KL and -7.6% Chat macro KL vs ExLlamaV3 4.17bpw while 10.43 GiB smaller, and -5.2% Public 530k KL vs Unsloth UD-Q4_K_XL while 5.91 GiB smaller (trailing UD-Q4_K_XL by +6.5% on Chat macro). Runs natively on a single RTX 4090 (CUDA) and on Apple Silicon (Metal).**

**Minimum runtime:** `erallm >= v0.1.5` is required for this v2 checkpoint (`architecture.topology.norm_convention = "zero_centred"`); `v0.3.0` is recommended (native Windows x64 CUDA + MoE slab coalescing). Earlier versions (`< v0.1.5`) cannot load v2 checkpoints.

[erallm.dev](https://erallm.dev) · [GitHub](https://github.com/erallm/erallm) · [Releases](https://github.com/erallm/erallm/releases) · [Collection](https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589) · Siblings: [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) · [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) · [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) · Apache-2.0

## Pick a variant

| Repository | Measured rate | Disk | Non-PLE shards + PLE | Public 530k KL | Chat 152i macro KL | RTX 4090 CUDA (Hard) | Manifest |
|---|---:|---:|---|---:|---:|---|---|
| [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) | 3.3030 bpw | 21.70 GiB | 14.38 GiB + 7.30 GiB | 0.082364 | 0.069777 | 215.6 tok/s · 14.51 GiB VRAM | `efee59b2` |
| **[4.2bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw) (this repo)** | **4.2401 bpw** | **27.85 GiB** | **18.14 GiB + 9.69 GiB** | **0.047462** | **0.035512** | **213.2 tok/s · 18.18 GiB VRAM** | `fc16d853` |
| [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) | 5.0988 bpw | 33.48 GiB | 21.39 GiB + 12.07 GiB | 0.033720 | 0.024894 | 147.3 tok/s · 21.50 GiB VRAM | `a7cb3b23` |
| [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) | 6.1430 bpw | 40.33 GiB | 25.86 GiB + 14.45 GiB | 0.026333 | 0.017965 | >24 GiB VRAM (32+ GB GPU / >=64 GB Mac) | `78351087` |

- **RTX 4090 (24 GB):** this repo (`4.2bpw`) delivers the best speed-fidelity balance on a single 24 GB GPU (`18.18 GiB` peak VRAM at 512 tokens, `18.51 GiB` at 4k, `213.2 tok/s` decode, `11.0k-12.5k tok/s` prefill). Choose [5.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw) (`21.50 GiB` VRAM, `147.3 tok/s`) for maximum single-24 GB fidelity, or [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw) (`14.51 GiB` VRAM, `215.6 tok/s`) for extra long-context KV headroom.
- **Apple Silicon (>32 GB):** this repo (`4.2bpw`). Prior v1 same-size-class Metal measurements observed ~29.0 GiB peak RSS; v2 Metal timing and RSS are not yet re-benchmarked.
- **32 GB Macs:** choose [3.3bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw). 24 GB Macs are too tight for any variant.
- **>=64 GB Apple Silicon or >=32 GB GPU:** choose [6.1bpw](https://huggingface.co/erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw) for highest fidelity.

<sub>KL measured against FP32-evaluated BF16 teacher (`base_fp32`, `TF32=off`), FP64 full-vocab reduction, Hard Top-8 routing. RTX 4090 CUDA numbers are `erallm v0.3.0` (`93ac691`) zero-offload 40-layer native runs with `--speculative off`, mean of 2 warm reps, 128 generated tokens, `nvidia-smi` total GPU peak VRAM (`11.0k-12.5k tok/s` prefill; `-0.93 GiB` peak VRAM vs `v0.2.0` from MoE slab coalescing, 9/9 bitwise hash parity).</sub>

## Quickstart (`erallm >= v0.1.5`)

Install `erallm` (requires `>= v0.1.5`) from [crates.io](https://crates.io/crates/erallm), download prebuilt macOS Metal, Linux `-nocuda`, or Windows x64 CUDA/`-nocuda` archives from [GitHub Releases](https://github.com/erallm/erallm/releases), or install Python format/quant/eval tools from [PyPI](https://pypi.org/project/erallm/):

```bash
cargo install --locked erallm --features cuda   # Linux NVIDIA CUDA (default sm_89; set CUDA_ARCH=sm_XX)
cargo install --locked erallm                   # Apple Silicon Metal (on by default)
uv pip install erallm                           # Optional Python tools (erallm-format, erallm-quant, erallm-eval)
```

Download and verify the checkpoint:

```bash
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
erallm check --checkpoint Qwen4-35B-A3B-EraLLM-4.2bpw --json
```

Run generation or serve the OpenAI-compatible HTTP API (`/v1/chat/completions`):

```bash
# NVIDIA CUDA
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend cuda --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend cuda --port 8080

# Apple Silicon Metal
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --prompt "Explain trellis-coded quantization."
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
```

`erallm` also resolves `<org>/<repo>[:rev]` references from the local Hugging Face Hub cache or via `hf` on `PATH` (pass `--offline` for cache-only); native built-in Hub download without the `hf` CLI is planned ([ADR-0004](https://github.com/erallm/erallm/blob/main/docs/adr/0004-single-brand-public-surface.md)). These files load only through `erallm`; `transformers` cannot read them directly.

## Limitations and Scope Notes

- **Minimum version:** `erallm >= v0.1.5` is required because v2 checkpoints store zero-centred RMSNorm weights (`norm_convention = "zero_centred"`).
- **Explicit Chat macro disclosure vs `UD-Q4_K_XL`:** on Chat 152i macro KL, `4.2bpw` (`0.035512`) trails `Unsloth UD-Q4_K_XL` (`0.033355`) by `+6.5%` (`1.0647x`, 95% CI `[1.0233, 1.1116]`) while being `5.91 GiB` smaller on disk (`27.85` vs `33.75 GiB`, `4.74 GiB` smaller text-only) and leading on Public 530k (`-5.2%`). Against `ExLlamaV3 4.17bpw` (`38.28 GiB`), `4.2bpw` leads on both Public (`-16.0%`) and Chat macro (`-7.6%`) while `10.43 GiB` smaller.
- **PLE architecture note:** non-PLE weights live in Safetensors shards (`18.14 GiB`, GPU-resident on CUDA) while the per-layer embedding table (`9.69 GiB`) lives in `ple_table.bin` (`Q4PLES1`, host/mmap decoded).
- **Hardware and task-eval scope:** CUDA throughput was measured on one RTX 4090. Apple Silicon Metal timing and peak RSS have not yet been re-benchmarked on all v2 exports. On the completed 5-benchmark paired `EvalScope 1.15.1` matrix (`n=4,958` common items across Global-MMLU-Lite, GSM8K, IFEval, MATH-500, GPQA Diamond), `4.2bpw` scores `84.73%` pooled / `84.18%` macro (statistically tied across all 8 evaluated checkpoints, McNemar `p >= 0.0829`); full 6-benchmark `16,551`-item EvalScope (`MMLU-Pro`, `LiveCodeBench v5`, paired BF16) remains pending.
- **Inherited behavior:** quantization inherits the base model's capabilities, biases, and safety properties, and can alter outputs in ways KL divergence does not capture.

<details>
<summary><b>Full fidelity and throughput tables</b></summary>

### Fidelity (Hard Top-8 vs `base_fp32`)

Evaluated against the FP32-evaluated BF16 reference (`base_fp32`, `TF32=off`) with FP64 full-vocabulary KL reduction. Public 530k covers `1,038` blocks (`530,418` tokens) with 92-chunk 95% bootstrap CIs (`ci95_c92`). Chat 152i macro is the equal-weighted average of four within-stratum token-weighted mean KLs across `330,812` response tokens (`think_long`, `think_short`, `cot_nothink`, `ifeval`).

| Checkpoint | Disk GiB | Public 530k KL | Chat 152i macro KL | Relative comparison (`4.2bpw` vs baseline) |
|---|---:|---:|---:|---|
| EraLLM 3.3bpw | 21.70 | 0.082364 | 0.069777 | Smaller sibling (`-6.15 GiB`) |
| **EraLLM 4.2bpw** | **27.85** | **0.047462** | **0.035512** | Reference row |
| EraLLM 5.1bpw | 33.48 | 0.033720 | 0.024894 | Larger sibling (`+5.64 GiB`) |
| EraLLM 6.1bpw | 40.33 | 0.026333 | 0.017965 | Larger sibling (`+12.49 GiB`) |
| Unsloth UD-Q3_K_XL | 28.76 | 0.073906 | 0.054353 | Public `-35.8%`; Chat `-34.7%`; `0.92 GiB` smaller |
| Unsloth UD-Q4_K_XL | 33.75 | 0.050064 | 0.033355 | Public `-5.2%` (`0.9480x`, CI `[0.9374, 0.9586]`); Chat `+6.5%` trailing (`1.0647x`, CI `[1.0233, 1.1116]`); `5.91 GiB` smaller |
| ExLlamaV3 3.65bpw | 36.06 | 0.078193 | 0.053100 | Public `-39.3%`; Chat `-33.1%`; `8.22 GiB` smaller |
| ExLlamaV3 4.17bpw | 38.28 | 0.056493 | 0.038452 | Public `-16.0%` (`0.8401x`, CI `[0.8282, 0.8524]`); Chat `-7.6%` (`0.9236x`, CI `[0.8892, 0.9600]`); `10.43 GiB` smaller |
| ISTA GSQ-RCO Q4_K_S | 39.75 | 0.063830 | 0.044202 | Public `-25.6%`; Chat `-19.7%`; `11.91 GiB` smaller |
| GGUF Q4_K_M | 33.54 (34.74 w/ MTP) | 0.093589 | 0.085815 | `5.69 GiB` smaller than main (`6.89 GiB` smaller w/ MTP) |

### Native CUDA Throughput (`erallm v0.3.0`, RTX 4090, 40L zero-offload, `--speculative off`)

| Checkpoint | Prefill 512 (tok/s) | Prefill 4k (tok/s) | Decode 512 (tok/s) | 512 code (tok/s) | 4k text (tok/s) | Peak VRAM (512) | Peak VRAM (4k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EraLLM 4.2bpw** | **11023.9** | **12535.1** | **213.2** | **213.7** | **204.4** | **18.18 GiB** (`18,616 MiB`) | **18.51 GiB** (`18,950 MiB`) |
| EraLLM 3.3bpw | 11503.0 | 12509.5 | 215.6 | 214.8 | 206.0 | 14.51 GiB (`14,856 MiB`) | 14.83 GiB (`15,190 MiB`) |
| EraLLM 5.1bpw | 8525.6 | 9958.9 | 147.3 | 147.1 | 142.9 | 21.50 GiB (`22,020 MiB`) | 21.83 GiB (`22,354 MiB`) |

Measured on `erallm v0.3.0` (`93ac691`, driver 610.57.04, 9 MiB idle GPU), mean of 2 warm reps after 1 cold rep, 128 generated tokens, deterministic output hashes matching `v0.2.0` on 9/9 workloads, `nvidia-smi` total GPU peak VRAM. MoE slab coalescing lowers peak VRAM by `0.93–1.11 GiB` vs `v0.2.0`.

</details>

<details>
<summary><b>Checkpoint layout and build details</b></summary>

### Files

This repository holds one native `erallm-checkpoint` v1 directory directly on `main`:

| File | Content |
|---|---|
| `manifest.json` | Root manifest (`fc16d853`): format version 1, `1,047` tensors, `norm_convention = "zero_centred"`, `eos_token_ids`, auxiliary container metadata, codec digest `37f72431`, and PLE SHA-256 |
| `model-00001-of-00006.safetensors` .. `model-00006-of-00006.safetensors` | Non-PLE encoded tensors (6 shards, `18.14 GiB`) |
| `ple_table.bin` | Per-layer embedding table in the `Q4PLES1` container (4-bit, `code_bits = 512`, `9.69 GiB`) |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` | Tokenizer assets and generation stop tokens |
| `chat_template.jinja`, `tiktoken.model`, `LICENSE` | Upstream chat template, tiktoken vocabulary, and Apache-2.0 license text |

There is no `config.json` or `model.safetensors.index.json`: `manifest.json` is the single entry point, and `transformers` cannot load these files directly.

### Build

- **Codec:** `trellis-w15`, a 15-bit sliding-window trellis over 16x16 tiles at 57 rates from 1 to 8 bits per weight in 1/8-bit steps; codebook digest `37f72431`.
- **Norm convention:** zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) across all 12 plus-one RMSNorm families excluding `linear_attn.norm.weight`.
- **Allocation:** global rate budget assigned by dynamic programming over sensitivity measured on a calibration bundle audited for zero 16-gram overlap against Public 530k and scored Chat assistant responses. Routed MoE experts share at most 5 `(gate/up, down)` rate pairs per layer (strictly `<= 8`).
- **PLE table:** the 38.15 GiB BF16 per-layer embedding table is compressed to `9.69 GiB` in `Q4PLES1` (`ple_table.bin`). Metal reads it by zero-copy mmap; CUDA decodes it on the host with overlapped pinned DMA.
- **Rate and disk size:** `8 * (shard bytes + PLE bytes) / 56,376,690,595` parameters = `4.2401 bpw`. Disk size (`27.85 GiB`) is the full directory including manifest and tokenizer assets.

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
